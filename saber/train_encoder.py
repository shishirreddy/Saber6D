"""Saber encoder-decoder training for rotation-latent prediction."""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from saber import config as bop_cfg
from saber.lib.encoder_training_utils import (
    SAMPLE_DIR,
    build_cosine_lr_scheduler,
    build_dataloader,
    build_encoder_optimizer,
    build_models,
    build_teacher_codebook_cache,
    build_teacher_latents,
    build_warmup_optimizer,
    load_decoder_rotation_codebook,
    log_device_audit,
    make_dataloader,
    run_encoder_iterations,
    sample_sdf_training_points,
    save_checkpoint,
    save_teacher_latents,
    setup_logging,
    set_requires_grad,
    TeacherLatentSubset,
)


LOGGER = logging.getLogger("saber.train_encoder")


@dataclass
class SaberEncoderConfig:
    object_id: str
    exp_dir: Path
    dataset_name: str = "lm"
    dataset_root: Path = Path("data/bop")
    voc_bg_root: Optional[Path] = None
    decoder_exp_dir: Optional[Path] = None
    batch_size: int = 16
    num_workers: int = 4
    max_iters: int = 100000
    log_every: int = 10
    preview_every: int = 1000
    overfit_warmup_iters: int = 10000
    overfit_subset_size: int = 1000
    overfit_fixed_batch: bool = False
    latent_alignment_weight: float = 10.0
    teacher_latent_lr: float = 1e-3
    encoder_lr: float = bop_cfg.START_LR
    points_per_item: int = 5000
    num_sdf_samples: int = 60000
    preview_grid_res: int = 32
    sdf_loss_weight: float = 10.0
    lr_sdf: float = 3e-5
    sdf_clamping_distance: float = bop_cfg.DEEPSDF_CLAMPING_DISTANCE
    warmup_decoder_lr: float = 0.0
    resume: bool = False
    rotation_target: str = "allocentric"
    inplane_rotation_aug: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def default_encoder_exp_dir(object_id: str) -> Path:
    return Path(f"Saber_EncoderDecoder/obj_{int(object_id):06d}_encoder_decoder")


def default_decoder_exp_dir(object_id: str) -> Path:
    return Path(f"Saber_Decoder/obj_{int(object_id):06d}_decoder")


def parse_args() -> SaberEncoderConfig:
    parser = argparse.ArgumentParser(
        description="Train the Saber encoder-decoder stage for rotation-latent prediction."
    )
    parser.add_argument("--object-id", default="15")
    parser.add_argument("--dataset-name", default="lm", choices=sorted(bop_cfg.DATASET_TRAINING_CONFIG))
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--voc-bg-root", default=None)
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument("--decoder-exp-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rotation-target", default=None, choices=("allocentric", "egocentric"))
    parser.add_argument("--no-inplane-rotation-aug", dest="inplane_rotation_aug", action="store_false", default=None)
    args = parser.parse_args()

    settings = bop_cfg.load_dataset_training_config(args.dataset_name)
    encoder_settings = settings["encoder"]
    dataset_root = Path(args.dataset_root) if args.dataset_root else Path(settings["dataset_root"])
    rotation_target = args.rotation_target or encoder_settings["rotation_target"]
    inplane_rotation_aug = (
        encoder_settings["inplane_rotation_aug"]
        if args.inplane_rotation_aug is None
        else args.inplane_rotation_aug
    )
    return SaberEncoderConfig(
        object_id=str(args.object_id),
        exp_dir=Path(args.exp_dir) if args.exp_dir else default_encoder_exp_dir(args.object_id),
        dataset_name=args.dataset_name,
        dataset_root=dataset_root,
        voc_bg_root=Path(args.voc_bg_root) if args.voc_bg_root else None,
        decoder_exp_dir=Path(args.decoder_exp_dir) if args.decoder_exp_dir else default_decoder_exp_dir(args.object_id),
        batch_size=encoder_settings["batch_size"],
        max_iters=encoder_settings["max_iters"],
        num_workers=encoder_settings["num_workers"],
        log_every=encoder_settings["log_every"],
        preview_every=encoder_settings["preview_every"],
        overfit_warmup_iters=encoder_settings["overfit_warmup_iters"],
        overfit_subset_size=encoder_settings["overfit_subset_size"],
        overfit_fixed_batch=encoder_settings["overfit_fixed_batch"],
        latent_alignment_weight=encoder_settings["latent_alignment_weight"],
        teacher_latent_lr=encoder_settings["teacher_latent_lr"],
        encoder_lr=encoder_settings["encoder_lr"],
        sdf_loss_weight=encoder_settings["sdf_loss_weight"],
        lr_sdf=encoder_settings["lr_sdf"],
        sdf_clamping_distance=encoder_settings["sdf_clamping_distance"],
        warmup_decoder_lr=encoder_settings["warmup_decoder_lr"],
        points_per_item=encoder_settings["points_per_item"],
        num_sdf_samples=encoder_settings["num_sdf_samples"],
        preview_grid_res=encoder_settings["preview_grid_res"],
        resume=args.resume,
        rotation_target=rotation_target,
        inplane_rotation_aug=inplane_rotation_aug,
    )


def train_encoder(cfg: SaberEncoderConfig):
    writer = setup_logging(cfg.exp_dir)
    LOGGER.info("Training config: %s", cfg)

    loader, train_dataset = build_dataloader(cfg)
    encoder, sdf_decoder = build_models(cfg)
    sdf_points, sdf_gt = sample_sdf_training_points(cfg)
    sdf_points = sdf_points.to(cfg.device)
    sdf_gt = sdf_gt.to(cfg.device)
    log_device_audit(cfg, encoder, sdf_decoder, sdf_points, sdf_gt)

    joint_optimizer = build_encoder_optimizer(cfg, encoder, sdf_decoder)
    LOGGER.info("Direct training optimizer: encoder_lr=%.2e decoder_lr=%.2e", cfg.encoder_lr, cfg.lr_sdf)

    iteration = 0
    loss_history = []
    encoder.train()
    sdf_decoder.train()

    if cfg.overfit_warmup_iters > 0:
        subset_size = min(cfg.overfit_subset_size, len(train_dataset))
        if subset_size <= 0:
            raise RuntimeError("Empty training dataset.")
        subset_indices = list(range(subset_size))
        np.save(cfg.exp_dir / SAMPLE_DIR / "overfit_warmup_indices.npy", np.asarray(subset_indices, dtype=np.int64))
        codebook_rotations, codebook_latents = load_decoder_rotation_codebook(cfg)
        codebook_rotations = codebook_rotations.to(cfg.device)
        teacher_codebook_indices, teacher_rotations = build_teacher_codebook_cache(
            cfg=cfg,
            base_dataset=train_dataset,
            subset_indices=subset_indices,
            codebook_rotations=codebook_rotations,
        )
        np.save(cfg.exp_dir / SAMPLE_DIR / "teacher_codebook_indices.npy", teacher_codebook_indices.numpy())
        subset_dataset = TeacherLatentSubset(
            base_dataset=train_dataset,
            indices=subset_indices,
            teacher_indices=teacher_codebook_indices,
            teacher_rotations=teacher_rotations,
            rotation_target=cfg.rotation_target,
        )
        subset_loader = make_dataloader(
            cfg,
            subset_dataset,
            train_dataset,
            shuffle=True,
            drop_last=subset_size >= cfg.batch_size,
        )
        teacher_latents = build_teacher_latents(cfg, codebook_latents)
        warmup_optimizer = build_warmup_optimizer(cfg, encoder, sdf_decoder, teacher_latents)
        fixed_batch = next(iter(subset_loader)) if cfg.overfit_fixed_batch else None
        warmup_adapts_decoder = cfg.warmup_decoder_lr > 0
        LOGGER.info(
            "Starting teacher-supervised warmup: iters=%d subset=%d fixed_batch=%s latent_weight=%.3f encoder_lr=%.2e decoder_trainable=%s decoder_lr=%.2e teacher_trainable=%s teacher_lr=%.2e",
            cfg.overfit_warmup_iters,
            subset_size,
            cfg.overfit_fixed_batch,
            cfg.latent_alignment_weight,
            cfg.encoder_lr,
            warmup_adapts_decoder,
            cfg.warmup_decoder_lr,
            warmup_adapts_decoder,
            cfg.teacher_latent_lr,
        )
        iteration = run_encoder_iterations(
            cfg=cfg,
            loader=subset_loader,
            encoder=encoder,
            sdf_decoder=sdf_decoder,
            optimizer=warmup_optimizer,
            sdf_points=sdf_points,
            sdf_gt=sdf_gt,
            writer=writer,
            phase="teacher_warmup",
            start_iteration=iteration,
            num_iterations=cfg.overfit_warmup_iters,
            loss_history=loss_history,
            fixed_batch=fixed_batch,
            teacher_latents=teacher_latents,
        )
        save_checkpoint(cfg, iteration, encoder, sdf_decoder)
        save_teacher_latents(cfg, iteration, teacher_latents)
        LOGGER.info("Finished teacher-supervised warmup at iteration %d; starting direct encoder-decoder training.", iteration)

    set_requires_grad(sdf_decoder, True)
    sdf_decoder.train()
    joint_scheduler = build_cosine_lr_scheduler(joint_optimizer, cfg.max_iters)
    iteration = run_encoder_iterations(
        cfg=cfg,
        loader=loader,
        encoder=encoder,
        sdf_decoder=sdf_decoder,
        optimizer=joint_optimizer,
        sdf_points=sdf_points,
        sdf_gt=sdf_gt,
        writer=writer,
        phase="train",
        start_iteration=iteration,
        num_iterations=cfg.max_iters,
        loss_history=loss_history,
        lr_scheduler=joint_scheduler,
    )

    save_checkpoint(cfg, iteration, encoder, sdf_decoder)
    writer.close()
    LOGGER.info("Finished training at iteration %d", iteration)


def main():
    train_encoder(parse_args())


if __name__ == "__main__":
    main()
