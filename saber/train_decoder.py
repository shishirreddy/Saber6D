"""DeepSDF decoder pretraining for Saber rotation latents."""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from saber import config as bop_cfg
from saber.lib.decoder_training_utils import (
    CHECKPOINT_INTERVAL,
    build_models,
    load_or_create_rotations,
    sample_sdf_training_points,
    save_checkpoint,
    setup_logging,
    write_preview,
)


LOGGER = logging.getLogger("saber.train_decoder")


@dataclass
class SaberDecoderConfig:
    object_id: str
    exp_dir: Path
    dataset_name: str = "lm"
    dataset_root: Path = Path("data/bop")
    latent_dim: int = bop_cfg.ROTATION_LATENT_DIM
    num_rotation_latents: int = 100000
    warmup_rotation_latents: int = 100
    batch_size: int = 25
    max_iters: int = 220000
    warmup_iters: int = 10000
    log_every: int = 10
    preview_every: int = 1000
    points_per_item: int = 5000
    num_sdf_samples: int = 60000
    sdf_clamping_distance: float = bop_cfg.DEEPSDF_CLAMPING_DISTANCE
    latent_lr: float = 1e-3
    decoder_lr: float = 5e-4
    resume: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def default_exp_dir(object_id: str) -> Path:
    return Path(f"Saber_Decoder/obj_{int(object_id):06d}_decoder")


def parse_args() -> SaberDecoderConfig:
    parser = argparse.ArgumentParser(
        description="Pretrain the Saber DeepSDF decoder with one learned latent per sampled rotation."
    )
    parser.add_argument("--object-id", default="15")
    parser.add_argument("--dataset-name", default="lm", choices=sorted(bop_cfg.DATASET_TRAINING_CONFIG))
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    settings = bop_cfg.load_dataset_training_config(args.dataset_name)
    decoder_settings = settings["decoder"]
    return SaberDecoderConfig(
        object_id=str(args.object_id),
        exp_dir=Path(args.exp_dir) if args.exp_dir else default_exp_dir(args.object_id),
        dataset_name=args.dataset_name,
        dataset_root=Path(args.dataset_root) if args.dataset_root else Path(settings["dataset_root"]),
        num_rotation_latents=decoder_settings["num_rotation_latents"],
        batch_size=decoder_settings["batch_size"],
        max_iters=decoder_settings["max_iters"],
        warmup_iters=decoder_settings["warmup_iters"],
        points_per_item=decoder_settings["points_per_item"],
        num_sdf_samples=decoder_settings["num_sdf_samples"],
        sdf_clamping_distance=decoder_settings["sdf_clamping_distance"],
        resume=args.resume,
    )


def train_decoder(cfg: SaberDecoderConfig):
    writer = setup_logging(cfg.exp_dir)
    LOGGER.info("Decoder training config: %s", cfg)

    sdf_decoder, lat_vecs = build_models(cfg)

    rot_mats = load_or_create_rotations(cfg).to(cfg.device)
    sdf_points, sdf_gt = sample_sdf_training_points(cfg)
    sdf_points = sdf_points.to(cfg.device)
    sdf_gt = sdf_gt.to(cfg.device)

    params = [
        {"params": lat_vecs.parameters(), "lr": cfg.latent_lr},
        {"params": sdf_decoder.parameters(), "lr": cfg.decoder_lr},
    ]
    optimizer = torch.optim.Adam(params)

    sdf_decoder.train()
    lat_vecs.train()

    iteration = 0
    sdf_loss_history = []
    while iteration < cfg.max_iters:
        active_rot_count = (
            cfg.num_rotation_latents if iteration >= cfg.warmup_iters else cfg.warmup_rotation_latents
        )
        perm = torch.randperm(active_rot_count, device=cfg.device)
        for start in range(0, active_rot_count - cfg.batch_size + 1, cfg.batch_size):
            iteration += 1
            if iteration > cfg.max_iters:
                break

            rot_ids = perm[start : start + cfg.batch_size]
            latent = lat_vecs(rot_ids)
            decoder_latent = F.normalize(latent, dim=1)
            batch_rot = rot_mats[rot_ids]

            point_ids = torch.randperm(sdf_points.shape[0], device=cfg.device)[: cfg.points_per_item * cfg.batch_size]
            query_points = sdf_points[point_ids].view(cfg.batch_size, cfg.points_per_item, 3)
            rotated_query_points = torch.bmm(query_points, batch_rot)
            target_sdf = torch.clamp(sdf_gt[point_ids], -cfg.sdf_clamping_distance, cfg.sdf_clamping_distance)

            repeated_latent = decoder_latent.unsqueeze(1).expand(-1, cfg.points_per_item, -1)
            sdf_input = torch.cat([repeated_latent, rotated_query_points], dim=-1)
            pred_sdf = sdf_decoder(sdf_input.reshape(-1, cfg.latent_dim + 3)).view(-1)
            pred_sdf = torch.clamp(pred_sdf, -cfg.sdf_clamping_distance, cfg.sdf_clamping_distance)
            sdf_loss = (pred_sdf - target_sdf).abs().mean()

            optimizer.zero_grad(set_to_none=True)
            sdf_loss.backward()
            optimizer.step()

            sdf_loss_history.append(float(sdf_loss.detach().cpu()))
            writer.add_scalar("loss/sdf", sdf_loss.item(), iteration)

            if iteration % cfg.log_every == 0:
                LOGGER.info(
                    "iter=%05d sdf=%.4e",
                    iteration,
                    sdf_loss.item(),
                )

            if iteration % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(cfg, iteration, sdf_decoder, lat_vecs, tag="latest")

            if iteration == cfg.max_iters // 2:
                save_checkpoint(cfg, iteration, sdf_decoder, lat_vecs, tag="midpoint")

            if iteration % cfg.preview_every == 1:
                write_preview(cfg, sdf_decoder, decoder_latent.detach(), sdf_loss_history)

    save_checkpoint(cfg, iteration, sdf_decoder, lat_vecs, tag="latest")
    writer.close()
    LOGGER.info("Finished decoder pretraining at iteration %d", iteration)


def main():
    train_decoder(parse_args())


if __name__ == "__main__":
    main()
