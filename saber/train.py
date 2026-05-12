"""Command-line entrypoint for Saber training."""

import argparse
from pathlib import Path

from saber import config as saber_config


def default_decoder_exp_dir(object_id: str) -> Path:
    return Path(f"Saber_Decoder/obj_{int(object_id):06d}_decoder")


def default_encoder_exp_dir(object_id: str) -> Path:
    return Path(f"Saber_EncoderDecoder/obj_{int(object_id):06d}_encoder_decoder")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Unified Saber training entrypoint. Runs decoder pretraining first, "
            "then Saber RGB encoder-decoder training."
        )
    )
    parser.add_argument("--stage", choices=("decoder", "encoder", "all"), default="all")
    parser.add_argument("--object-id", default="15")
    parser.add_argument("--dataset-name", default="lm", choices=sorted(saber_config.DATASET_TRAINING_CONFIG))

    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--voc-bg-root", default=None)
    parser.add_argument("--decoder-exp-dir", default=None)
    parser.add_argument("--encoder-exp-dir", default=None)

    parser.add_argument("--resume-decoder", action="store_true")
    parser.add_argument("--resume-encoder", action="store_true")
    parser.add_argument("--rotation-target", default=None, choices=("allocentric", "egocentric"))
    parser.add_argument("--no-inplane-rotation-aug", dest="inplane_rotation_aug", action="store_false", default=None)
    return parser.parse_args()


def training_settings(args):
    return saber_config.load_dataset_training_config(args.dataset_name)


def decoder_exp_dir(args) -> Path:
    if args.decoder_exp_dir:
        return Path(args.decoder_exp_dir)
    return default_decoder_exp_dir(args.object_id)


def encoder_exp_dir(args) -> Path:
    if args.encoder_exp_dir:
        return Path(args.encoder_exp_dir)
    return default_encoder_exp_dir(args.object_id)


def run_decoder(args):
    from saber.train_decoder import SaberDecoderConfig, train_decoder

    settings = training_settings(args)
    decoder_settings = settings["decoder"]
    dataset_root = Path(args.dataset_root) if args.dataset_root else Path(settings["dataset_root"])

    cfg = SaberDecoderConfig(
        object_id=str(args.object_id),
        exp_dir=decoder_exp_dir(args),
        dataset_name=args.dataset_name,
        dataset_root=dataset_root,
        num_rotation_latents=decoder_settings["num_rotation_latents"],
        batch_size=decoder_settings["batch_size"],
        max_iters=decoder_settings["max_iters"],
        warmup_iters=decoder_settings["warmup_iters"],
        points_per_item=decoder_settings["points_per_item"],
        num_sdf_samples=decoder_settings["num_sdf_samples"],
        sdf_clamping_distance=decoder_settings["sdf_clamping_distance"],
        resume=args.resume_decoder,
    )
    train_decoder(cfg)


def run_encoder(args):
    from saber.train_encoder import SaberEncoderConfig, train_encoder

    settings = training_settings(args)
    encoder_settings = settings["encoder"]
    dataset_root = Path(args.dataset_root) if args.dataset_root else Path(settings["dataset_root"])
    rotation_target = args.rotation_target or encoder_settings["rotation_target"]
    inplane_rotation_aug = (
        encoder_settings["inplane_rotation_aug"]
        if args.inplane_rotation_aug is None
        else args.inplane_rotation_aug
    )

    cfg = SaberEncoderConfig(
        object_id=str(args.object_id),
        exp_dir=encoder_exp_dir(args),
        dataset_name=args.dataset_name,
        dataset_root=dataset_root,
        voc_bg_root=Path(args.voc_bg_root) if args.voc_bg_root else None,
        decoder_exp_dir=decoder_exp_dir(args),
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
        warmup_decoder_lr=encoder_settings["warmup_decoder_lr"],
        points_per_item=encoder_settings["points_per_item"],
        num_sdf_samples=encoder_settings["num_sdf_samples"],
        sdf_clamping_distance=encoder_settings["sdf_clamping_distance"],
        preview_grid_res=encoder_settings["preview_grid_res"],
        resume=args.resume_encoder,
        rotation_target=rotation_target,
        inplane_rotation_aug=inplane_rotation_aug,
    )
    train_encoder(cfg)


def main():
    args = parse_args()
    if args.stage in ("decoder", "all"):
        run_decoder(args)
    if args.stage in ("encoder", "all"):
        run_encoder(args)


if __name__ == "__main__":
    main()
