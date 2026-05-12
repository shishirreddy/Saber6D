"""Build an encoder-observed latent-to-rotation codebook from BOP images."""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from saber import config as bop_cfg
from saber.lib.codebook_utils import (
    collate_codebook_batch,
    default_encoder_codebook_dir,
    default_encoder_exp_dir,
    make_codebook_dataset,
    setup_codebook_logging,
    write_encoder_codebook,
)
from saber.lib.saber_pose_utils import inplane_rotation_matrices, rotate_batch_90
from saber.networks.encoder import SaberRotationEncoder


LOGGER = logging.getLogger("saber.build_encoder_codebook")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a latent-to-rotation codebook from encoder predictions on BOP images."
    )
    parser.add_argument("--object-id", default="15")
    parser.add_argument("--dataset-root", default="data/bop")
    parser.add_argument("--dataset-name", default="lm")
    parser.add_argument("--encoder-exp-dir", default=None)
    parser.add_argument("--encoder-checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--rotation-target", default="allocentric", choices=("allocentric", "egocentric"))
    parser.add_argument("--no-inplane-variants", dest="inplane_variants", action="store_false")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    object_id = int(args.object_id)
    encoder_exp_dir = Path(args.encoder_exp_dir) if args.encoder_exp_dir else default_encoder_exp_dir(object_id)
    checkpoint_path = Path(args.encoder_checkpoint) if args.encoder_checkpoint else encoder_exp_dir / "checkpoints" / "encoder_latest.pth"
    output_dir = Path(args.output_dir) if args.output_dir else default_encoder_codebook_dir(object_id)
    setup_codebook_logging(output_dir)

    encoder = SaberRotationEncoder(bop_cfg.ROTATION_LATENT_DIM).to(args.device)
    encoder.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model_state_dict"])
    encoder.eval()
    LOGGER.info("Loaded encoder checkpoint from %s", checkpoint_path)
    data = make_codebook_dataset(args)
    loader = torch.utils.data.DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_codebook_batch,
    )

    latent_chunks = []
    rotation_chunks = []
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            roi_rgb = batch["roi_image"].to(args.device, non_blocking=True)
            rotation_key = "roi_allo_R" if args.rotation_target == "allocentric" else "roi_obj_R"
            if args.inplane_variants:
                batch_size = roi_rgb.shape[0]
                roi_rgb_eval = rotate_batch_90(roi_rgb).reshape(4 * batch_size, *roi_rgb.shape[1:])
                rot_latent = encoder(roi_rgb=roi_rgb_eval)
                rz = inplane_rotation_matrices(args.device, roi_rgb.dtype).cpu()
                rotations = torch.einsum("rij,bjk->rbik", rz, batch[rotation_key].float()).reshape(-1, 3, 3)
            else:
                rot_latent = encoder(roi_rgb=roi_rgb)
                rotations = batch[rotation_key].float()
            latent_chunks.append(F.normalize(rot_latent.detach().cpu(), dim=1))
            rotation_chunks.append(rotations.detach().cpu())
            sample_count += rot_latent.shape[0]
            if sample_count % 1000 == 0:
                LOGGER.info("Encoded %d samples", sample_count)
            if args.max_samples is not None and sample_count >= args.max_samples:
                break

    latents = torch.cat(latent_chunks, dim=0)
    rotations = torch.cat(rotation_chunks, dim=0).numpy().astype("float32")
    if args.max_samples is not None:
        latents = latents[: args.max_samples]
        rotations = rotations[: args.max_samples]

    write_encoder_codebook(output_dir, object_id, latents, rotations, args, checkpoint_path, data.train_set)
    LOGGER.info("Exported %d encoder-observed latent/rotation pairs to %s", latents.shape[0], output_dir)


if __name__ == "__main__":
    main()
