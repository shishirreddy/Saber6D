"""Codebook generation utilities."""

import json
import logging
from pathlib import Path

import numpy as np
import torch

from saber import config as bop_cfg
from saber import dataset


LOGGER = logging.getLogger("saber.build_encoder_codebook")


def default_encoder_exp_dir(object_id):
    return Path(f"Saber_EncoderDecoder/obj_{int(object_id):06d}_encoder_decoder")


def default_encoder_codebook_dir(object_id):
    return Path(f"Saber_Codebooks/obj_{int(object_id):06d}_encoder_observed_rotation_codebook")


def setup_codebook_logging(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output_dir / "build_encoder_observed_codebook.log")],
        force=True,
    )


def configure_dataset_for_codebook(args):
    bop_cfg.DATASET_ROOT = str(args.dataset_root)
    bop_cfg.INPUT_IMG_SIZE = 256
    bop_cfg.CHANGE_BG_PROB = 0.0
    bop_cfg.COLOR_AUG_PROB = 0.0
    bop_cfg.RZ_ROTATION_AUG = False
    bop_cfg.ZOOM_SCALE_RATIO = 0.0
    bop_cfg.ZOOM_SHIFT_RATIO = 0.0


def make_codebook_dataset(args):
    configure_dataset_for_codebook(args)
    data = dataset.BOP_Dataset(
        dataset_name=args.dataset_name,
        cfg=bop_cfg,
        objects=str(args.object_id),
        bg_root=None,
    )
    LOGGER.info("Loaded %d %s samples from %s", len(data), args.dataset_name, data.train_set)
    return data


def collate_codebook_batch(batch):
    new_batch = {}
    for item in batch:
        for key, value in item.items():
            new_batch.setdefault(key, []).append(value)
    for key, values in list(new_batch.items()):
        if values and all(torch.is_tensor(value) for value in values):
            new_batch[key] = torch.stack(values, dim=0)
    return new_batch


def write_encoder_codebook(output_dir, object_id, latents, rotations, args, checkpoint_path, train_set):
    torch.save({"object_id": object_id, "latents": latents.contiguous()}, output_dir / "rotation_latents.pth")
    np.save(output_dir / "rotation_matrices.npy", rotations)
    metadata = {
        "object_id": object_id,
        "num_rotations": int(latents.shape[0]),
        "latent_dim": int(latents.shape[1]),
        "source": "encoder_predictions",
        "encoder_checkpoint": str(checkpoint_path),
        "dataset_root": str(args.dataset_root),
        "dataset_name": args.dataset_name,
        "train_set": train_set,
        "rotation_target": args.rotation_target,
        "max_samples": args.max_samples,
        "augmentations_disabled": {
            "background": True,
            "color": True,
            "rz_rotation": True,
            "dzi_scale_shift": True,
        },
        "inplane_variants": bool(args.inplane_variants),
        "format": {
            "rotation_latents.pth": "torch checkpoint with key 'latents' of shape [N, latent_dim]",
            "rotation_matrices.npy": "float32 array of shape [N, 3, 3], same row order as latents",
        },
    }
    with open(output_dir / "metadata.json", "w") as fp:
        json.dump(metadata, fp, indent=2)
