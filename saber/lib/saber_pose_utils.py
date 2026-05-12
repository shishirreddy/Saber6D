"""Pose evaluation utilities."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation


def inplane_rotation_matrices(device, dtype=torch.float32):
    rotations = Rotation.from_euler("z", [0.0, 90.0, 180.0, 270.0], degrees=True).as_matrix()
    return torch.as_tensor(rotations, dtype=dtype, device=device)


def rotate_batch_90(batch):
    return torch.stack(
        [
            batch,
            torch.rot90(batch, 3, dims=(-2, -1)),
            torch.rot90(batch, 2, dims=(-2, -1)),
            torch.rot90(batch, 1, dims=(-2, -1)),
        ],
        dim=0,
    )


def load_rotation_codebook(codebook_dir, device):
    codebook_dir = Path(codebook_dir)
    latent_path = codebook_dir / "rotation_latents.pth"
    rotation_path = codebook_dir / "rotation_matrices.npy"
    if not latent_path.exists():
        latent_path = codebook_dir / "checkpoints" / "rotation_latents_latest.pth"
    if not rotation_path.exists():
        rotation_path = codebook_dir / "samples" / "rotation_matrices.npy"

    latent_ckpt = torch.load(latent_path, map_location="cpu")
    latent_weight = latent_ckpt["latents"] if "latents" in latent_ckpt else latent_ckpt["model_state_dict"]["weight"]
    latents = F.normalize(latent_weight.float(), dim=1)
    rotations = torch.from_numpy(np.load(rotation_path).astype("float32"))
    count = min(latents.shape[0], rotations.shape[0])
    return latents[:count].to(device), rotations[:count].to(device)


def nearest_codebook_rotation(query_latents, codebook_latents, codebook_rotations, chunk_size=20000):
    query_latents = F.normalize(query_latents, dim=1)
    best_scores = None
    best_indices = None
    for start in range(0, codebook_latents.shape[0], chunk_size):
        chunk = codebook_latents[start : start + chunk_size]
        scores = query_latents @ chunk.T
        chunk_scores, chunk_indices = scores.max(dim=1)
        chunk_indices = chunk_indices + start
        if best_scores is None:
            best_scores = chunk_scores
            best_indices = chunk_indices
            continue
        replace = chunk_scores > best_scores
        best_scores = torch.where(replace, chunk_scores, best_scores)
        best_indices = torch.where(replace, chunk_indices, best_indices)
    return codebook_rotations[best_indices], best_scores


def transform_points(points_mm, rotation, translation_mm):
    return points_mm @ rotation.T + translation_mm.reshape(1, 3)


def add_error(points_mm, pred_R, pred_t_mm, gt_R, gt_t_mm):
    pred = transform_points(points_mm, pred_R, pred_t_mm)
    gt = transform_points(points_mm, gt_R, gt_t_mm)
    return float(np.linalg.norm(pred - gt, axis=1).mean())


def summarize_add(add_values, add_pass, diameter_mm, object_id, num_predictions, unmatched_gt_count=0):
    return {
        "object_id": int(object_id),
        "num_predictions": int(num_predictions),
        "num_add_evaluated": int(len(add_values)),
        "num_unmatched_gt": int(unmatched_gt_count),
        "diameter_mm": float(diameter_mm),
        "add_mean_mm": float(np.mean(add_values)) if add_values else None,
        "add_median_mm": float(np.median(add_values)) if add_values else None,
        "add_recall_0.1d": float(np.mean(add_pass)) if add_pass else None,
    }
