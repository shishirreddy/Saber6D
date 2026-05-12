"""Decoder training support code."""

from __future__ import annotations

import logging
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import trimesh
import matplotlib
from scipy.spatial.transform import Rotation
from skimage import measure
from torch.utils.tensorboard import SummaryWriter

from saber import config as bop_cfg
from saber.lib.data_utils import load_object_diameter

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger("saber.train_decoder")

CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"
PREVIEW_DIR = "previews"
SAMPLE_DIR = "samples"
TENSORBOARD_DIR = "tensorboard"
CHECKPOINT_INTERVAL = 1000


def setup_logging(exp_dir: Path) -> SummaryWriter:
    exp_dir.mkdir(parents=True, exist_ok=True)
    for subdir in (CHECKPOINT_DIR, LOG_DIR, PREVIEW_DIR, SAMPLE_DIR, TENSORBOARD_DIR):
        (exp_dir / subdir).mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(exp_dir / LOG_DIR / "decoder_training.log"),
        ],
        force=True,
    )
    return SummaryWriter(log_dir=str(exp_dir / TENSORBOARD_DIR / "decoder"))


def build_models(cfg: SaberDecoderConfig):
    specs = bop_cfg.load_deepsdf_decoder_spec()
    decoder_arch = import_module(f"saber.networks.{specs['NetworkArch']}")
    sdf_decoder = decoder_arch.Decoder(cfg.latent_dim, **specs["NetworkSpecs"])

    lat_vecs = torch.nn.Embedding(cfg.num_rotation_latents, cfg.latent_dim, max_norm=1)
    torch.nn.init.normal_(lat_vecs.weight.data, 0.0, 1 / np.sqrt(cfg.latent_dim))

    if cfg.resume:
        checkpoint_dir = cfg.exp_dir / CHECKPOINT_DIR
        sdf_ckpt = torch.load(checkpoint_dir / "decoder_latest.pth", map_location="cpu")
        lat_ckpt = torch.load(checkpoint_dir / "rotation_latents_latest.pth", map_location="cpu")
        sdf_decoder.load_state_dict(sdf_ckpt["model_state_dict"])
        lat_vecs.load_state_dict(lat_ckpt["model_state_dict"])
        LOGGER.info("Resumed decoder pretraining from %s", cfg.exp_dir)

    return sdf_decoder.to(cfg.device), lat_vecs.to(cfg.device)


def load_or_create_rotations(cfg: SaberDecoderConfig):
    sample_dir = cfg.exp_dir / SAMPLE_DIR
    sample_dir.mkdir(exist_ok=True)
    rot_path = sample_dir / "rotation_matrices.npy"
    if rot_path.exists():
        rot_mats = np.load(rot_path)
        if rot_mats.shape[0] != cfg.num_rotation_latents:
            LOGGER.warning(
                "Regenerating rotations (%d -> %d).",
                rot_mats.shape[0],
                cfg.num_rotation_latents,
            )
            rot_mats = Rotation.random(cfg.num_rotation_latents).as_matrix()
            np.save(rot_path, rot_mats)
    else:
        rot_mats = Rotation.random(cfg.num_rotation_latents).as_matrix()
        np.save(rot_path, rot_mats)

    train_rot_path = sample_dir / "rotation_seed_matrices.npy"
    if train_rot_path.exists():
        train_rot_mats = np.load(train_rot_path)
        rot_mats[: train_rot_mats.shape[0]] = train_rot_mats.astype("float32")
        LOGGER.info("Seeded rotation library with %d rotations from %s", train_rot_mats.shape[0], train_rot_path)

    return torch.from_numpy(rot_mats.astype("float32"))


def sample_sdf_training_points(cfg: SaberDecoderConfig):
    sample_dir = cfg.exp_dir / SAMPLE_DIR
    points_path = sample_dir / "sdf_points.npy"
    values_path = sample_dir / "sdf_values.npy"
    if points_path.exists() and values_path.exists():
        points = np.load(points_path)
        values = np.load(values_path)
        if points.ndim == 2 and points.shape[1] == 3 and values.ndim == 1 and len(points) == len(values):
            LOGGER.info("Loaded cached SDF samples from %s", sample_dir)
            return torch.from_numpy(points.astype("float32")), torch.from_numpy(values.astype("float32"))
        LOGGER.warning("Recomputing SDF samples.")

    model_dir = cfg.dataset_root / cfg.dataset_name / "models"
    diameter = load_object_diameter(model_dir, cfg.object_id)
    mesh_path = model_dir / f"obj_{int(cfg.object_id):06d}.ply"

    mesh = trimesh.load(str(mesh_path))
    mesh.apply_scale(1.2 / diameter)

    near_surface = trimesh.sample.sample_surface(mesh, cfg.num_sdf_samples)[0]
    near_surface += 0.15 * (np.random.random_sample(near_surface.shape) - 0.5)
    volume = (np.random.random_sample((cfg.num_sdf_samples // 5, 3)) - 0.5) * 2
    volume = volume[np.linalg.norm(volume, axis=1) < 1]
    points = np.concatenate([volume, near_surface], axis=0)

    LOGGER.info("Computing signed distances for %d SDF samples", points.shape[0])
    distances = -trimesh.proximity.signed_distance(mesh, points)
    points_t = torch.from_numpy(points.astype("float32")).repeat(5, 1)
    sdf_t = torch.from_numpy(distances.astype("float32")).repeat(5)
    sample_dir.mkdir(exist_ok=True)
    np.save(sample_dir / "sdf_points.npy", points_t.numpy())
    np.save(sample_dir / "sdf_values.npy", sdf_t.numpy())
    return points_t, sdf_t


def save_checkpoint(cfg, iteration, sdf_decoder, lat_vecs, tag="latest"):
    checkpoint_dir = cfg.exp_dir / CHECKPOINT_DIR
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save({"epoch": iteration, "model_state_dict": sdf_decoder.state_dict()}, checkpoint_dir / f"decoder_{tag}.pth")
    torch.save(
        {"epoch": iteration, "model_state_dict": lat_vecs.state_dict()},
        checkpoint_dir / f"rotation_latents_{tag}.pth",
    )


def write_loss_plot(preview_dir: Path, sdf_loss_history):
    if not sdf_loss_history:
        return
    history = np.asarray(sdf_loss_history, dtype="float32")
    iterations = np.arange(1, history.shape[0] + 1)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=140)
    ax.plot(iterations, history, label="sdf", linewidth=1.6)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Decoder Pretraining Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(preview_dir / "loss_curves.png")
    plt.close(fig)


def write_preview(cfg, sdf_decoder, latent, sdf_loss_history):
    preview_dir = cfg.exp_dir / PREVIEW_DIR
    preview_dir.mkdir(exist_ok=True)
    np.save(preview_dir / "sdf_loss_history.npy", np.asarray(sdf_loss_history))
    write_loss_plot(preview_dir, sdf_loss_history)
    grid_res = 64
    lin = np.linspace(-1, 1, grid_res)
    grid = np.asarray([[z, y, x] for x in lin for y in lin for z in lin], dtype="float32")
    grid_t = torch.from_numpy(grid).to(latent.device)
    with torch.no_grad():
        latent_grid = latent[:1].expand(grid_t.shape[0], -1)
        sdf_val = sdf_decoder(torch.cat([latent_grid, grid_t], dim=-1))
    volume = -sdf_val.view(grid_res, grid_res, grid_res).movedim(0, 2).movedim(1, 0).detach().cpu().numpy()
    vertices, triangles, _, _ = measure.marching_cubes(volume, level=0.001)
    vertices = vertices / (grid_res - 1) * 2.0 - 1.0
    trimesh.Trimesh(vertices=vertices, faces=triangles).export(preview_dir / "reconstructed_mesh_latest.obj")
    np.save(preview_dir / "reconstructed_vertices_latest.npy", vertices)
