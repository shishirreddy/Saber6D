"""Encoder training support code."""

from __future__ import annotations

import logging
import math
import os
from importlib import import_module
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from skimage import measure
from torch.utils.tensorboard import SummaryWriter

from saber import config as bop_cfg
from saber import dataset
from saber.lib.data_utils import load_object_diameter
from saber.lib.saber_pose_utils import inplane_rotation_matrices
from saber.networks.encoder import SaberRotationEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger("saber.train_encoder")

CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"
PREVIEW_DIR = "previews"
SAMPLE_DIR = "samples"
TENSORBOARD_DIR = "tensorboard"
CHECKPOINT_INTERVAL = 1000


def default_decoder_exp_dir(object_id: str) -> Path:
    return Path(f"Saber_Decoder/obj_{int(object_id):06d}_decoder")


def setup_logging(exp_dir: Path) -> SummaryWriter:
    exp_dir.mkdir(parents=True, exist_ok=True)
    for subdir in (CHECKPOINT_DIR, LOG_DIR, PREVIEW_DIR, SAMPLE_DIR, TENSORBOARD_DIR):
        (exp_dir / subdir).mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(exp_dir / LOG_DIR / "encoder_training.log"),
        ],
        force=True,
    )
    return SummaryWriter(log_dir=str(exp_dir / TENSORBOARD_DIR / "encoder"))


def worker_init_fn(*_):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(0)
    np.random.seed(None)


def build_dataset(cfg: SaberEncoderConfig):
    bop_cfg.DATASET_ROOT = str(cfg.dataset_root)
    bop_cfg.INPUT_IMG_SIZE = 256
    bop_cfg.RZ_ROTATION_AUG = cfg.inplane_rotation_aug
    voc_bg_root = cfg.voc_bg_root or Path(bop_cfg.VOC_BG_ROOT)
    if not (voc_bg_root / "JPEGImages").is_dir():
        bop_cfg.CHANGE_BG_PROB = 0.0
        LOGGER.warning("VOC backgrounds not found; background replacement disabled.")
        bg_root = None
    else:
        bop_cfg.VOC_BG_ROOT = str(voc_bg_root)
        bg_root = str(voc_bg_root)
        LOGGER.info("Using VOC background root: %s", voc_bg_root)
    data_train = dataset.BOP_Dataset(
        dataset_name=cfg.dataset_name,
        cfg=bop_cfg,
        objects=cfg.object_id,
        bg_root=bg_root,
    )
    LOGGER.info(
        "Loaded %d BOP training instances for object(s) %s from %s",
        len(data_train),
        cfg.object_id,
        data_train.train_set,
    )
    return data_train


def make_dataloader(cfg: SaberEncoderConfig, torch_dataset, collate_source, shuffle=True, drop_last=True):
    loader_kwargs = dict(
        dataset=torch_dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        drop_last=drop_last,
        pin_memory=True,
        collate_fn=collate_source.collate_fn,
        worker_init_fn=worker_init_fn,
    )
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    return torch.utils.data.DataLoader(
        **loader_kwargs,
    )


def build_dataloader(cfg: SaberEncoderConfig):
    data_train = build_dataset(cfg)
    drop_last = len(data_train) >= cfg.batch_size
    return make_dataloader(cfg, data_train, data_train, drop_last=drop_last), data_train


def build_models(cfg: SaberEncoderConfig):
    encoder = SaberRotationEncoder(rotation_latent_dim=bop_cfg.ROTATION_LATENT_DIM)
    LOGGER.info("Using pretrained ResNet18 Saber rotation encoder; target_rotation=%s", cfg.rotation_target)

    specs = bop_cfg.load_deepsdf_decoder_spec()
    decoder_arch = import_module(f"saber.networks.{specs['NetworkArch']}")
    sdf_decoder = decoder_arch.Decoder(bop_cfg.ROTATION_LATENT_DIM, **specs["NetworkSpecs"])

    decoder_dir = cfg.decoder_exp_dir or default_decoder_exp_dir(cfg.object_id)
    decoder_ckpt = decoder_dir / CHECKPOINT_DIR / "decoder_latest.pth"
    data_sdf = torch.load(decoder_ckpt, map_location="cpu")
    sdf_decoder.load_state_dict(data_sdf["model_state_dict"])
    LOGGER.info("Loaded pretrained DeepSDF decoder from %s at epoch %s", decoder_ckpt, data_sdf.get("epoch"))

    if cfg.resume:
        checkpoint_dir = cfg.exp_dir / CHECKPOINT_DIR
        sdf_ckpt = torch.load(checkpoint_dir / "adapted_decoder_latest.pth", map_location="cpu")
        enc_ckpt = torch.load(checkpoint_dir / "encoder_latest.pth", map_location="cpu")
        sdf_decoder.load_state_dict(sdf_ckpt["model_state_dict"])
        encoder.load_state_dict(enc_ckpt["model_state_dict"])
        LOGGER.info("Resumed encoder/SDF checkpoints from %s", cfg.exp_dir)

    return encoder.to(cfg.device), sdf_decoder.to(cfg.device)


def sample_sdf_training_points(cfg: SaberEncoderConfig):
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


def sdf_loss_for_batch(sdf_decoder, rot_emb, allo_R, sdf_points, sdf_gt, points_per_item, clamping_distance):
    batch_size = rot_emb.shape[0]
    sample_count = points_per_item * batch_size
    sample_ids = torch.randperm(sdf_points.shape[0])[:sample_count].to(sdf_points.device)
    p3d = sdf_points[sample_ids].view(batch_size, points_per_item, 3)
    p3d = torch.bmm(p3d, allo_R)
    target_sdf = torch.clamp(sdf_gt[sample_ids], -clamping_distance, clamping_distance)

    repeated_emb = rot_emb.unsqueeze(1).expand(-1, points_per_item, -1)
    sdf_input = torch.cat([repeated_emb, p3d], dim=-1)
    pred_sdf = sdf_decoder(sdf_input.reshape(-1, rot_emb.shape[1] + 3)).view(-1)
    pred_sdf = torch.clamp(pred_sdf, -clamping_distance, clamping_distance)
    return (pred_sdf - target_sdf).abs().mean()


def batch_target_rotation(cfg, batch):
    key = "roi_allo_R" if cfg.rotation_target == "allocentric" else "roi_obj_R"
    return batch[key].to(cfg.device, non_blocking=True)


def save_checkpoint(cfg: SaberEncoderConfig, iteration: int, encoder, sdf_decoder, tag="latest"):
    checkpoint_dir = cfg.exp_dir / CHECKPOINT_DIR
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save({"epoch": iteration, "model_state_dict": sdf_decoder.state_dict()}, checkpoint_dir / f"adapted_decoder_{tag}.pth")
    torch.save({"epoch": iteration, "model_state_dict": encoder.state_dict()}, checkpoint_dir / f"encoder_{tag}.pth")


def save_teacher_latents(cfg: SaberEncoderConfig, iteration: int, teacher_latents):
    checkpoint_dir = cfg.exp_dir / CHECKPOINT_DIR
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save(
        {"epoch": iteration, "model_state_dict": teacher_latents.state_dict()},
        checkpoint_dir / "teacher_rotation_latents_latest.pth",
    )


def load_decoder_rotation_codebook(cfg: SaberEncoderConfig):
    decoder_dir = cfg.decoder_exp_dir or default_decoder_exp_dir(cfg.object_id)
    pretrained_latent_path = decoder_dir / CHECKPOINT_DIR / "rotation_latents_latest.pth"
    rotation_path = decoder_dir / SAMPLE_DIR / "rotation_matrices.npy"

    latent_ckpt = torch.load(pretrained_latent_path, map_location="cpu")
    latent_weight = F.normalize(latent_ckpt["model_state_dict"]["weight"].float(), dim=1)
    rotation_mats = torch.from_numpy(np.load(rotation_path).astype("float32"))
    if rotation_mats.shape[0] != latent_weight.shape[0]:
        count = min(rotation_mats.shape[0], latent_weight.shape[0])
        LOGGER.warning(
            "Codebook size mismatch (%d rotations, %d latents); using %d.",
            rotation_mats.shape[0],
            latent_weight.shape[0],
            count,
        )
        rotation_mats = rotation_mats[:count]
        latent_weight = latent_weight[:count]

    LOGGER.info("Loaded decoder rotation codebook with %d entries from %s", rotation_mats.shape[0], decoder_dir)
    return rotation_mats, latent_weight


def nearest_rotation_codebook_indices(query_rotations, codebook_rotations, chunk_size=512):
    query_rotations = query_rotations.float()
    codebook_rotations = codebook_rotations.float()
    nearest = []
    for start in range(0, query_rotations.shape[0], chunk_size):
        query_chunk = query_rotations[start : start + chunk_size]
        scores = torch.einsum("bij,nij->bn", query_chunk, codebook_rotations)
        nearest.append(scores.argmax(dim=1))
    return torch.cat(nearest, dim=0)


def build_teacher_codebook_cache(cfg: SaberEncoderConfig, base_dataset, subset_indices, codebook_rotations):
    previous_rz_aug = base_dataset.Rz_rotation_aug
    base_dataset.Rz_rotation_aug = False
    rz_mats = inplane_rotation_matrices(codebook_rotations.device)
    candidate_rotations = []
    for base_idx in subset_indices:
        sample = base_dataset[base_idx]
        target_key = "roi_allo_R" if cfg.rotation_target == "allocentric" else "roi_obj_R"
        base_target_R = sample[target_key].to(codebook_rotations.device, dtype=torch.float32)
        candidate_rotations.append(rz_mats @ base_target_R)
    base_dataset.Rz_rotation_aug = previous_rz_aug

    candidate_rotations = torch.stack(candidate_rotations, dim=0)
    flat_candidates = candidate_rotations.reshape(-1, 3, 3)
    flat_indices = nearest_rotation_codebook_indices(flat_candidates, codebook_rotations, chunk_size=64)
    teacher_indices = flat_indices.view(len(subset_indices), 4).cpu()
    LOGGER.info(
        "Cached teacher latent indices for %d warmup samples (%d in-plane targets).",
        len(subset_indices),
        flat_candidates.shape[0],
    )
    return teacher_indices, candidate_rotations.cpu()


class TeacherLatentSubset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, indices, teacher_indices, teacher_rotations, rotation_target="allocentric"):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.teacher_indices = teacher_indices.long()
        self.teacher_rotations = teacher_rotations.float()
        self.rotation_target = rotation_target

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample = self.base_dataset[self.indices[idx]]
        target_key = "roi_allo_R" if self.rotation_target == "allocentric" else "roi_obj_R"
        target_R = sample[target_key].float()
        candidates = self.teacher_rotations[idx]
        scores = torch.einsum("ij,nij->n", target_R, candidates)
        inplane_idx = scores.argmax()
        sample["teacher_latent_idx"] = self.teacher_indices[idx, inplane_idx]
        return sample


def build_teacher_latents(cfg: SaberEncoderConfig, latent_weight):
    teacher_latents = torch.nn.Embedding(latent_weight.shape[0], latent_weight.shape[1], max_norm=1)
    teacher_latents.weight.data.copy_(latent_weight)
    LOGGER.info("Initialized fixed teacher latent table from decoder codebook.")
    return teacher_latents.to(cfg.device)


def set_requires_grad(model, requires_grad):
    for param in model.parameters():
        param.requires_grad_(requires_grad)


def build_encoder_optimizer(cfg: SaberEncoderConfig, encoder, sdf_decoder):
    return torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": cfg.encoder_lr, "weight_decay": bop_cfg.DECAY_WEIGHT},
            {"params": sdf_decoder.parameters(), "lr": cfg.lr_sdf, "weight_decay": bop_cfg.DECAY_WEIGHT},
        ]
    )


def log_device_audit(cfg: SaberEncoderConfig, encoder, sdf_decoder, sdf_points, sdf_gt):
    encoder_device = next(encoder.parameters()).device
    decoder_device = next(sdf_decoder.parameters()).device
    LOGGER.info(
        "Device audit: requested=%s cuda_available=%s encoder=%s decoder=%s sdf_points=%s sdf_values=%s",
        cfg.device,
        torch.cuda.is_available(),
        encoder_device,
        decoder_device,
        sdf_points.device,
        sdf_gt.device,
    )
    if torch.cuda.is_available():
        LOGGER.info(
            "CUDA device: %s | torch=%s | cuda_build=%s",
            torch.cuda.get_device_name(0),
            torch.__version__,
            torch.version.cuda,
        )


def build_warmup_optimizer(cfg: SaberEncoderConfig, encoder, sdf_decoder, teacher_latents):
    param_groups = [{"params": encoder.parameters(), "lr": cfg.encoder_lr, "weight_decay": bop_cfg.DECAY_WEIGHT}]
    decoder_trainable = cfg.warmup_decoder_lr > 0
    set_requires_grad(sdf_decoder, decoder_trainable)
    set_requires_grad(teacher_latents, decoder_trainable)
    if decoder_trainable:
        param_groups.append(
            {"params": sdf_decoder.parameters(), "lr": cfg.warmup_decoder_lr, "weight_decay": bop_cfg.DECAY_WEIGHT}
        )
        param_groups.append({"params": teacher_latents.parameters(), "lr": cfg.teacher_latent_lr})
    return torch.optim.AdamW(param_groups)


def build_cosine_lr_scheduler(optimizer, total_steps):
    total_steps = max(1, int(total_steps))

    def make_lr_factor(base_lr):
        min_lr = min(float(bop_cfg.END_LR), float(base_lr))
        min_factor = min_lr / float(base_lr)

        def lr_factor(step):
            progress = min(1.0, max(0.0, float(step) / float(total_steps)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * cosine

        return lr_factor

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[make_lr_factor(group["lr"]) for group in optimizer.param_groups],
    )


def write_loss_plot(preview_dir: Path, loss_history):
    if not loss_history:
        return
    labels = ("total", "sdf", "latent_align")
    history = np.asarray(loss_history, dtype="float32")
    iterations = history[:, 0]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=140)
    for idx, label in enumerate(labels, start=1):
        if idx < history.shape[1]:
            ax.plot(iterations, history[:, idx], label=label, linewidth=1.6)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Encoder Training Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(preview_dir / "loss_curves.png")
    plt.close(fig)

    if history.shape[1] > 3:
        fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
        ax.plot(iterations, history[:, 2], label="sdf", linewidth=1.8)
        ax.plot(iterations, history[:, 3], label="latent_align", linewidth=1.8)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Raw Loss")
        ax.set_title("SDF and Latent Alignment Loss")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(preview_dir / "sdf_latent_loss_curves.png")
        plt.close(fig)


def write_preview(
    cfg: SaberEncoderConfig,
    iteration: int,
    roi_rgb,
    sdf_decoder,
    rotation_latent,
    loss_history,
):
    preview_dir = cfg.exp_dir / PREVIEW_DIR
    preview_dir.mkdir(exist_ok=True)
    image_path = preview_dir / f"input_rgb_iter_{iteration:06d}.jpg"
    image = torch.movedim(roi_rgb[0], 0, 2).detach().cpu().numpy() * 255
    cv2.imwrite(str(image_path), image)
    np.save(preview_dir / "loss_history.npy", np.asarray(loss_history))
    write_loss_plot(preview_dir, loss_history)

    grid_res = cfg.preview_grid_res
    lin = np.linspace(-1, 1, grid_res)
    grid = np.asarray([[z, y, x] for x in lin for y in lin for z in lin], dtype="float32")
    grid_t = torch.from_numpy(grid).to(rotation_latent.device)
    with torch.no_grad():
        latent_grid = rotation_latent[:1].expand(grid_t.shape[0], -1)
        sdf_values = sdf_decoder(torch.cat([latent_grid, grid_t], dim=-1))
    volume = -sdf_values.view(grid_res, grid_res, grid_res).movedim(0, 2).movedim(1, 0).detach().cpu().numpy()
    vertices, triangles, _, _ = measure.marching_cubes(volume, level=0.001)
    vertices = vertices / (grid_res - 1) * 2.0 - 1.0
    mesh_path = preview_dir / f"reconstruction_iter_{iteration:06d}.obj"
    trimesh.Trimesh(vertices=vertices, faces=triangles).export(mesh_path)


def optimize_encoder_batch(
    cfg,
    batch,
    encoder,
    sdf_decoder,
    sdf_points,
    sdf_gt,
):
    roi_rgb = batch["roi_image"].to(cfg.device, non_blocking=True)
    target_R = batch_target_rotation(cfg, batch)
    img_rot_emb = encoder(roi_rgb=roi_rgb)

    sdf_loss = sdf_loss_for_batch(
        sdf_decoder=sdf_decoder,
        rot_emb=img_rot_emb,
        allo_R=target_R,
        sdf_points=sdf_points,
        sdf_gt=sdf_gt,
        points_per_item=cfg.points_per_item,
        clamping_distance=cfg.sdf_clamping_distance,
    )
    loss = cfg.sdf_loss_weight * sdf_loss

    return {
        "loss": loss,
        "sdf_loss": sdf_loss,
        "latent_align_loss": torch.zeros((), device=cfg.device),
        "roi_rgb": roi_rgb,
        "target_R": target_R,
        "rotation_latent": img_rot_emb.detach(),
    }


def optimize_teacher_supervised_batch(
    cfg,
    batch,
    encoder,
    sdf_decoder,
    teacher_latents,
    sdf_points,
    sdf_gt,
):
    roi_rgb = batch["roi_image"].to(cfg.device, non_blocking=True)
    target_R = batch_target_rotation(cfg, batch)
    img_rot_emb = encoder(roi_rgb=roi_rgb)

    teacher_idx = batch["teacher_latent_idx"].to(cfg.device, non_blocking=True).long()
    teacher_latent = F.normalize(teacher_latents(teacher_idx), dim=1)
    sdf_loss = sdf_loss_for_batch(
        sdf_decoder=sdf_decoder,
        rot_emb=teacher_latent,
        allo_R=target_R,
        sdf_points=sdf_points,
        sdf_gt=sdf_gt,
        points_per_item=cfg.points_per_item,
        clamping_distance=cfg.sdf_clamping_distance,
    )
    latent_align_loss = 1.0 - F.cosine_similarity(img_rot_emb, teacher_latent.detach(), dim=1).mean()

    loss = (
        cfg.sdf_loss_weight * sdf_loss
        + cfg.latent_alignment_weight * latent_align_loss
    )

    return {
        "loss": loss,
        "sdf_loss": sdf_loss,
        "latent_align_loss": latent_align_loss,
        "roi_rgb": roi_rgb,
        "target_R": target_R,
        "rotation_latent": img_rot_emb.detach(),
    }


def record_encoder_step(writer, phase, iteration, outputs, loss_history):
    total = float(outputs["loss"].detach().cpu())
    sdf = float(outputs["sdf_loss"].detach().cpu())
    latent_align = float(outputs["latent_align_loss"].detach().cpu())
    loss_history.append([iteration, total, sdf, latent_align])
    writer.add_scalar(f"{phase}/loss/total", total, iteration)
    writer.add_scalar(f"{phase}/loss/sdf", sdf, iteration)
    writer.add_scalar(f"{phase}/loss/latent_align", latent_align, iteration)


def saber_rotation_loss(cfg, outputs):
    return cfg.sdf_loss_weight * outputs["sdf_loss"] + cfg.latent_alignment_weight * outputs["latent_align_loss"]


def run_encoder_iterations(
    cfg,
    loader,
    encoder,
    sdf_decoder,
    optimizer,
    sdf_points,
    sdf_gt,
    writer,
    phase,
    start_iteration,
    num_iterations,
    loss_history,
    lr_scheduler=None,
    fixed_batch=None,
    teacher_latents=None,
):
    iter_step = start_iteration
    target_iteration = start_iteration + num_iterations
    total_batches = target_iteration
    tb_skip_steps = 0
    step_interval = cfg.log_every

    rot_losses = []
    total_losses = []
    sdf_losses = []
    latent_losses = []

    LOGGER.info("images:%d, target_batches:%d, phase:%s", len(loader.dataset), num_iterations, phase)
    LOGGER.info("start %s training ...", phase)

    optimizer.zero_grad()
    while iter_step < target_iteration:
        batch_iter = [fixed_batch] if fixed_batch is not None else loader
        for _, batch_data in enumerate(batch_iter):
            iter_step += 1
            if iter_step > target_iteration:
                break
            if iter_step > 2000:
                step_interval = max(step_interval, 200)

            if teacher_latents is None:
                outputs = optimize_encoder_batch(
                    cfg=cfg,
                    batch=batch_data,
                    encoder=encoder,
                    sdf_decoder=sdf_decoder,
                    sdf_points=sdf_points,
                    sdf_gt=sdf_gt,
                )
            else:
                outputs = optimize_teacher_supervised_batch(
                    cfg=cfg,
                    batch=batch_data,
                    encoder=encoder,
                    sdf_decoder=sdf_decoder,
                    teacher_latents=teacher_latents,
                    sdf_points=sdf_points,
                    sdf_gt=sdf_gt,
                )
            outputs["loss"].backward()
            optimizer.step()
            if lr_scheduler is not None:
                lr_scheduler.step()
            optimizer.zero_grad()

            total_loss = outputs["loss"].item()
            sdf_loss = outputs["sdf_loss"].item()
            latent_loss = outputs["latent_align_loss"].item()
            rot_loss = saber_rotation_loss(cfg, outputs).item()

            total_losses.append(total_loss)
            rot_losses.append(rot_loss)
            sdf_losses.append(sdf_loss)
            latent_losses.append(latent_loss)

            record_encoder_step(writer, phase, iter_step, outputs, loss_history)
            if iter_step > tb_skip_steps:
                writer.add_scalar(f"{phase}/Loss/0_total_loss", total_losses[-1], iter_step)
                writer.add_scalar(f"{phase}/Loss/1_rot_loss", rot_losses[-1], iter_step)
                writer.add_scalar(f"{phase}/Loss/2_sdf_loss", sdf_losses[-1], iter_step)
                writer.add_scalar(f"{phase}/Loss/3_latent_loss", latent_losses[-1], iter_step)
                writer.add_scalar(f"{phase}/Other/lr", optimizer.param_groups[0]["lr"], iter_step)
            writer.add_scalar(f"{phase}/lr/encoder", optimizer.param_groups[0]["lr"], iter_step)
            if len(optimizer.param_groups) > 1:
                writer.add_scalar(f"{phase}/lr/decoder", optimizer.param_groups[1]["lr"], iter_step)

            if (iter_step > 5 and iter_step < 50 and iter_step % 5 == 0) or (iter_step % step_interval) == 0:
                window = slice(-2000, None)
                logging_str = (
                    "[{} {:.1f}k/{}K], loss:{:.3f}, rot:{:.3f}"
                ).format(
                    phase,
                    iter_step / 1000,
                    total_batches // 1000,
                    np.mean(total_losses[window]),
                    np.mean(rot_losses[window]),
                )
                logging_str += ", sdf:{:.4f}, latent:{:.4f}".format(
                    np.mean(sdf_losses[window]),
                    np.mean(latent_losses[window]),
                )
                LOGGER.info(logging_str)

            if iter_step % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(cfg, iter_step, encoder, sdf_decoder)

            midpoint_iteration = (cfg.overfit_warmup_iters + cfg.max_iters) // 2
            if iter_step == midpoint_iteration:
                save_checkpoint(cfg, iter_step, encoder, sdf_decoder, tag="midpoint")

            if iter_step % cfg.preview_every == 1:
                write_preview(
                    cfg=cfg,
                    iteration=iter_step,
                    roi_rgb=outputs["roi_rgb"],
                    sdf_decoder=sdf_decoder,
                    rotation_latent=outputs["rotation_latent"],
                    loss_history=loss_history,
                )
    return iter_step
