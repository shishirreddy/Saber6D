"""Saber rotation inference and ADD evaluation."""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import trimesh

from saber import config as cfg
from saber.lib import data_utils as misc
from saber.lib.data_utils import load_object_diameter
from saber.lib.inference_utils import (
    build_encoder,
    build_instance_records,
    crop_instance,
    load_rgb,
    load_translation_file,
    match_gt,
    read_scene_data,
    take_file_translation,
)
from saber.lib.saber_pose_utils import (
    add_error,
    inplane_rotation_matrices,
    load_rotation_codebook,
    nearest_codebook_rotation,
    rotate_batch_90,
    summarize_add,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Saber rotation with external translation.")
    parser.add_argument("--object-id", type=int, default=15)
    parser.add_argument("--dataset-name", default="lm")
    parser.add_argument("--dataset-root", default="data/bop")
    parser.add_argument("--split", default="test")
    parser.add_argument("--encoder-exp-dir", default=None)
    parser.add_argument("--encoder-checkpoint", default=None)
    parser.add_argument("--rotation-codebook-dir", default=None)
    parser.add_argument("--decoder-exp-dir", default=None)
    parser.add_argument("--detections-json", default=None)
    parser.add_argument("--box-source", choices=("gt", "detections"), default="gt")
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--max-detections", type=int, default=None)
    parser.add_argument("--translation-source", choices=("gt", "file", "zero"), default="gt")
    parser.add_argument("--translation-file", default=None)
    parser.add_argument("--rotation-target", choices=("allocentric", "egocentric"), default="allocentric")
    parser.add_argument("--no-test-time-augment", dest="test_time_augment", action="store_false")
    parser.add_argument("--num-model-points", type=int, default=5000)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    cfg.DATASET_ROOT = args.dataset_root
    cfg.INPUT_IMG_SIZE = 256

    dataset_dir = Path(args.dataset_root) / args.dataset_name
    model_dir = dataset_dir / "models"
    output_dir = Path(args.output_dir) if args.output_dir else Path("evaluation") / f"{args.dataset_name}_saber_rotation"
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_data = read_scene_data(dataset_dir, args.split)
    records = build_instance_records(args, dataset_dir, scene_data)
    translation_lookup = load_translation_file(args.translation_file) if args.translation_source == "file" else {}
    translation_cursor = defaultdict(int)

    decoder_exp_dir = args.decoder_exp_dir or f"Saber_Decoder/obj_{args.object_id:06d}_decoder"
    codebook_dir = args.rotation_codebook_dir or decoder_exp_dir
    codebook_latents, codebook_rotations = load_rotation_codebook(codebook_dir, device)
    encoder, checkpoint_path = build_encoder(args, device)

    mesh = trimesh.load(str(model_dir / f"obj_{args.object_id:06d}.ply"), process=False)
    model_points = np.asarray(mesh.vertices, dtype=np.float32)
    if args.num_model_points > 0 and model_points.shape[0] > args.num_model_points:
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        model_points = model_points[rng.choice(model_points.shape[0], args.num_model_points, replace=False)]
    diameter = load_object_diameter(model_dir, args.object_id)

    tta_rz = inplane_rotation_matrices(device) if args.test_time_augment else None
    result_rows = []
    json_rows = []
    add_values = []
    add_pass = []
    unmatched_gt = 0
    missing_translation = 0
    start_time = time.time()

    with torch.no_grad():
        for view_index, ((scene_id, im_id), instances) in enumerate(sorted(records.items()), start=1):
            scene_dir = dataset_dir / args.split / f"{scene_id:06d}"
            image = load_rgb(scene_dir, im_id)
            view_time_start = time.time()

            for inst_order, inst in enumerate(instances):
                roi_rgb = crop_instance(image, inst["bbox"]).to(device)
                if args.test_time_augment:
                    roi_eval = rotate_batch_90(roi_rgb.squeeze(0)).to(device)
                    latents = encoder(roi_rgb=roi_eval)
                    rotations, scores = nearest_codebook_rotation(latents, codebook_latents, codebook_rotations)
                    if args.rotation_target == "allocentric":
                        rotations = tta_rz.transpose(-1, -2) @ rotations
                    best = scores.argmax()
                    pred_target_R = rotations[best].detach().cpu()
                    score = float(scores[best].detach().cpu())
                else:
                    latent = encoder(roi_rgb=roi_rgb)
                    rotations, scores = nearest_codebook_rotation(latent, codebook_latents, codebook_rotations)
                    pred_target_R = rotations[0].detach().cpu()
                    score = float(scores[0].detach().cpu())

                gt_index, gt = match_gt(scene_data[scene_id], im_id, inst["obj_id"], inst["bbox"], inst["gt_index"])
                if args.translation_source == "gt" and gt is not None:
                    pred_t_mm = np.asarray(gt["cam_t_m2c"], dtype=np.float32)
                elif args.translation_source == "file":
                    pred_t_mm = take_file_translation(translation_lookup, translation_cursor, scene_id, im_id, inst["obj_id"])
                    if pred_t_mm is None:
                        missing_translation += 1
                        pred_t_mm = np.zeros(3, dtype=np.float32)
                else:
                    pred_t_mm = np.zeros(3, dtype=np.float32)

                if args.rotation_target == "allocentric":
                    pred_t_m = torch.as_tensor(pred_t_mm / 1000.0, dtype=torch.float32)
                    if torch.linalg.norm(pred_t_m) > 0:
                        pred_R = (misc.rotation_from_Allo2Ego(pred_t_m) @ pred_target_R).numpy()
                    else:
                        pred_R = pred_target_R.numpy()
                else:
                    pred_R = pred_target_R.numpy()

                add = None
                add_ok = None
                if gt is not None:
                    gt_R = np.asarray(gt["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
                    gt_t_mm = np.asarray(gt["cam_t_m2c"], dtype=np.float32)
                    add = add_error(model_points, pred_R, pred_t_mm, gt_R, gt_t_mm)
                    add_ok = add < 0.1 * diameter
                    add_values.append(add)
                    add_pass.append(add_ok)
                else:
                    unmatched_gt += 1

                row = {
                    "scene_id": int(scene_id),
                    "im_id": int(im_id),
                    "obj_id": int(inst["obj_id"]),
                    "score": float(inst["score"]) * score,
                    "R": pred_R,
                    "t": pred_t_mm.reshape(3),
                    "time": 0.0,
                }
                result_rows.append(row)
                json_rows.append(
                    {
                        "scene_id": row["scene_id"],
                        "im_id": row["im_id"],
                        "obj_id": row["obj_id"],
                        "score": row["score"],
                        "R": pred_R.reshape(-1).tolist(),
                        "t": pred_t_mm.reshape(-1).tolist(),
                        "gt_index": gt_index,
                        "add_mm": add,
                        "add_0.1d": add_ok,
                    }
                )

            view_time = time.time() - view_time_start
            for row in result_rows[-len(instances) :]:
                row["time"] = view_time
            if view_index % cfg.LOGGING_STEPS == 0:
                print(f"Processed {view_index} / {len(records)} images")

    result_name = f"saber_{args.dataset_name}_{args.split}_obj{args.object_id:06d}.csv"
    with open(output_dir / result_name, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        writer.writeheader()
        for row in result_rows:
            writer.writerow(
                {
                    "scene_id": row["scene_id"],
                    "im_id": row["im_id"],
                    "obj_id": row["obj_id"],
                    "score": f"{row['score']:.9g}",
                    "R": " ".join(f"{v:.9g}" for v in row["R"].reshape(-1)),
                    "t": " ".join(f"{v:.9g}" for v in row["t"].reshape(-1)),
                    "time": f"{row['time']:.6f}",
                }
            )

    summary = summarize_add(add_values, add_pass, diameter, args.object_id, len(result_rows), unmatched_gt)
    summary.update(
        {
            "translation_source": args.translation_source,
            "missing_file_translations": int(missing_translation),
            "encoder_checkpoint": str(checkpoint_path),
            "rotation_codebook_dir": str(codebook_dir),
            "runtime_sec": float(time.time() - start_time),
        }
    )
    with open(output_dir / "saber_pose_results.json", "w") as fp:
        json.dump(json_rows, fp, indent=2)
    with open(output_dir / "add_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print(output_dir / result_name)
    print("ADD summary:", summary)


if __name__ == "__main__":
    main()
