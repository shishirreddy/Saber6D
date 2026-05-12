"""Inference utilities."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from saber import config as cfg
from saber.lib import data_utils as misc
from saber.networks.encoder import SaberRotationEncoder


def read_scene_data(dataset_dir, split):
    scene_data = {}
    split_dir = dataset_dir / split
    for scene_dir in sorted(split_dir.iterdir()):
        if not scene_dir.is_dir() or not scene_dir.name.startswith("00"):
            continue
        scene_id = int(scene_dir.name)
        with open(scene_dir / "scene_camera.json", "r") as fp:
            cameras = json.load(fp)
        with open(scene_dir / "scene_gt.json", "r") as fp:
            gt = json.load(fp)
        with open(scene_dir / "scene_gt_info.json", "r") as fp:
            gt_info = json.load(fp)
        scene_data[scene_id] = {"camera": cameras, "gt": gt, "gt_info": gt_info}
    return scene_data


def build_instance_records(args, dataset_dir, scene_data):
    records = defaultdict(list)
    if args.box_source == "detections":
        det_path = Path(args.detections_json) if args.detections_json else sorted(
            (dataset_dir / "bop22_default_detections_and_segmentations").glob("**/*.json")
        )[0]
        with open(det_path, "r") as fp:
            detections = json.load(fp)
        for det in detections:
            obj_id = int(det.get("category_id", det.get("obj_id")))
            score = float(det.get("score", 1.0))
            if obj_id != args.object_id or score < args.score_threshold:
                continue
            x, y, w, h = det["bbox"]
            records[(int(det["scene_id"]), int(det.get("image_id", det.get("im_id"))))].append(
                {
                    "obj_id": obj_id,
                    "score": score,
                    "bbox": np.asarray([x, y, x + w, y + h], dtype=np.float32),
                    "gt_index": None,
                }
            )
    else:
        for scene_id, scene in scene_data.items():
            for im_id_str, gt_list in scene["gt"].items():
                for gt_index, gt in enumerate(gt_list):
                    obj_id = int(gt["obj_id"])
                    if obj_id != args.object_id:
                        continue
                    x, y, w, h = scene["gt_info"][im_id_str][gt_index]["bbox_visib"]
                    records[(int(scene_id), int(im_id_str))].append(
                        {
                            "obj_id": obj_id,
                            "score": 1.0,
                            "bbox": np.asarray([x, y, x + w, y + h], dtype=np.float32),
                            "gt_index": gt_index,
                        }
                    )

    if args.max_detections is None:
        return dict(records)

    kept = defaultdict(list)
    count = 0
    for key in sorted(records):
        for item in records[key]:
            if count >= args.max_detections:
                return dict(kept)
            kept[key].append(item)
            count += 1
    return dict(kept)


def bbox_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_gt(scene, im_id, obj_id, bbox, gt_index=None):
    gt_list = scene["gt"][str(im_id)]
    gt_info = scene["gt_info"][str(im_id)]
    if gt_index is not None:
        return gt_index, gt_list[gt_index]

    best_index = None
    best_iou = -1.0
    for cand_index, gt in enumerate(gt_list):
        if int(gt["obj_id"]) != int(obj_id):
            continue
        x, y, w, h = gt_info[cand_index]["bbox_visib"]
        iou = bbox_iou(bbox, [x, y, x + w, y + h])
        if iou > best_iou:
            best_iou = iou
            best_index = cand_index
    if best_index is None:
        return None, None
    return best_index, gt_list[best_index]


def load_translation_file(path):
    path = Path(path)
    by_key = defaultdict(list)
    if path.suffix.lower() == ".json":
        with open(path, "r") as fp:
            rows = json.load(fp)
    else:
        with open(path, "r", newline="") as fp:
            rows = list(csv.DictReader(fp))

    for row in rows:
        scene_id = int(row.get("scene_id"))
        im_id = int(row.get("im_id", row.get("image_id")))
        obj_id = int(row.get("obj_id", row.get("category_id")))
        value = row["t"]
        t = np.fromstring(value, sep=" ", dtype=np.float32) if isinstance(value, str) else np.asarray(value, dtype=np.float32)
        by_key[(scene_id, im_id, obj_id)].append(t.reshape(3))
    return by_key


def take_file_translation(translation_lookup, cursor, scene_id, im_id, obj_id):
    key = (int(scene_id), int(im_id), int(obj_id))
    values = translation_lookup.get(key, [])
    index = cursor[key]
    cursor[key] += 1
    if index >= len(values):
        return None
    return values[index]


def load_rgb(scene_dir, im_id):
    for subdir, suffix in (("rgb", "png"), ("rgb", "jpg"), ("gray", "tif")):
        path = scene_dir / subdir / f"{im_id:06d}.{suffix}"
        if path.exists():
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            return image
    raise FileNotFoundError(scene_dir)


def crop_instance(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    cx = min((x1 + x2) * 0.5, w)
    cy = min((y1 + y2) * 0.5, h)
    bw = max(1.0, min(x2 - x1, w))
    bh = max(1.0, min(y2 - y1, h))
    box_scale = max(bw, bh) * cfg.ZOOM_PAD_SCALE
    center = np.asarray([cx, cy], dtype=np.float32)
    crop = misc.crop_resize_by_warp_affine(image, center, box_scale, cfg.INPUT_IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    return torch.as_tensor(crop.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0) / 255.0


def build_encoder(args, device):
    encoder_exp_dir = args.encoder_exp_dir or f"Saber_EncoderDecoder/obj_{args.object_id:06d}_encoder_decoder"
    checkpoint_path = args.encoder_checkpoint or str(Path(encoder_exp_dir) / "checkpoints" / "encoder_latest.pth")
    encoder = SaberRotationEncoder(cfg.ROTATION_LATENT_DIM).to(device)
    encoder.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model_state_dict"])
    encoder.eval()
    return encoder, checkpoint_path
