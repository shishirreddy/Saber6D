# SABER-6D

**Shape Representation Based Implicit Object Pose Estimation**

This repository contains research code for **SABER-6D**, an RGB-based 6D object pose estimation pipeline developed for the ICCV workshop paper:

> **SABER-6D: Shape Representation Based Implicit Object Pose Estimation**
> Shishir Reddy Vutukur, Mengkejiergeli Ba, Benjamin Busam, Matthias Kayser, Gurprit Singh
> [Published version / DOI](https://doi.org/10.1007/978-3-031-91569-7_5) · [arXiv:2408.05867](https://arxiv.org/abs/2408.05867)

SABER-6D proposes a shape-representation-driven approach for monocular 6D object pose estimation. SABER learns an implicit shape representation of the object at a target pose using an encoder–decoder framework. The encoder predicts rotation-aware latent embedding from the input image, while a DeepSDF-based decoder reconstructs the object shape at the same rotation conditioned on the latent embedding. By learning pose through shape reconstruction, the method captures the geometry and rotational structure of objects more naturally than correspondence-based approaches. SABER can handle symmetric objects without requiring explicit symmetry labels or handcrafted symmetry handling. Since the model learns the full shape representation rather than relying on unique point correspondences, multiple equivalent symmetric poses map to consistent shape embeddings, making the framework inherently symmetry-aware. The pipeline estimates only rotation while an off-the-shelf network like SC-6D is employed for translation estimation during evaluation.

---

## Highlights

- **Two-stage rotation training**
  - Stage 1: DeepSDF decoder pretraining with one latent per sampled rotation.
  - Stage 2: Saber RGB encoder-decoder training from object crops.
- **Teacher warmup**
  - Fixed decoder and fixed rotation-codebook teacher latents by default.
  - 10k warmup iterations before direct encoder-to-decoder SDF training.
- **Rotation codebooks**
  - Build an encoder-observed codebook from PBR images.
- **Evaluation**
  - Find nearest neighbor to the latent in codebook predicted from query image to estimate the final rotation.

---

## Repository Layout

```text
saber-6dpose/
├── saber/
│   ├── train.py                           # Unified entrypoint for decoder and encoder stages
│   ├── train_decoder.py                   # Stage 1: DeepSDF decoder pretraining
│   ├── train_encoder.py                   # Stage 2: Rotation encoder training
│   ├── build_encoder_codebook.py          # Build codebooks from encoder predictions on training images
│   ├── inference.py                       # Saber rotation inference and ADD evaluation
│   ├── dataset.py                         # BOP dataloader for image crops derived from SC-6D
│   ├── config.py                          # Dataset-specific training settings
│   ├── lib/
│   │   ├── codebook_utils.py              # Codebook export utilities
│   │   ├── data_utils.py                  # BOP geometry, crop, and mesh utilities
│   │   ├── decoder_training_utils.py      # Decoder training support code
│   │   ├── encoder_training_utils.py      # Encoder training support code
│   │   ├── inference_utils.py             # BOP parsing, crop, TTA, and translation utilities
│   │   └── saber_pose_utils.py            # Rotation codebook and ADD utilities
│   └── networks/
│       ├── encoder.py
│       └── deep_sdf_decoder.py
├── ReadMe.md
└── requirements.txt
```

---

## Installation

Create a Python environment

```bash
conda create -n saber6d python=3.10 -y
conda activate saber6d

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Data Layout

The code expects BOP-style datasets. For LineMOD:

```text
data/bop/lm/
├── models/
│   ├── obj_000001.ply
│   ├── obj_000015.ply
│   └── models_info.json
├── train_pbr/
├── test/
└── bop22_default_detections_and_segmentations/
    └── cosypose_maskrcnn_pbr/
```

---

## Training

### Stage 1: Train the DeepSDF Rotation Decoder

The decoder learns a shape representation conditioned on a rotation latent in an autodecoder manner.

```bash
python -m saber.train \
  --stage decoder \
  --object-id 15 \
  --dataset-name lm \
  --decoder-exp-dir Saber_Decoder/obj_000015_decoder
```

### Stage 2: Train the Saber Rotation Encoder

The encoder starts from the pretrained decoder. Warmup uses fixed teacher latents from the decoder rotation codebook; direct training then uses:

```text
RGB crop -> encoder latent -> decoder SDF loss
```

```bash
python -m saber.train \
  --stage encoder \
  --object-id 15 \
  --dataset-name lm \
  --encoder-exp-dir Saber_EncoderDecoder/obj_000015_encoder_decoder \
  --decoder-exp-dir Saber_Decoder/obj_000015_decoder
```

Resume encoder training:

```bash
python -m saber.train \
  --stage encoder \
  --object-id 15 \
  --dataset-name lm \
  --encoder-exp-dir Saber_EncoderDecoder/obj_000015_encoder_decoder \
  --decoder-exp-dir Saber_Decoder/obj_000015_decoder \
  --resume-encoder
```

## Rotation Codebooks

The encoder predicts a latent vector. Pose evaluation maps this latent back to a rotation matrix with an encoder-observed codebook built from training images.

### Build an Encoder-Observed Codebook

Run training images through the final encoder and pair each predicted latent with the crop's GT rotation.

```bash
python -m saber.build_encoder_codebook \
  --object-id 15 \
  --dataset-root data/bop \
  --dataset-name lm \
  --encoder-exp-dir Saber_EncoderDecoder/obj_000015_encoder_decoder \
  --output-dir Saber_Codebooks/obj_000015_encoder_observed_rotation_codebook
```

The codebook stores 0/90/180/270 in-plane variants by default:

```text
N training crops -> 4N codebook entries
```

---

## Evaluation

### With CosyPose/BOP22 Detections

Use detections that match the dataset and split being evaluated.

```bash
python -m saber.inference \
  --object-id 15 \
  --box-source detections \
  --translation-source file \
  --translation-file path/to/sc6d_or_bop_results.csv \
  --detections-json data/bop/lm/bop22_default_detections_and_segmentations/cosypose_maskrcnn_pbr/challenge2022-524061_lmo-test.json \
  --dataset-root data/bop \
  --dataset-name lm \
  --split test \
  --encoder-exp-dir Saber_EncoderDecoder/obj_000015_encoder_decoder \
  --rotation-codebook-dir Saber_Codebooks/obj_000015_encoder_observed_rotation_codebook
```

---

## Citation

If you use this code, please cite SABER-6D:

```bibtex
@inproceedings{vutukur2025saber6d,
  title     = {SABER-6D: Shape Representation Based Implicit Object Pose Estimation},
  author    = {Vutukur, Shishir Reddy and Ba, Mengkejiergeli and Busam, Benjamin and Kayser, Matthias and Singh, Gurprit},
  booktitle = {Computer Vision -- ECCV 2024 Workshops},
  series    = {Lecture Notes in Computer Science},
  volume    = {15623},
  pages     = {60--72},
  publisher = {Springer},
  year      = {2025},
  doi       = {10.1007/978-3-031-91569-7_5},
  url       = {https://arxiv.org/abs/2408.05867}
}
```
