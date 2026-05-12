import copy

RANDOM_SEED = 2022
ROTATION_LATENT_DIM = 1000
INPUT_IMG_SIZE = 256

DEEPSDF_CLAMPING_DISTANCE = 0.1
DEEPSDF_DECODER_SPEC = {
        "NetworkArch": "deep_sdf_decoder",
        "NetworkSpecs": {
                "dims": [512, 512, 512, 1512, 512, 512, 512, 512],
                "dropout": [0, 1, 2, 3, 4, 5, 6, 7],
                "dropout_prob": 0.2,
                "norm_layers": [0, 1, 2, 3, 4, 5, 6, 7],
                "latent_in": [4],
                "xyz_in_all": True,
                "use_tanh": False,
                "latent_dropout": False,
                "weight_norm": True,
        },
}


def load_deepsdf_decoder_spec():
        return copy.deepcopy(DEEPSDF_DECODER_SPEC)

DATASET_ROOT = "data/bop"
VOC_BG_ROOT = "VOCdevkit/VOC2012"

LOGGING_STEPS = 100

END_LR = 1e-5
START_LR = 5e-4
DECAY_WEIGHT = 1e-4

ZOOM_PAD_SCALE = 1.5
ZOOM_SCALE_RATIO = 0.25
ZOOM_SHIFT_RATIO = 0.25
COLOR_AUG_PROB = 0.8
CHANGE_BG_PROB = 0.8
RZ_ROTATION_AUG = True

DATASET_CONFIG = {
        "lm": {
                "width": 640,
                "height": 480,
                "id2cls": {v + 1: v for v in range(15)},
                "train_set": ["train_pbr"],
        },
        "lmo": {
                "width": 640,
                "height": 480,
                "id2cls": {1: 0, 5: 1, 6: 2, 8: 3, 9: 4, 10: 5, 11: 6, 12: 7},
                "train_set": ["train_pbr"],
        },
}

DATASET_TRAINING_CONFIG = {
        "lm": {
                "dataset_root": "data/bop",
                "decoder": {
                        "num_rotation_latents": 100000,
                        "batch_size": 25,
                        "max_iters": 22000,
                        "warmup_iters": 10000,
                        "points_per_item": 5000,
                        "num_sdf_samples": 60000,
                        "sdf_clamping_distance": DEEPSDF_CLAMPING_DISTANCE,
                },
                "encoder": {
                        "batch_size": 16,
                        "max_iters": 100000,
                        "num_workers": 4,
                        "log_every": 10,
                        "preview_every": 1000,
                        "preview_grid_res": 32,
                        "overfit_warmup_iters": 10000,
                        "overfit_subset_size": 1000,
                        "overfit_fixed_batch": False,
                        "latent_alignment_weight": 10.0,
                        "teacher_latent_lr": 1e-3,
                        "encoder_lr": START_LR,
                        "sdf_loss_weight": 200.0,
                        "lr_sdf": 3e-5,
                        "warmup_decoder_lr": 0.0,
                        "points_per_item": 5000,
                        "num_sdf_samples": 60000,
                        "sdf_clamping_distance": DEEPSDF_CLAMPING_DISTANCE,
                        "rotation_target": "allocentric",
                        "inplane_rotation_aug": True,
                },
        },
}

DATASET_TRAINING_CONFIG["lmo"] = copy.deepcopy(DATASET_TRAINING_CONFIG["lm"])


def load_dataset_training_config(dataset_name):
        if dataset_name not in DATASET_TRAINING_CONFIG:
                raise KeyError(f"Unknown dataset training config: {dataset_name}")
        return copy.deepcopy(DATASET_TRAINING_CONFIG[dataset_name])
