"""
pipeline/config.py — paths, constants, graph layouts.
"""
import os

# ============================================================
# Paths
# ============================================================
APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

JERK5_SKELETON_ROOT = os.environ.get(
    "JERK5_SKELETON_ROOT",
    os.path.join(APP_ROOT, "skeleton_extraction"),
)
JERK5_SKELETON_PROJECT = os.environ.get(
    "JERK5_SKELETON_PROJECT",
    APP_ROOT,
)

CHECKPOINTS_DIR = os.environ.get(
    "REFEREE_CHECKPOINTS_DIR",
    os.path.join(APP_ROOT, "checkpoints"),
)

STORAGE_DIR = os.environ.get(
    "REFEREE_STORAGE_DIR",
    os.path.join(APP_ROOT, "storage"),
)

# ============================================================
# Lift-specific config
# ============================================================
LIFT_CONFIG = {
    "snatch": {
        "target_T": 333,
        "label": "인상 (Snatch)",
        "ckpt_pattern": "stgcnpp_19node_C3_snatch_fold{k}_best.pth",
    },
    "clean_jerk": {
        "target_T": 666,
        "label": "용상 (Clean & Jerk)",
        "ckpt_pattern": "stgcnpp_19node_C3_clean_jerk_fold{k}_best.pth",
    },
}
N_FOLDS = 5
LABEL_NAMES = ("fail", "success")

# ============================================================
# Barbell tracking pipeline
# ============================================================
BARBELL_PIPELINE_DIR = os.environ.get(
    "BARBELL_PIPELINE_DIR",
    os.path.join(APP_ROOT, "barbell_pipeline"),
)
YOLO_MODEL_FILE = "5data_best.pt"

# ============================================================
# Graph layouts (H36M 17 + 2 barbell = 19)
# ============================================================
H36M_19NODE_GRAPH_LAYOUT = {
    "num_node": 19,
    "inward": [
        (1, 0), (2, 1), (3, 2),
        (4, 0), (5, 4), (6, 5),
        (7, 0), (8, 7), (9, 8), (10, 9),
        (11, 8), (12, 11), (13, 12),
        (14, 8), (15, 14), (16, 15),
        (17, 13),
        (18, 16),
    ],
    "center": 0,
}

H36M_JOINTS = (
    "pelvis", "right_hip", "right_knee", "right_ankle",
    "left_hip", "left_knee", "left_ankle",
    "spine", "thorax", "neck_nose", "head",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
)
H36M_SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]
H36M_L_WRIST = 13
H36M_R_WRIST = 16
BARBELL_L_IDX = 17
BARBELL_R_IDX = 18

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
