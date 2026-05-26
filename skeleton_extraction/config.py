"""
config.py — skeleton_extraction 파이프라인 설정

현재 기본 구성:
- Stage 1: ViTPose-B 2D pose
  - RTMDet-nano detector 사용 가능 시 활용
  - 현재 환경에서 RTMDet가 불가능하면 detectorless bbox search/tracking으로 fallback
- Stage 2: MotionAGFormer-S 3D lifting
- Stage 2.5: SynSP temporal refinement
"""
import os

# ============================================================
# 프로젝트 루트 경로
# ============================================================
PIPELINE_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_ROOT)


def _first_existing(paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None

# ============================================================
# 입출력 경로
# ============================================================
INPUT_VIDEO_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "clip", "weightlifting-dev_clip_KNSF_day1_001.mp4"),
    os.path.join(PROJECT_ROOT, "sample", "weightlifting-dev_clip_KNSF_day1_001.mp4"),
    os.path.join(PROJECT_ROOT, "Clip_LosslessCut", "KNSF_day6_001.mp4"),
]
INPUT_VIDEO = _first_existing(INPUT_VIDEO_CANDIDATES) or INPUT_VIDEO_CANDIDATES[1]

INPUT_VIDEO_DIR_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "clip"),
    os.path.join(PROJECT_ROOT, "sample"),
    os.path.join(PROJECT_ROOT, "Clip_LosslessCut"),
]
INPUT_VIDEO_DIR = _first_existing(INPUT_VIDEO_DIR_CANDIDATES) or INPUT_VIDEO_DIR_CANDIDATES[1]
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

KEYPOINTS_2D_PATH = os.path.join(OUTPUT_DIR, "keypoints_2d.npy")
KEYPOINTS_3D_PATH = os.path.join(OUTPUT_DIR, "keypoints_3d.npy")
KEYPOINTS_3D_REFINED_PATH = os.path.join(OUTPUT_DIR, "keypoints_3d_refined.npy")
SKELETON_STGCN_PATH = os.path.join(OUTPUT_DIR, "skeleton_stgcn.npy")
SKELETON_CSV_PATH = os.path.join(OUTPUT_DIR, "skeleton.csv")
VISUALIZED_VIDEO_PATH = os.path.join(OUTPUT_DIR, "visualized.mp4")

# ============================================================
# 체크포인트 경로
# ============================================================
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RTMDET_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth")
VITPOSE_CHECKPOINT = os.path.join(
    CHECKPOINTS_DIR,
    "td-hm_ViTPose-base_8xb64-210e_coco-256x192-216eae50_20230314.pth",
)

MOTIONAGFORMER_CUSTOM_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "motionagformer-s-ap3d.pth.tr")
MOTIONAGFORMER_OFFICIAL_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "motionagformer-s-h36m.pth.tr")
MOTIONAGFORMER_CHECKPOINT_CANDIDATES = [
    MOTIONAGFORMER_CUSTOM_CHECKPOINT,
    MOTIONAGFORMER_OFFICIAL_CHECKPOINT,
]
MOTIONAGFORMER_CHECKPOINT_FILE_ID = "1DrF7WZdDvRPsH12gQm5DPXbviZ4waYFf"
MOTIONAGFORMER_CHECKPOINT_URL = (
    "https://drive.google.com/file/d/1DrF7WZdDvRPsH12gQm5DPXbviZ4waYFf/view?usp=sharing"
)

SYNSP_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "synsp_h36m_fcn_3D.pth.tar")
SYNSP_CHECKPOINT_FILE_ID = "1vZpr9l-ljAy4zJGbhOyFCXC0idPvhECG"
SYNSP_CHECKPOINT_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1eZAXlF1cSbMuswyPCmWe-3oWS_3g6uk0?usp=sharing"
)

# ============================================================
# 외부 레포지토리 경로
# ============================================================
MMPOSE_REPO_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "repos", "mmpose"),
    os.path.join(PROJECT_ROOT, "skeleton_extraction_rtmpose", "repos", "mmpose"),
    os.path.join(PROJECT_ROOT, "archive", "legacy_pipelines", "skeleton_extraction_rtmpose", "repos", "mmpose"),
]
MOTIONAGFORMER_REPO_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "repos", "MotionAGFormer"),
]
SYNSP_REPO_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "repos", "SynSP"),
]

# ============================================================
# 디바이스 설정
# ============================================================
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# TF32 활성화 (Ada Lovelace GPU, 정확도 손실 무시 가능: max 0.36mm)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ============================================================
# RTMDet-nano 사람 탐지 설정
# ============================================================
RTMDET_CONFIG_CANDIDATES = []
for mmpose_repo in MMPOSE_REPO_CANDIDATES:
    RTMDET_CONFIG_CANDIDATES.extend([
        os.path.join(
            mmpose_repo,
            "projects", "rtmpose", "rtmdet", "person",
            "rtmdet_nano_320-8xb32_coco-person.py",
        ),
        os.path.join(
            mmpose_repo,
            "demo", "mmdetection_cfg",
            "rtmdet_nano_320-8xb32_coco-person.py",
        ),
    ])
RTMDET_CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmpose/"
    "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth"
)
RTMDET_CONFIG = _first_existing(RTMDET_CONFIG_CANDIDATES) or RTMDET_CONFIG_CANDIDATES[0]
DET_SCORE_THRESHOLD = 0.5
DET_INTERVAL = 5
USE_RTMDET_DETECTOR = True

# ============================================================
# ViTPose-B 2D Pose 설정 (256x192, COCO pretrained, heatmap)
# ============================================================
VITPOSE_CONFIG_CANDIDATES = []
for mmpose_repo in MMPOSE_REPO_CANDIDATES:
    VITPOSE_CONFIG_CANDIDATES.append(
        os.path.join(
            mmpose_repo,
            "configs", "body_2d_keypoint", "topdown_heatmap", "coco",
            "td-hm_ViTPose-base_8xb64-210e_coco-256x192.py",
        ))
VITPOSE_CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/"
    "td-hm_ViTPose-base_8xb64-210e_coco-256x192-216eae50_20230314.pth"
)
VITPOSE_CONFIG = _first_existing(VITPOSE_CONFIG_CANDIDATES) or VITPOSE_CONFIG_CANDIDATES[0]
BBOX_PADDING = 1.25
TRACK_BBOX_PADDING = 1.35
TRACK_BBOX_EXPAND_RATIO = 1.75
TRACK_BBOX_VISIBLE_CONF = 0.15
TRACK_BBOX_RETRY_SCORE = 0.30
TRACK_BBOX_RESET_SCORE = 0.08
TRACK_BBOX_MIN_JOINTS = 4
TRACK_BBOX_MIN_SIZE_RATIO = 0.12

# ============================================================
# MotionAGFormer-S 3D Lifting 설정
# ============================================================
AGFORMER_N_FRAMES = 81
AGFORMER_N_LAYERS = 26
AGFORMER_DIM_IN = 3
AGFORMER_DIM_FEAT = 64
AGFORMER_DIM_REP = 512
AGFORMER_DIM_OUT = 3
AGFORMER_MLP_RATIO = 4
AGFORMER_NUM_HEADS = 8
AGFORMER_NUM_JOINTS = 17
AGFORMER_NEIGHBOUR_NUM = 2
AGFORMER_BATCH_SIZE = 64

# ============================================================
# SynSP 3D Pose Refinement 설정
# ============================================================
SYNSP_WINDOW_SIZE = 8
SYNSP_D_MODEL = 128
SYNSP_N_LAYERS = 4
SYNSP_N_HEAD = 4
SYNSP_D_K = 64
SYNSP_D_V = 64

# ============================================================
# COCO 17 Keypoints 정의 (RTMPose 출력)
# ============================================================
COCO_KEYPOINTS = [
    "nose",            # 0
    "left_eye",        # 1
    "right_eye",       # 2
    "left_ear",        # 3
    "right_ear",       # 4
    "left_shoulder",   # 5
    "right_shoulder",  # 6
    "left_elbow",      # 7
    "right_elbow",     # 8
    "left_wrist",      # 9
    "right_wrist",     # 10
    "left_hip",        # 11
    "right_hip",       # 12
    "left_knee",       # 13
    "right_knee",      # 14
    "left_ankle",      # 15
    "right_ankle",     # 16
]

COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

# ============================================================
# H36M 17 Joints 정의 (TCPFormer 입출력)
# ============================================================
H36M_JOINTS = [
    "pelvis",          # 0
    "right_hip",       # 1
    "right_knee",      # 2
    "right_ankle",     # 3
    "left_hip",        # 4
    "left_knee",       # 5
    "left_ankle",      # 6
    "spine",           # 7
    "thorax",          # 8
    "neck_nose",       # 9
    "head",            # 10
    "left_shoulder",   # 11
    "left_elbow",      # 12
    "left_wrist",      # 13
    "right_shoulder",  # 14
    "right_elbow",     # 15
    "right_wrist",     # 16
]

H36M_SKELETON = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]

H36M_FLIP_LEFT = [4, 5, 6, 11, 12, 13]
H36M_FLIP_RIGHT = [1, 2, 3, 14, 15, 16]

# ============================================================
# COCO → H36M 매핑 인덱스 (MHFormer 방식)
# ============================================================
H36M_COCO_ORDER = [9, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
COCO_ORDER = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SPPLE_KEYPOINTS = [10, 8, 0, 7]

# ============================================================
# 시각화 설정
# ============================================================
VIS_JOINT_COLOR = (0, 255, 0)
VIS_JOINT_LOW_CONF_COLOR = (0, 255, 255)
VIS_BONE_COLOR = (255, 255, 0)
VIS_JOINT_RADIUS = 4
VIS_BONE_THICKNESS = 2
VIS_CONFIDENCE_THRESHOLD = 0.3
VIS_FONT_SCALE = 0.6
VIS_FONT_THICKNESS = 1
VIS_DEPTH_NEAR_COLOR = (0, 0, 255)
VIS_DEPTH_FAR_COLOR = (255, 0, 0)

# ============================================================
# ST-GCN 출력 설정
# ============================================================
STGCN_NUM_CHANNELS = 3
STGCN_NUM_JOINTS = 17
STGCN_NUM_PERSONS = 1
