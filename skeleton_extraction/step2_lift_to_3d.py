"""
step2_lift_to_3d.py - MotionAGFormer-S로 2D -> 3D lifting

우선순위:
- checkpoints/motionagformer-s-ap3d.pth.tr 가 있으면 사용
- 없으면 공식 MotionAGFormer-S H36M checkpoint를 자동 다운로드해 사용

파이프라인:
  1) COCO 17 keypoints -> H36M 17 joints 매핑
  2) 2D 좌표 정규화 (-1 ~ 1)
  3) MotionAGFormer-S sliding window 추론 (81프레임 윈도우)
  4) 3D 좌표 출력
"""
import os
import sys
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict
from tqdm import tqdm

from config import (
    MOTIONAGFORMER_CHECKPOINT_CANDIDATES,
    MOTIONAGFORMER_CUSTOM_CHECKPOINT,
    MOTIONAGFORMER_OFFICIAL_CHECKPOINT,
    MOTIONAGFORMER_CHECKPOINT_FILE_ID,
    MOTIONAGFORMER_REPO_CANDIDATES,
    DEVICE,
    AGFORMER_N_FRAMES, AGFORMER_N_LAYERS, AGFORMER_DIM_IN,
    AGFORMER_DIM_FEAT, AGFORMER_DIM_REP, AGFORMER_DIM_OUT,
    AGFORMER_MLP_RATIO, AGFORMER_NUM_HEADS, AGFORMER_NUM_JOINTS,
    AGFORMER_NEIGHBOUR_NUM, AGFORMER_BATCH_SIZE,
    H36M_COCO_ORDER, COCO_ORDER, SPPLE_KEYPOINTS,
    H36M_FLIP_LEFT, H36M_FLIP_RIGHT,
    KEYPOINTS_2D_PATH, KEYPOINTS_3D_PATH, OUTPUT_DIR, INPUT_VIDEO,
)


# ============================================================
# 경로 / 다운로드 유틸리티
# ============================================================

def _existing_first(paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None


def _resolve_motionagformer_repo() -> str:
    repo_path = _existing_first(MOTIONAGFORMER_REPO_CANDIDATES)
    if repo_path is None:
        candidates = "\n  - ".join(MOTIONAGFORMER_REPO_CANDIDATES)
        raise FileNotFoundError(f"MotionAGFormer repo not found. Checked:\n  - {candidates}")
    return repo_path


def _download_motionagformer_checkpoint() -> str:
    try:
        import gdown
    except ImportError as e:
        raise ImportError(
            "MotionAGFormer checkpoint download requires gdown. "
            "Install it in the active venv: pip install gdown"
        ) from e

    os.makedirs(os.path.dirname(MOTIONAGFORMER_OFFICIAL_CHECKPOINT), exist_ok=True)
    if not os.path.exists(MOTIONAGFORMER_OFFICIAL_CHECKPOINT):
        print("[Step2] downloading official MotionAGFormer-S checkpoint...")
        gdown.download(
            id=MOTIONAGFORMER_CHECKPOINT_FILE_ID,
            output=MOTIONAGFORMER_OFFICIAL_CHECKPOINT,
            quiet=False,
            fuzzy=True,
        )

    if not os.path.exists(MOTIONAGFORMER_OFFICIAL_CHECKPOINT):
        raise FileNotFoundError(
            "MotionAGFormer checkpoint download failed.\n"
            f"Expected: {MOTIONAGFORMER_OFFICIAL_CHECKPOINT}"
        )

    return MOTIONAGFORMER_OFFICIAL_CHECKPOINT


def _resolve_motionagformer_checkpoint() -> str:
    checkpoint_path = _existing_first(MOTIONAGFORMER_CHECKPOINT_CANDIDATES)
    if checkpoint_path is not None:
        return checkpoint_path
    return _download_motionagformer_checkpoint()


# ============================================================
# COCO 17 -> H36M 17 키포인트 변환 (MHFormer 방식)
# ============================================================

def coco_to_h36m(keypoints_coco):
    """
    COCO 17 keypoints를 H36M 17 joints로 변환.

    Args:
        keypoints_coco: (T, 17, 2 or 3)
    Returns:
        keypoints_h36m: (T, 17, 2 or 3)
    """
    temporal = keypoints_coco.shape[0]
    last_dim = keypoints_coco.shape[2]

    keypoints_h36m = np.zeros_like(keypoints_coco, dtype=np.float32)
    htps_keypoints = np.zeros((temporal, 4, last_dim), dtype=np.float32)

    if last_dim >= 2:
        htps_keypoints[:, 0, 0] = np.mean(keypoints_coco[:, 1:5, 0], axis=1)
        htps_keypoints[:, 0, 1] = (
            np.sum(keypoints_coco[:, 1:3, 1], axis=1) - keypoints_coco[:, 0, 1]
        )
        htps_keypoints[:, 1, :2] = np.mean(keypoints_coco[:, 5:7, :2], axis=1)
        htps_keypoints[:, 1, :2] += (
            (keypoints_coco[:, 0, :2] - htps_keypoints[:, 1, :2]) / 3.0
        )
        htps_keypoints[:, 2, :2] = np.mean(keypoints_coco[:, 11:13, :2], axis=1)
        htps_keypoints[:, 3, :2] = np.mean(
            keypoints_coco[:, [5, 6, 11, 12], :2], axis=1
        )

    if last_dim == 3:
        htps_keypoints[:, 0, 2] = np.mean(keypoints_coco[:, 1:5, 2], axis=1)
        htps_keypoints[:, 1, 2] = np.mean(keypoints_coco[:, 5:7, 2], axis=1)
        htps_keypoints[:, 2, 2] = np.mean(keypoints_coco[:, 11:13, 2], axis=1)
        htps_keypoints[:, 3, 2] = np.mean(keypoints_coco[:, [5, 6, 11, 12], 2], axis=1)

    keypoints_h36m[:, SPPLE_KEYPOINTS, :] = htps_keypoints
    keypoints_h36m[:, H36M_COCO_ORDER, :] = keypoints_coco[:, COCO_ORDER, :]

    if last_dim >= 2:
        keypoints_h36m[:, 9, :2] -= (
            (keypoints_h36m[:, 9, :2] - np.mean(keypoints_coco[:, 5:7, :2], axis=1)) / 4.0
        )
        keypoints_h36m[:, 7, 0] += 0.3 * (
            keypoints_h36m[:, 7, 0]
            - np.mean(keypoints_h36m[:, [0, 8], 0], axis=1)
        )
        keypoints_h36m[:, 8, 1] -= (
            (np.mean(keypoints_coco[:, 1:3, 1], axis=1) - keypoints_coco[:, 0, 1])
            * 2.0 / 3.0
        )

    return keypoints_h36m


# ============================================================
# 2D 좌표 정규화
# ============================================================

def normalize_screen_coordinates(keypoints_2d, w, h):
    """2D keypoint 좌표를 [-1, 1] 범위로 정규화."""
    result = keypoints_2d.copy()
    result[..., 0] = result[..., 0] / w * 2 - 1
    result[..., 1] = result[..., 1] / w * 2 - h / w
    return result


# ============================================================
# Flip augmentation
# ============================================================

def flip_data(data):
    """2D/3D keypoint 좌우 반전. data: (B, T, 17, C)"""
    flipped = data.clone()
    flipped[..., 0] *= -1
    left = H36M_FLIP_LEFT
    right = H36M_FLIP_RIGHT
    flipped[:, :, left + right, :] = flipped[:, :, right + left, :]
    return flipped


# ============================================================
# MotionAGFormer-S 모델 로드
# ============================================================

def _load_motionagformer_model(device):
    """MotionAGFormer-S 모델 로드."""
    motionagformer_repo = _resolve_motionagformer_repo()
    checkpoint_path = _resolve_motionagformer_checkpoint()

    if motionagformer_repo not in sys.path:
        sys.path.insert(0, motionagformer_repo)

    from model.MotionAGFormer import MotionAGFormer

    print("[Step2] MotionAGFormer-S model loading...")
    model = MotionAGFormer(
        n_layers=AGFORMER_N_LAYERS,       # 16
        dim_in=AGFORMER_DIM_IN,           # 3
        dim_feat=AGFORMER_DIM_FEAT,       # 128
        dim_rep=AGFORMER_DIM_REP,         # 512
        dim_out=AGFORMER_DIM_OUT,         # 3
        mlp_ratio=AGFORMER_MLP_RATIO,     # 4
        act_layer=nn.GELU,
        attn_drop=0.0,
        drop=0.0,
        drop_path=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        use_adaptive_fusion=True,
        num_heads=AGFORMER_NUM_HEADS,     # 8
        qkv_bias=False,
        qkv_scale=None,
        hierarchical=False,
        num_joints=AGFORMER_NUM_JOINTS,   # 17
        use_temporal_similarity=True,
        temporal_connection_len=1,
        use_tcn=False,
        graph_only=False,
        neighbour_num=AGFORMER_NEIGHBOUR_NUM,  # 2
        n_frames=AGFORMER_N_FRAMES,       # 243
    )

    checkpoint_label = (
        "custom AP3D"
        if os.path.abspath(checkpoint_path) == os.path.abspath(MOTIONAGFORMER_CUSTOM_CHECKPOINT)
        else "official H36M"
    )
    print(f"[Step2] checkpoint ({checkpoint_label}): {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    cleaned = OrderedDict()
    for k, v in state_dict.items():
        new_key = k[7:] if k.startswith("module.") else k
        cleaned[new_key] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"  [warn] missing keys: {len(missing)}: {missing[:5]}")
    if unexpected:
        print(f"  [warn] unexpected keys: {len(unexpected)}: {unexpected[:5]}")

    model.to(device)
    model.eval()
    print(f"[Step2] MotionAGFormer-S loaded (n_frames={AGFORMER_N_FRAMES}, device={device})")

    return model


# ============================================================
# Sliding Window 추론
# ============================================================

def sliding_window_inference(model, keypoints_h36m_2d, device, use_flip=True,
                             batch_size=None):
    """
    MotionAGFormer-S 배치 추론 + FP16 AMP (v6 최적화).

    Args:
        model: MotionAGFormer-S 모델
        keypoints_h36m_2d: (T, 17, 3) - H36M format 2D keypoints
        device: torch device
        use_flip: flip augmentation
        batch_size: 배치 크기 (기본값: config.AGFORMER_BATCH_SIZE)
    Returns:
        keypoints_3d: (T, 17, 3) - 3D 좌표
    """
    n_frames = AGFORMER_N_FRAMES  # 81
    pad = (n_frames - 1) // 2     # 40
    video_length = keypoints_h36m_2d.shape[0]

    if batch_size is None:
        batch_size = AGFORMER_BATCH_SIZE

    print(f"[Step2] Batch inference: {video_length} frames, window={n_frames}, batch={batch_size}, TF32+FP16")

    # 모든 윈도우를 사전 구성
    padded = np.pad(keypoints_h36m_2d, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    all_windows = np.stack(
        [padded[i:i + n_frames] for i in range(video_length)]
    ).astype(np.float32)  # (T, 81, 17, 3)

    # 배치 추론
    output_3d_all = np.zeros((video_length, 17, 3), dtype=np.float32)
    num_batches = (video_length + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc="[Step2] 3D Lifting"):
        b_start = batch_idx * batch_size
        b_end = min(b_start + batch_size, video_length)

        input_tensor = torch.from_numpy(all_windows[b_start:b_end]).to(device)

        use_cuda_amp = str(device).startswith("cuda") and torch.cuda.is_available()
        amp_context = torch.cuda.amp.autocast(dtype=torch.float16) if use_cuda_amp else nullcontext()

        with torch.no_grad():
            with amp_context:
                output_3d = model(input_tensor)

                if use_flip:
                    input_flip = flip_data(input_tensor)
                    output_flip = model(input_flip)
                    output_flip = flip_data(output_flip)
                    output_3d = (output_3d + output_flip) / 2.0

        # 가운데 프레임 추출
        if output_3d.shape[1] == n_frames:
            preds = output_3d[:, pad].cpu().numpy()
        elif output_3d.shape[1] == 1:
            preds = output_3d[:, 0].cpu().numpy()
        else:
            mid = output_3d.shape[1] // 2
            preds = output_3d[:, mid].cpu().numpy()

        # Root-relative
        preds = preds - preds[:, 0:1, :]
        output_3d_all[b_start:b_end] = preds

    return output_3d_all


# ============================================================
# 메인: 2D -> 3D Lifting
# ============================================================

def lift_to_3d(keypoints_2d_path=None, output_path=None, video_path=None, device=None):
    """2D keypoint -> 3D lifting via MotionAGFormer-S."""
    keypoints_2d_path = keypoints_2d_path or KEYPOINTS_2D_PATH
    output_path = output_path or KEYPOINTS_3D_PATH
    video_path = video_path or INPUT_VIDEO
    device = device or DEVICE

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"[Step2] 2D keypoints: {keypoints_2d_path}")
    keypoints_2d = np.load(keypoints_2d_path)
    print(f"[Step2] shape: {keypoints_2d.shape}")

    import cv2
    cap = cv2.VideoCapture(video_path)
    res_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    res_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"[Step2] resolution: {res_w}x{res_h}")

    print("[Step2] COCO -> H36M mapping...")
    kp_xy = keypoints_2d[:, :, :2]
    kp_conf = keypoints_2d[:, :, 2]
    kp_h36m_xy = coco_to_h36m(np.concatenate([kp_xy, kp_conf[:, :, None]], axis=-1))
    kp_h36m_conf = kp_h36m_xy[:, :, 2]
    kp_h36m_xy = kp_h36m_xy[:, :, :2]

    print("[Step2] normalizing...")
    kp_h36m_norm = normalize_screen_coordinates(kp_h36m_xy, res_w, res_h)
    model_input = np.concatenate(
        [kp_h36m_norm, kp_h36m_conf[:, :, None]], axis=-1
    ).astype(np.float32)
    print(f"[Step2] input shape: {model_input.shape}")

    model = _load_motionagformer_model(device)
    keypoints_3d = sliding_window_inference(model, model_input, device, use_flip=True)

    print(f"[Step2] 3D shape: {keypoints_3d.shape}")
    print(f"[Step2] range: x=[{keypoints_3d[:,:,0].min():.3f}, {keypoints_3d[:,:,0].max():.3f}]"
          f" y=[{keypoints_3d[:,:,1].min():.3f}, {keypoints_3d[:,:,1].max():.3f}]"
          f" z=[{keypoints_3d[:,:,2].min():.3f}, {keypoints_3d[:,:,2].max():.3f}]")

    np.save(output_path, keypoints_3d)
    print(f"[Step2] saved: {output_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return keypoints_3d


if __name__ == "__main__":
    keypoints_3d = lift_to_3d()
    print(f"\nshape: {keypoints_3d.shape}")
    print(f"Root(pelvis): {keypoints_3d[0, 0, :]}")
