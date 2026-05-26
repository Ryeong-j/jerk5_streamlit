"""
step2_5_refine_3d.py - SynSP (CVPR 2024)로 3D keypoints temporal refinement

Step2(MotionAGFormer) 출력에 SynSP를 적용하여 3D 시계열 안정성 개선.
"""
import os
import sys
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SYNSP_REPO_CANDIDATES, SYNSP_CHECKPOINT, SYNSP_CHECKPOINT_FILE_ID,
    SYNSP_CHECKPOINT_FOLDER_URL, DEVICE,
    SYNSP_WINDOW_SIZE, SYNSP_D_MODEL, SYNSP_N_LAYERS,
    SYNSP_N_HEAD, SYNSP_D_K, SYNSP_D_V,
    KEYPOINTS_3D_PATH, KEYPOINTS_3D_REFINED_PATH, OUTPUT_DIR,
)


def _existing_first(paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None


def _resolve_synsp_repo() -> str:
    repo_path = _existing_first(SYNSP_REPO_CANDIDATES)
    if repo_path is None:
        candidates = "\n  - ".join(SYNSP_REPO_CANDIDATES)
        raise FileNotFoundError(f"SynSP repo not found. Checked:\n  - {candidates}")
    return repo_path


def _download_synsp_checkpoint() -> str:
    try:
        import gdown
    except ImportError as e:
        raise ImportError(
            "SynSP checkpoint download requires gdown. "
            "Install it in the active venv: pip install gdown"
        ) from e

    os.makedirs(os.path.dirname(SYNSP_CHECKPOINT), exist_ok=True)
    print("[Step2.5] downloading SynSP H36M FCN checkpoint...")
    gdown.download(
        id=SYNSP_CHECKPOINT_FILE_ID,
        output=SYNSP_CHECKPOINT,
        quiet=False,
        fuzzy=True,
    )

    if not os.path.exists(SYNSP_CHECKPOINT):
        raise FileNotFoundError(
            "SynSP checkpoint download failed.\n"
            f"Expected: {SYNSP_CHECKPOINT}\n"
            f"Folder fallback: {SYNSP_CHECKPOINT_FOLDER_URL}"
        )

    return SYNSP_CHECKPOINT


def _resolve_synsp_checkpoint() -> str:
    if os.path.exists(SYNSP_CHECKPOINT):
        return SYNSP_CHECKPOINT
    return _download_synsp_checkpoint()


def _load_synsp_model(device, coord=51):
    """SynSP Transformer 모델 로드."""
    synsp_repo = _resolve_synsp_repo()
    checkpoint_path = _resolve_synsp_checkpoint()

    if synsp_repo not in sys.path:
        sys.path.insert(0, synsp_repo)

    from lib.models.Models_inf import Transformer

    print("[Step2.5] SynSP model loading...")
    model = Transformer(
        d_word_vec=SYNSP_D_MODEL, d_model=SYNSP_D_MODEL, d_inner=SYNSP_D_MODEL,
        n_layers=SYNSP_N_LAYERS, n_head=SYNSP_N_HEAD,
        d_k=SYNSP_D_K, d_v=SYNSP_D_V,
        coord=coord, device=device,
    )

    print(f"[Step2.5] checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    print(f"[Step2.5] SynSP loaded (window={SYNSP_WINDOW_SIZE}, device={device})")
    return model


def refine_3d_keypoints(model, keypoints_3d, device, batch_size=256):
    """SynSP sliding window refinement."""
    T, num_joints, dim = keypoints_3d.shape
    coord = num_joints * dim  # 51
    ws = SYNSP_WINDOW_SIZE    # 8
    pad_left = (ws - 1) // 2
    pad_right = ws - 1 - pad_left

    flat = keypoints_3d.reshape(T, coord).astype(np.float32)
    padded = np.pad(flat, ((pad_left, pad_right), (0, 0)), mode="edge")
    all_windows = np.stack([padded[i:i + ws] for i in range(T)]).astype(np.float32)

    refined_flat = np.zeros((T, coord), dtype=np.float32)
    num_batches = (T + batch_size - 1) // batch_size

    print(f"[Step2.5] Refinement: {T} frames, window={ws}, batch={batch_size}")

    for batch_idx in tqdm(range(num_batches), desc="[Step2.5] 3D Refinement"):
        b_start = batch_idx * batch_size
        b_end = min(b_start + batch_size, T)
        input_tensor = torch.from_numpy(all_windows[b_start:b_end]).to(device)

        with torch.no_grad():
            out_p, out_a, out = model(input_tensor)

        refined_flat[b_start:b_end] = out[:, pad_left].cpu().numpy()

    return refined_flat.reshape(T, num_joints, dim)


def refine_3d(keypoints_3d_path=None, output_path=None, device=None):
    """3D keypoints SynSP temporal refinement."""
    keypoints_3d_path = keypoints_3d_path or KEYPOINTS_3D_PATH
    output_path = output_path or KEYPOINTS_3D_REFINED_PATH
    device = device or DEVICE

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"[Step2.5] loading: {keypoints_3d_path}")
    keypoints_3d = np.load(keypoints_3d_path)
    print(f"[Step2.5] shape: {keypoints_3d.shape}")

    # before stats
    diff_b = np.diff(keypoints_3d, axis=0)
    accel_b = np.diff(diff_b, axis=0)
    jitter_b = np.sqrt((diff_b ** 2).sum(axis=-1)).mean()
    accel_b_val = np.sqrt((accel_b ** 2).sum(axis=-1)).mean()
    print(f"[Step2.5] before: jitter={jitter_b:.4f}, accel={accel_b_val:.4f}")

    coord = keypoints_3d.shape[1] * keypoints_3d.shape[2]
    model = _load_synsp_model(device, coord=coord)
    refined_3d = refine_3d_keypoints(model, keypoints_3d, device)

    # after stats
    diff_a = np.diff(refined_3d, axis=0)
    accel_a = np.diff(diff_a, axis=0)
    jitter_a = np.sqrt((diff_a ** 2).sum(axis=-1)).mean()
    accel_a_val = np.sqrt((accel_a ** 2).sum(axis=-1)).mean()
    reduction = (1 - accel_a_val / accel_b_val) * 100 if accel_b_val > 0 else 0
    print(f"[Step2.5] after:  jitter={jitter_a:.4f}, accel={accel_a_val:.4f}")
    print(f"[Step2.5] accel error reduction: {reduction:.1f}%")

    np.save(output_path, refined_3d)
    print(f"[Step2.5] saved: {output_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return refined_3d


if __name__ == "__main__":
    refine_3d()
