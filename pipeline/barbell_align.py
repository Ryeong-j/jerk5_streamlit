"""
pipeline/barbell_align.py — barbell 2D pixel → root-relative meters 변환.
                            + skeleton 17 + barbell 2 = 19 node merging.

Vendored from training repo's barbell_alignment.py (equivalent logic).

전제:
  - skeleton: (1, 3, T, 17, 1), root-relative meters, H3.6M 17-joint
  - 2D pose (step1 출력): (T, 17, 3) COCO 17, image pixel + conf
  - barbell df: pandas DataFrame with columns [frame_idx, side, x, y, visible]
                side ∈ {'L', 'R'} — **camera POV** (subject POV는 반대)

전략 (옵션 A):
  매 frame마다 shoulder distance를 scale anchor로 사용 (m/px).
    scale = ||sho_L_meter - sho_R_meter|| / ||sho_L_pixel - sho_R_pixel||
    barbell_meter_xy = wrist_meter + (barbell_pixel - wrist_pixel) * scale
    barbell_meter_z  = wrist_meter_z  (사용자 명시)
"""
import numpy as np


# ============================================================
# 인덱스 정의 (COCO 2D / H36M 3D / 19-node)
# ============================================================
COCO_L_SHOULDER = 5
COCO_R_SHOULDER = 6
COCO_L_WRIST = 9
COCO_R_WRIST = 10

H36M_L_SHOULDER = 11
H36M_R_SHOULDER = 14
H36M_L_WRIST = 13
H36M_R_WRIST = 16

BARBELL_L_NODE = 17   # subject POV left (= camera POV right after swap)
BARBELL_R_NODE = 18

Y_FLIP = True   # image y-down → skeleton y-up


# ============================================================
# Barbell DataFrame → (T, 2, 3) array
# ============================================================
def barbell_df_to_array(df, T_video):
    """
    df: pandas.DataFrame with columns [frame_idx, side, x, y, visible].
        side ∈ {'L', 'R'} — camera POV. SWAP to subject POV here.
        (carry-over from cotracker convention.)

    Returns:
        barbell: (T, 2, 3) float32
                 idx 0 = subject L (= csv 'R' = image right, larger x)
                 idx 1 = subject R (= csv 'L' = image left,  smaller x)
                 channel: (x_px, y_px, visible)
    """
    T = max(int(df["frame_idx"].max()) + 1, T_video) if len(df) > 0 else T_video
    out = np.zeros((T, 2, 3), dtype=np.float32)
    for _, row in df.iterrows():
        t = int(row["frame_idx"])
        if t < 0 or t >= T:
            continue
        # swap: csv 'L' (camera POV) → subject R (idx 1)
        side_idx = 1 if str(row["side"]).upper() == "L" else 0
        out[t, side_idx, 0] = float(row["x"])
        out[t, side_idx, 1] = float(row["y"])
        vis = float(row.get("visible", 1.0))
        out[t, side_idx, 2] = vis
    return out


# ============================================================
# Pixel → root-relative meters
# ============================================================
def compute_barbell_3d(skeleton_3d, pose_2d, barbell_xy):
    """
    Args:
        skeleton_3d: (3, T, 17, 1) — root-relative meters (H3.6M)
        pose_2d:     (T, 17, 3)    — COCO 17, image pixel + conf
        barbell_xy:  (T, 2, 2)     — barbell pixel (L, R)  ← already swapped to subject POV

    Returns:
        barbell_3d: (3, T, 2, 1) — root-relative meters
        scale:      (T,)         — meters per pixel (디버그용)
    """
    T = skeleton_3d.shape[1]

    wrist_L_m = skeleton_3d[:, :, H36M_L_WRIST, 0]
    wrist_R_m = skeleton_3d[:, :, H36M_R_WRIST, 0]
    sho_L_m = skeleton_3d[:, :, H36M_L_SHOULDER, 0]
    sho_R_m = skeleton_3d[:, :, H36M_R_SHOULDER, 0]
    shoulder_dist_m = np.linalg.norm(sho_L_m - sho_R_m, axis=0)

    wrist_L_px = pose_2d[:, COCO_L_WRIST, :2]
    wrist_R_px = pose_2d[:, COCO_R_WRIST, :2]
    sho_L_px = pose_2d[:, COCO_L_SHOULDER, :2]
    sho_R_px = pose_2d[:, COCO_R_SHOULDER, :2]
    shoulder_dist_px = np.linalg.norm(sho_L_px - sho_R_px, axis=1)

    eps = 1e-3
    scale = np.where(shoulder_dist_px > eps, shoulder_dist_m / shoulder_dist_px, 0.0)

    delta_L_px = barbell_xy[:, 0, :] - wrist_L_px
    delta_R_px = barbell_xy[:, 1, :] - wrist_R_px

    delta_L_m = delta_L_px * scale[:, None]
    delta_R_m = delta_R_px * scale[:, None]

    if Y_FLIP:
        delta_L_m[:, 1] *= -1
        delta_R_m[:, 1] *= -1

    barbell_L_3d = np.zeros((3, T), dtype=np.float32)
    barbell_R_3d = np.zeros((3, T), dtype=np.float32)
    barbell_L_3d[0] = wrist_L_m[0] + delta_L_m[:, 0]
    barbell_L_3d[1] = wrist_L_m[1] + delta_L_m[:, 1]
    barbell_L_3d[2] = wrist_L_m[2]
    barbell_R_3d[0] = wrist_R_m[0] + delta_R_m[:, 0]
    barbell_R_3d[1] = wrist_R_m[1] + delta_R_m[:, 1]
    barbell_R_3d[2] = wrist_R_m[2]

    return np.stack([barbell_L_3d, barbell_R_3d], axis=2)[:, :, :, None], scale


def merge_skeleton_barbell(skeleton_3d, barbell_3d):
    """skeleton (3,T,17,1) + barbell (3,T,2,1) → (3, T, 19, 1)."""
    assert skeleton_3d.shape[2] == 17 and skeleton_3d.shape[3] == 1
    assert barbell_3d.shape[2] == 2 and barbell_3d.shape[3] == 1
    return np.concatenate([skeleton_3d, barbell_3d], axis=2)


# ============================================================
# Length policy — clip 시간축을 target_T로 stretch (training과 동일)
# ============================================================
def apply_length_policy_stretch(arr, target_T):
    """
    arr: (3, T, V, 1) — same format as training data
    target_T: int

    T > target_T → 균등 인덱스 down-sample (training과 동일)
    T < target_T → 선형 보간 (stretch)
    T == target_T → no-op
    """
    assert arr.ndim == 4, f"expected (3, T, V, 1), got {arr.shape}"
    T = arr.shape[1]
    if T == target_T:
        return arr
    if T > target_T:
        idx = np.linspace(0, T - 1, target_T).round().astype(np.int64)
        return arr[:, idx, :, :]
    # T < target_T : linear interp
    idx_f = np.linspace(0, T - 1, target_T)
    i_floor = np.floor(idx_f).astype(np.int64)
    i_ceil = np.minimum(i_floor + 1, T - 1)
    alpha = (idx_f - i_floor).astype(arr.dtype)[None, :, None, None]   # (1, T', 1, 1)
    out = (1.0 - alpha) * arr[:, i_floor, :, :] + alpha * arr[:, i_ceil, :, :]
    return out.astype(arr.dtype, copy=False)
