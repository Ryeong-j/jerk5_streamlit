"""
pipeline/overlay.py — draw 2D pose + barbell detections on original video.
"""
import os
import cv2
import numpy as np

# COCO 17 skeleton edges for visualization
COCO_EDGES = [
    (5, 6),                          # shoulders
    (5, 7), (7, 9),                  # left arm
    (6, 8), (8, 10),                 # right arm
    (5, 11), (6, 12), (11, 12),      # torso
    (11, 13), (13, 15),              # left leg
    (12, 14), (14, 16),              # right leg
    (0, 1), (0, 2), (1, 3), (2, 4),  # head
]
COCO_L_WRIST = 9
COCO_R_WRIST = 10

JOINT_COLOR = (0, 255, 0)            # green
BONE_COLOR = (0, 255, 255)           # yellow
WRIST_HIGHLIGHT_L = (255, 0, 255)    # magenta
WRIST_HIGHLIGHT_R = (0, 255, 255)    # cyan
BARBELL_COLOR_L = (255, 100, 100)    # light red
BARBELL_COLOR_R = (100, 100, 255)    # light blue
LINK_COLOR_L = (255, 0, 0)           # red
LINK_COLOR_R = (0, 0, 255)           # blue


def draw_frame(frame, kp_coco, barbell_xy_t, frame_idx=0, total_frames=0,
               verdict_text=None, conf_threshold=0.3):
    """
    Args:
        frame: BGR (H, W, 3)
        kp_coco: (17, 3) — COCO format (x, y, conf)
        barbell_xy_t: (2, 3) — (subject L, subject R), columns (x, y, visible)
                      already swapped to subject POV
                      ⚠️ but we want camera POV for visualization! reverse here.
                      caller should pass camera POV (L = image L, R = image R)
        frame_idx, total_frames: for caption
        verdict_text: optional final verdict to draw

    Returns:
        annotated BGR frame
    """
    img = frame.copy()
    h, w = img.shape[:2]

    # bones
    for a, b in COCO_EDGES:
        if kp_coco[a, 2] > conf_threshold and kp_coco[b, 2] > conf_threshold:
            pt_a = (int(kp_coco[a, 0]), int(kp_coco[a, 1]))
            pt_b = (int(kp_coco[b, 0]), int(kp_coco[b, 1]))
            cv2.line(img, pt_a, pt_b, BONE_COLOR, 2)

    # joints
    for j in range(17):
        if kp_coco[j, 2] > conf_threshold:
            pt = (int(kp_coco[j, 0]), int(kp_coco[j, 1]))
            color = JOINT_COLOR
            if j == COCO_L_WRIST:
                color = WRIST_HIGHLIGHT_L
            elif j == COCO_R_WRIST:
                color = WRIST_HIGHLIGHT_R
            cv2.circle(img, pt, 4, color, -1)

    # barbell — caller passes (image_L, image_R) ordering
    # barbell_xy_t shape: (2, 3) where (x, y, visible)
    if barbell_xy_t is not None:
        for side_idx, (color, link_color, wrist_idx) in enumerate([
            (BARBELL_COLOR_L, LINK_COLOR_L, COCO_L_WRIST),   # image L
            (BARBELL_COLOR_R, LINK_COLOR_R, COCO_R_WRIST),   # image R
        ]):
            vis = barbell_xy_t[side_idx, 2]
            if vis < 0.5:
                continue
            bx = int(barbell_xy_t[side_idx, 0])
            by = int(barbell_xy_t[side_idx, 1])
            cv2.circle(img, (bx, by), 8, color, -1)
            cv2.circle(img, (bx, by), 10, (255, 255, 255), 1)
            # connecting line to wrist
            if kp_coco[wrist_idx, 2] > conf_threshold:
                wx, wy = int(kp_coco[wrist_idx, 0]), int(kp_coco[wrist_idx, 1])
                cv2.line(img, (wx, wy), (bx, by), link_color, 1)

    # frame counter
    info = f"frame {frame_idx + 1}/{total_frames}"
    cv2.putText(img, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 3)
    cv2.putText(img, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 1)

    # verdict overlay (top-right corner)
    if verdict_text:
        text_size = cv2.getTextSize(verdict_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        tx = w - text_size[0] - 20
        ty = 40
        cv2.rectangle(img, (tx - 8, ty - text_size[1] - 8),
                      (tx + text_size[0] + 8, ty + 8), (0, 0, 0), -1)
        cv2.putText(img, verdict_text, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return img


def build_overlay_video(input_video_path, output_video_path,
                         kp_coco_per_frame, barbell_xy_camera_pov,
                         verdict_text=None):
    """
    Build overlay mp4.

    Args:
        input_video_path: original mp4
        output_video_path: target .mp4
        kp_coco_per_frame: (T, 17, 3) COCO 2D
        barbell_xy_camera_pov: (T, 2, 3) — (image L, image R), (x, y, visible)
                                ← NOT subject POV; we want viz to match image
        verdict_text: e.g. "SUCCESS 92%"

    Returns:
        output_video_path
    """
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open: {input_video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(output_video_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    T = min(kp_coco_per_frame.shape[0], barbell_xy_camera_pov.shape[0])
    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or f_idx >= T:
            break
        annotated = draw_frame(
            frame,
            kp_coco_per_frame[f_idx],
            barbell_xy_camera_pov[f_idx],
            frame_idx=f_idx, total_frames=T,
            verdict_text=verdict_text,
        )
        out.write(annotated)
        f_idx += 1
    cap.release()
    out.release()
    return output_video_path


def barbell_df_to_camera_pov_array(df, T_video):
    """
    Convert barbell DataFrame (with csv 'L'/'R' = camera POV) to (T, 2, 3) array
    in **camera POV ordering**: idx 0 = image L (small x), idx 1 = image R (large x).

    Used by overlay viz only (NOT for STGCN input — that needs subject POV swap).
    """
    T = max(int(df["frame_idx"].max()) + 1, T_video) if len(df) > 0 else T_video
    out = np.zeros((T, 2, 3), dtype=np.float32)
    for _, row in df.iterrows():
        t = int(row["frame_idx"])
        if t < 0 or t >= T:
            continue
        # csv 'L' = camera POV left = idx 0 ; 'R' = idx 1
        side_idx = 0 if str(row["side"]).upper() == "L" else 1
        out[t, side_idx, 0] = float(row["x"])
        out[t, side_idx, 1] = float(row["y"])
        out[t, side_idx, 2] = float(row.get("visible", 1.0))
    return out
