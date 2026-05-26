"""
pipeline/pipeline.py — full pipeline orchestration.

Flow:
  1. Decode frames (cv2 → PyAV fallback for AV1)
  2. Step 1 — ViTPose-B 2D pose  (call user's step1_extract_2d.extract_2d_keypoints)
  3. Step 2 — MotionAGFormer-S 3D lifting
  4. Step 2.5 — SynSP refinement
  5. Step 4 — YOLO26 barbell detection (every frame)
  6. Step 5 — barbell alignment + 17+2=19 node merge
  7. Step 6 — STGCN++ 5-fold ensemble → verdict
  8. Overlay video build

Each stage emits an artifact dict; the orchestrator carries them through.
"""
import os
import sys
import time
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable, Dict, Any

import cv2
import numpy as np
import pandas as pd

from .config import (
    JERK5_SKELETON_ROOT, CHECKPOINTS_DIR, STORAGE_DIR, DEVICE,
    LIFT_CONFIG,
)
from .barbell_align import (
    barbell_df_to_array, compute_barbell_3d, merge_skeleton_barbell,
)
from .classifier import classify
from .barbell import detect_barbell
from .overlay import build_overlay_video, barbell_df_to_camera_pov_array


# ============================================================
# Stage hooks for progress UI
# ============================================================
@dataclass
class StageEvent:
    stage: str
    status: str   # 'start' | 'progress' | 'done' | 'error'
    message: str = ""
    progress: float = 0.0   # 0..1
    elapsed: float = 0.0


ProgressCallback = Optional[Callable[[StageEvent], None]]


def _emit(cb: ProgressCallback, ev: StageEvent):
    if cb is not None:
        cb(ev)


# ============================================================
# Skeleton extraction code injection
# ============================================================
def _ensure_skeleton_code_on_path():
    """Add user's skeleton_extraction folder to sys.path so step1/2/2.5 are importable."""
    if not os.path.isdir(JERK5_SKELETON_ROOT):
        raise FileNotFoundError(
            f"JERK5_SKELETON_ROOT not found: {JERK5_SKELETON_ROOT}\n"
            "Set env var JERK5_SKELETON_ROOT to your skeleton_extraction folder."
        )
    if JERK5_SKELETON_ROOT not in sys.path:
        sys.path.insert(0, JERK5_SKELETON_ROOT)


# ============================================================
# Frame decoder (OpenCV → PyAV fallback)
# ============================================================
def _decode_frames(video_path):
    """Returns (fps, w, h, list_of_BGR_frames)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        frames.append(frm)
    cap.release()
    if frames:
        return fps, w, h, frames

    # OpenCV failed (often for AV1) — try PyAV
    try:
        import av
    except ImportError:
        raise RuntimeError(
            f"OpenCV decoded 0 frames and PyAV not installed. pip install av"
        )
    container = av.open(video_path)
    try:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise RuntimeError(f"no video stream in {video_path}")
        fps = float(stream.average_rate or 30.0)
        w = int(stream.width or 0)
        h = int(stream.height or 0)
        frames = []
        for frame in container.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            frames.append(rgb[:, :, ::-1].copy())   # RGB → BGR
    finally:
        container.close()
    return fps, w, h, frames


# ============================================================
# Main entry
# ============================================================
def run_pipeline(video_path: str,
                 lift_type: str,
                 metadata: Optional[Dict[str, Any]] = None,
                 job_id: Optional[str] = None,
                 progress_cb: ProgressCallback = None,
                 device: Optional[str] = None) -> Dict[str, Any]:
    """
    Run full inference pipeline on uploaded video.

    Args:
        video_path: path to user-uploaded mp4
        lift_type: 'snatch' | 'clean_jerk'
        metadata: user-input metadata dict (gender, weight_class, age_group, ...)
        job_id: unique id for this analysis (used for storage paths)
        progress_cb: callback receives StageEvent per stage
        device: 'cuda' | 'cpu' (default: auto)

    Returns:
        result dict with verdict, paths, metadata, timing.
    """
    device = device or DEVICE
    metadata = metadata or {}
    if job_id is None:
        job_id = f"job_{int(time.time())}"
    if lift_type not in LIFT_CONFIG:
        raise ValueError(f"unknown lift {lift_type!r}; valid: {list(LIFT_CONFIG)}")

    # Output paths
    work_dir = os.path.join(STORAGE_DIR, job_id)
    os.makedirs(work_dir, exist_ok=True)
    kp2d_path = os.path.join(work_dir, "keypoints_2d.npy")
    kp2d_csv = os.path.join(work_dir, "keypoints_2d.csv")
    kp3d_path = os.path.join(work_dir, "keypoints_3d.npy")
    kp3d_refined_path = os.path.join(work_dir, "keypoints_3d_refined.npy")
    barbell_csv_path = os.path.join(work_dir, "barbell.csv")
    sk19_path = os.path.join(work_dir, "skeleton_with_barbell.npy")
    overlay_path = os.path.join(work_dir, "overlay.mp4")
    result_json_path = os.path.join(work_dir, "result.json")

    pipeline_start = time.time()
    stage_timings = {}

    def _stage_done(name, t0):
        elapsed = time.time() - t0
        stage_timings[name] = elapsed
        _emit(progress_cb, StageEvent(stage=name, status="done",
                                       elapsed=elapsed, progress=1.0))

    _ensure_skeleton_code_on_path()

    # ------------------------------------------------------------
    # Pre-decode frames (for YOLO26 + overlay; step1 will decode again internally)
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="decode", status="start",
                                   message="비디오 디코딩 중..."))
    fps, vw, vh, frames = _decode_frames(video_path)
    if len(frames) == 0:
        raise RuntimeError(f"failed to decode video: {video_path}")
    _stage_done("decode", t0)
    _emit(progress_cb, StageEvent(stage="decode", status="done",
                                   message=f"{len(frames)} frames @ {vw}×{vh}, {fps:.1f}fps"))

    # ------------------------------------------------------------
    # Stage 1 — 2D pose (RTMDet-nano + ViTPose-B)
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="step1", status="start",
                                   message="2D 포즈 추출 (ViTPose-B)..."))
    from step1_extract_2d import extract_2d_keypoints
    extract_2d_keypoints(video_path=video_path,
                         output_path=kp2d_path,
                         csv_output_path=kp2d_csv,
                         device=device)
    keypoints_2d = np.load(kp2d_path)                              # (T, 17, 3)
    _stage_done("step1", t0)

    # ------------------------------------------------------------
    # Stage 2 — 3D lifting (MotionAGFormer-S AP3D)
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="step2", status="start",
                                   message="3D 리프팅 (MotionAGFormer-S)..."))
    from step2_lift_to_3d import lift_to_3d
    lift_to_3d(keypoints_2d_path=kp2d_path,
               output_path=kp3d_path,
               video_path=video_path,
               device=device)
    _stage_done("step2", t0)

    # ------------------------------------------------------------
    # Stage 2.5 — SynSP refinement
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="step25", status="start",
                                   message="3D 시계열 안정화 (SynSP)..."))
    from step2_5_refine_3d import refine_3d
    refine_3d(keypoints_3d_path=kp3d_path,
              output_path=kp3d_refined_path,
              device=device)
    keypoints_3d_refined = np.load(kp3d_refined_path)              # (T, 17, 3)
    _stage_done("step25", t0)

    # ------------------------------------------------------------
    # Stage 4 — Barbell detection (4-stage: YOLO + cotracker)
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="barbell", status="start",
                                   message="바벨 위치 추출 (YOLO + CoTracker3, 2~6분)..."))
    barbell_df, barbell_info = detect_barbell(
        video_path=video_path,
        work_dir=work_dir,
        clip_name=job_id,
        progress_cb=lambda msg: _emit(
            progress_cb, StageEvent(stage="barbell", status="progress",
                                     message=msg)),
    )
    barbell_df.to_csv(barbell_csv_path, index=False, encoding="utf-8")
    _stage_done("barbell", t0)

    # ------------------------------------------------------------
    # Stage 5 — Alignment (pixel → meters, merge 17+2 = 19)
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="align", status="start",
                                   message="좌표 정합 (Procrustes-free, shoulder-anchor)..."))

    # convert 3D refined (T, 17, 3) to (3, T, 17, 1) for barbell_align
    T_skel = keypoints_3d_refined.shape[0]
    T_video = len(frames)
    T = min(T_skel, T_video)
    skel_3d_arr = np.transpose(keypoints_3d_refined[:T], (2, 0, 1))[:, :, :, None]  # (3, T, 17, 1)
    pose_2d = keypoints_2d[:T]
    # barbell_df → subject POV array (idx 0=subject L, idx 1=subject R)
    barbell_subject_pov = barbell_df_to_array(barbell_df, T)[:T]                    # (T, 2, 3)
    barbell_xy = barbell_subject_pov[:, :, :2].copy()                                # (T, 2, 2)
    barbell_3d, scale = compute_barbell_3d(skel_3d_arr, pose_2d, barbell_xy)         # (3, T, 2, 1)
    merged = merge_skeleton_barbell(skel_3d_arr, barbell_3d)                         # (3, T, 19, 1)
    sk19 = merged[None].astype(np.float32)                                           # (1, 3, T, 19, 1)
    np.save(sk19_path, sk19)
    _stage_done("align", t0)

    # ------------------------------------------------------------
    # Stage 6 — Classify (5-fold STGCN++ ensemble)
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="classify", status="start",
                                   message="판정 (STGCN++ 5-fold ensemble)..."))
    verdict = classify(
        sk19, lift_type=lift_type, device=device,
        checkpoints_dir=CHECKPOINTS_DIR,
        progress_cb=lambda c, t: _emit(
            progress_cb, StageEvent(stage="classify", status="progress",
                                     progress=c / max(t, 1))),
    )
    _stage_done("classify", t0)

    # ------------------------------------------------------------
    # Overlay video
    # ------------------------------------------------------------
    t0 = time.time()
    _emit(progress_cb, StageEvent(stage="overlay", status="start",
                                   message="오버레이 영상 생성..."))
    verdict_text = ("SUCCESS" if verdict["verdict_idx"] == 1 else "FAIL"
                    ) + f" {max(verdict['prob_fail'], verdict['prob_success']) * 100:.0f}%"
    # Overlay needs camera-POV barbell (image L=idx0, image R=idx1)
    barbell_camera_pov = barbell_df_to_camera_pov_array(barbell_df, T)[:T]
    build_overlay_video(video_path, overlay_path, pose_2d, barbell_camera_pov,
                         verdict_text=verdict_text)
    _stage_done("overlay", t0)

    # ------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------
    total_elapsed = time.time() - pipeline_start
    result = {
        "job_id": job_id,
        "video_path": video_path,
        "lift_type": lift_type,
        "lift_label": LIFT_CONFIG[lift_type]["label"],
        "metadata": metadata,
        "verdict": verdict,
        "n_frames": T,
        "video_fps": fps,
        "video_resolution": [vw, vh],
        "barbell_info": barbell_info,
        "timings": stage_timings,
        "total_elapsed": total_elapsed,
        "paths": {
            "keypoints_2d": kp2d_path,
            "keypoints_2d_csv": kp2d_csv,
            "keypoints_3d": kp3d_path,
            "keypoints_3d_refined": kp3d_refined_path,
            "barbell_csv": barbell_csv_path,
            "skeleton_with_barbell": sk19_path,
            "overlay_video": overlay_path,
            "result_json": result_json_path,
        },
    }

    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    _emit(progress_cb, StageEvent(stage="pipeline", status="done",
                                   elapsed=total_elapsed,
                                   message=f"분석 완료 — 총 {total_elapsed:.1f}초"))
    return result
