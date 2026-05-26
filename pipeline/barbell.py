"""
pipeline/barbell.py — subprocess wrapper for the team's barbell tracking pipeline.

Replaces the simple YOLO-only adapter with the full 4-stage chain:
  1. inference_motion_v2.py     YOLO + motion-darkening per-frame L/R plate detection
  2. post_process_seg_v1.py     Anchor-graded fill + plate-size/bar-length priors
  3. select_seeds.py            Auto-pick cotracker seeds
  4. cotracker_seed_track.py    CoTracker3 offline seed-driven trajectories

Output: cotracker_<clip>.csv  with columns (frame_idx, side, x, y, visible)
        where side ∈ {'L','R'} = **camera POV** (subject POV swap happens later
        in barbell_align.barbell_df_to_array).
"""
import os
import re
import sys
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional, Callable

import pandas as pd

from .config import BARBELL_PIPELINE_DIR, YOLO_MODEL_FILE


# ============================================================
# Helpers
# ============================================================
def _derive_clip_name(video_path: Path) -> str:
    """KNSF_dayN_NNN 패턴이 있으면 추출, 없으면 stem."""
    m = re.search(r"(KNSF_day\d+_\d+)", video_path.stem)
    return m.group(1) if m else video_path.stem


def _check_pipeline_setup():
    """barbell_pipeline 폴더 + 5data_best.pt 존재 확인."""
    if not os.path.isdir(BARBELL_PIPELINE_DIR):
        raise FileNotFoundError(
            f"barbell_pipeline dir not found: {BARBELL_PIPELINE_DIR}\n"
            "Place the team's barbell tracking repo here."
        )
    runner = os.path.join(BARBELL_PIPELINE_DIR, "run_pipeline.py")
    if not os.path.exists(runner):
        raise FileNotFoundError(f"run_pipeline.py missing in {BARBELL_PIPELINE_DIR}")

    model_path = os.path.join(BARBELL_PIPELINE_DIR, YOLO_MODEL_FILE)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"YOLO model {YOLO_MODEL_FILE} not found in {BARBELL_PIPELINE_DIR}\n"
            "Download from the team's Google Drive (see barbell_pipeline/README.md)."
        )


# ============================================================
# Main entry
# ============================================================
def detect_barbell(video_path: str,
                   work_dir: str,
                   clip_name: Optional[str] = None,
                   progress_cb: Optional[Callable[[str], None]] = None,
                   capture_log: bool = True) -> tuple[pd.DataFrame, dict]:
    """
    Run the team's 4-stage barbell pipeline on a video, return tracking CSV as DataFrame.

    Args:
        video_path: path to input mp4
        work_dir: output root (each clip gets its own subdir here)
        clip_name: optional override (default: KNSF_dayN_NNN regex or stem)
        progress_cb: optional callback(stage_name_str) for UI updates
        capture_log: if True, captures stdout/stderr; if False, streams to terminal

    Returns:
        df: DataFrame with columns [frame_idx, side, x, y, visible]
            side ∈ {'L','R'} = camera POV
        info: dict {clip_name, n_rows, l_visible, r_visible, run_log_path}
    """
    _check_pipeline_setup()
    video_path = os.path.abspath(video_path)
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"input video not found: {video_path}")

    work_dir = os.path.abspath(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    clip = clip_name or _derive_clip_name(Path(video_path))

    # ---- Run subprocess: barbell_pipeline/run_pipeline.py <video> --out <work_dir> --clip <clip>
    if progress_cb is not None:
        progress_cb(f"4-stage barbell pipeline 실행 중 (clip={clip})... 2~6분 소요")

    runner = os.path.join(BARBELL_PIPELINE_DIR, "run_pipeline.py")
    cmd = [sys.executable, "-u", runner, video_path, "--out", work_dir, "--clip", clip]

    t0 = time.time()
    log_path = os.path.join(work_dir, clip, "barbell_pipeline_stdout.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    env = os.environ.copy()
    # Forward MPS fallback for Apple Silicon if not already set
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if capture_log:
        with open(log_path, "w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                   env=env, check=False)
    else:
        proc = subprocess.run(cmd, env=env, check=False)

    elapsed = time.time() - t0

    if proc.returncode != 0:
        tail = ""
        if capture_log and os.path.exists(log_path):
            with open(log_path, encoding="utf-8") as f:
                tail = "\n".join(f.readlines()[-40:])
        raise RuntimeError(
            f"barbell_pipeline failed (exit {proc.returncode}, {elapsed:.1f}s).\n"
            f"Log: {log_path}\n\n--- last 40 lines ---\n{tail}"
        )

    # ---- Read the resulting CSV ----
    csv_path = os.path.join(work_dir, clip, f"cotracker_{clip}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"barbell_pipeline completed (exit 0) but no cotracker CSV at:\n  {csv_path}\n"
            f"Log: {log_path}"
        )

    df = pd.read_csv(csv_path)
    expected_cols = {"frame_idx", "side", "x", "y", "visible"}
    if not expected_cols.issubset(df.columns):
        raise RuntimeError(
            f"cotracker CSV missing expected columns. Have: {list(df.columns)}, "
            f"need: {sorted(expected_cols)}"
        )

    df["frame_idx"] = df["frame_idx"].astype(int)
    df["side"] = df["side"].astype(str).str.upper()
    df["visible"] = df["visible"].astype(int)

    info = {
        "clip_name": clip,
        "n_rows": len(df),
        "L_visible_frames": int(((df["side"] == "L") & (df["visible"] > 0)).sum()),
        "R_visible_frames": int(((df["side"] == "R") & (df["visible"] > 0)).sum()),
        "elapsed_seconds": elapsed,
        "csv_path": csv_path,
        "log_path": log_path if capture_log else None,
    }
    return df, info
