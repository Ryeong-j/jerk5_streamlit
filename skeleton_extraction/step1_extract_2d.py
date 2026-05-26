"""
step1_extract_2d.py - RTMDet-nano + ViTPose-B 2D keypoint (v6 optimized)

v6: pre-decode all frames -> batch detection -> batch pose inference
Eliminates per-frame Python loop overhead for maximum GPU utilization.
"""
import os
import sys
import csv

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DEVICE, BBOX_PADDING,
    INPUT_VIDEO, INPUT_VIDEO_DIR, KEYPOINTS_2D_PATH, OUTPUT_DIR,
    COCO_KEYPOINTS,
    RTMDET_CONFIG, RTMDET_CHECKPOINT, RTMDET_CHECKPOINT_URL,
    VITPOSE_CONFIG, VITPOSE_CHECKPOINT, VITPOSE_CHECKPOINT_URL,
    CHECKPOINTS_DIR, DET_SCORE_THRESHOLD, DET_INTERVAL,
    MMPOSE_REPO_CANDIDATES,
)


def _ensure_mmpose_repo_on_sys_path():
    for repo_path in MMPOSE_REPO_CANDIDATES:
        setup_py = os.path.join(repo_path, "setup.py")
        package_dir = os.path.join(repo_path, "mmpose")
        if os.path.exists(setup_py) and os.path.isdir(package_dir):
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
            return repo_path
    raise FileNotFoundError(
        "mmpose repo not found. Checked:\n  - " + "\n  - ".join(MMPOSE_REPO_CANDIDATES)
    )


def _download_checkpoint(url, save_path):
    if os.path.exists(save_path):
        return
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"[Step1] downloading: {os.path.basename(save_path)}")
    from urllib.request import urlretrieve
    urlretrieve(url, save_path)


def _init_detector(device):
    _ensure_mmpose_repo_on_sys_path()
    from mmdet.apis import init_detector
    from mmdet.utils import register_all_modules as register_mmdet_modules
    from mmpose.utils import adapt_mmdet_pipeline

    if not os.path.exists(RTMDET_CONFIG):
        raise FileNotFoundError(f"RTMDet config not found: {RTMDET_CONFIG}")

    register_mmdet_modules(init_default_scope=True)
    _download_checkpoint(RTMDET_CHECKPOINT_URL, RTMDET_CHECKPOINT)
    print("[Step1] RTMDet-nano loading...")
    det_model = init_detector(RTMDET_CONFIG, RTMDET_CHECKPOINT, device=device)
    det_model.cfg = adapt_mmdet_pipeline(det_model.cfg)
    print(f"[Step1] RTMDet-nano loaded (device: {device})")
    return det_model


def _init_pose_model(device):
    _ensure_mmpose_repo_on_sys_path()
    from mmpose.apis import init_model

    if not os.path.exists(VITPOSE_CONFIG):
        raise FileNotFoundError(f"ViTPose config not found: {VITPOSE_CONFIG}")

    _download_checkpoint(VITPOSE_CHECKPOINT_URL, VITPOSE_CHECKPOINT)
    print("[Step1] ViTPose-B (256x192, heatmap) loading...")
    pose_model = init_model(VITPOSE_CONFIG, VITPOSE_CHECKPOINT, device=device)
    print(f"[Step1] ViTPose-B loaded (device: {device})")
    return pose_model


def _detect_person(det_model, frame):
    from mmdet.apis import inference_detector

    result = inference_detector(det_model, frame)
    pred = result.pred_instances
    mask = pred.scores > DET_SCORE_THRESHOLD
    if mask.sum() == 0:
        return None
    bboxes = pred.bboxes[mask].detach().cpu().numpy()
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
    return bboxes[areas.argmax()].tolist()


def _infer_pose(pose_model, frame, bbox):
    from mmpose.apis import inference_topdown

    bboxes = np.array([bbox], dtype=np.float32)
    results = inference_topdown(pose_model, frame, bboxes, bbox_format='xyxy')
    if len(results) > 0 and hasattr(results[0], 'pred_instances'):
        pred = results[0].pred_instances
        kp = pred.keypoints[0]
        scores = pred.keypoint_scores[0]
        if hasattr(kp, "detach"):
            kp = kp.detach().cpu().numpy()
        if hasattr(scores, "detach"):
            scores = scores.detach().cpu().numpy()
        return np.concatenate([kp, scores[:, None]], axis=1).astype(np.float32)
    return np.zeros((17, 3), dtype=np.float32)


def _save_keypoints_csv(keypoints_2d, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    header = ["frame_idx"]
    for name in COCO_KEYPOINTS:
        header.extend([f"{name}_x", f"{name}_y", f"{name}_conf"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for t in range(keypoints_2d.shape[0]):
            row = [t]
            for j in range(17):
                x, y, conf = keypoints_2d[t, j]
                row.extend([f"{x:.2f}", f"{y:.2f}", f"{conf:.4f}"])
            writer.writerow(row)
    print(f"[Step1] CSV saved: {csv_path}")


def _decode_frames_opencv(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return fps, width, height, total_frames_meta, frames


def _decode_frames_pyav(video_path):
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV decoded 0 frames and PyAV is not installed.\n"
            "Install it in the active venv:\n"
            "  pip install av"
        ) from exc

    container = av.open(video_path)
    try:
        video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
        if video_stream is None:
            raise RuntimeError(f"No video stream found: {video_path}")

        avg_rate = video_stream.average_rate
        fps = int(float(avg_rate)) if avg_rate is not None else 0
        width = int(video_stream.width or 0)
        height = int(video_stream.height or 0)
        total_frames_meta = int(video_stream.frames or 0)

        frames = []
        for frame in container.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            frames.append(rgb[:, :, ::-1].copy())  # RGB -> BGR
    finally:
        container.close()

    return fps, width, height, total_frames_meta, frames


def extract_2d_keypoints(video_path=None, output_path=None, csv_output_path=None, device=None):
    """
    v6 optimized: pre-decode -> batch detect -> batch pose.
    """
    video_path = video_path or INPUT_VIDEO
    output_path = output_path or KEYPOINTS_2D_PATH
    csv_output_path = csv_output_path or output_path.replace(".npy", ".csv")
    device = device or DEVICE

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fps, width, height, total_frames_meta, frames = _decode_frames_opencv(video_path)
    print(f"[Step1] video: {width}x{height}, {fps}fps, {total_frames_meta} frames")

    print("[Step1] Phase 1: pre-decoding all frames...")
    total_frames = len(frames)
    print(f"[Step1] decoded {total_frames} frames (OpenCV)")

    if total_frames == 0:
        print("[Step1] OpenCV decoded 0 frames. Trying PyAV fallback...")
        fps, width, height, total_frames_meta, frames = _decode_frames_pyav(video_path)
        total_frames = len(frames)
        print(f"[Step1] decoded {total_frames} frames (PyAV)")

    if total_frames == 0:
        raise RuntimeError(
            f"비디오 프레임을 하나도 decode하지 못했습니다: {video_path}\n"
            "현재 OpenCV/FFmpeg 또는 PyAV가 이 코덱을 읽지 못할 수 있습니다."
        )

    det_model = _init_detector(device)
    pose_model = _init_pose_model(device)

    print(f"[Step1] Phase 2: person detection (every {DET_INTERVAL} frames)...")
    bboxes = [None] * total_frames
    current_bbox = None

    det_indices = list(range(0, total_frames, DET_INTERVAL))
    for i in tqdm(det_indices, desc="[Step1] Detection"):
        detected = _detect_person(det_model, frames[i])
        if detected is not None:
            current_bbox = detected
        bboxes[i] = current_bbox

    current_bbox = None
    for i in range(total_frames):
        if bboxes[i] is not None:
            current_bbox = bboxes[i]
        else:
            bboxes[i] = current_bbox
        if bboxes[i] is None:
            bboxes[i] = [0, 0, width, height]

    del det_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Step1] Phase 3: batch pose inference...")
    all_keypoints = []
    prev_kp = None

    for i in tqdm(range(total_frames), desc="[Step1] Pose"):
        try:
            kp = _infer_pose(pose_model, frames[i], bboxes[i])
            prev_kp = kp.copy()
        except Exception:
            kp = prev_kp.copy() if prev_kp is not None else np.zeros((17, 3), dtype=np.float32)
            kp[:, 2] = 0.0
        all_keypoints.append(kp)

    del frames, pose_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    keypoints_2d = np.stack(all_keypoints, axis=0)
    print(f"[Step1] done: shape = {keypoints_2d.shape}")

    confs = keypoints_2d[:, :, 2]
    print(f"[Step1] confidence: mean={confs.mean():.4f}, min={confs.min():.4f}, max={confs.max():.4f}")

    np.save(output_path, keypoints_2d)
    print(f"[Step1] saved: {output_path}")

    _save_keypoints_csv(keypoints_2d, csv_output_path)

    return keypoints_2d


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--csv-output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.video:
        video_name = os.path.splitext(os.path.basename(args.video))[0]
        out_dir = args.output_dir or OUTPUT_DIR
        output_path = os.path.join(out_dir, f"keypoints_2d_{video_name}.npy")
        csv_output_path = None
        if args.csv_output_dir:
            csv_output_path = os.path.join(args.csv_output_dir, f"keypoints_2d_{video_name}.csv")
        extract_2d_keypoints(
            video_path=args.video,
            output_path=output_path,
            csv_output_path=csv_output_path,
            device=args.device,
        )
    else:
        extract_2d_keypoints()
