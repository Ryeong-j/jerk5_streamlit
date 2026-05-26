"""
run_pipeline.py — 전체 파이프라인을 순차 실행하는 메인 스크립트

실행 예시:
  python run_pipeline.py
  python run_pipeline.py --video "path/to/video.mp4"
  python run_pipeline.py --skip-existing
"""
import os
import sys
import time
import argparse

# skeleton_extraction 디렉토리를 기준으로 import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config


BY_TYPE_SUBDIRS = {
    "kp2d_path": "keypoints_2d_npy",
    "kp2d_csv_path": "keypoints_2d_csv",
    "kp3d_path": "keypoints_3d_npy",
    "kp3d_refined_path": "keypoints_3d_refined_npy",
    "stgcn_path": "skeleton_stgcn_npy",
    "csv_path": "skeleton_csv",
    "vis_path": "visualized_mp4",
    "barbell_path":   "barbell_in_skeleton_npy",
    "sk_19_path":     "skeleton_with_barbell_npy",
    "adjacency_path": "adjacency_19_npy",
    "alignment_diag_path": "alignment_diagnostics_json",
}


def build_output_paths(video_path, output_dir, layout="per_clip"):
    """입력 비디오 기준 출력 파일 경로 모음 생성."""
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    if layout == "per_clip":
        return {
            "video_name": video_name,
            "output_layout": layout,
            "kp2d_path": os.path.join(output_dir, f"keypoints_2d_{video_name}.npy"),
            "kp2d_csv_path": os.path.join(output_dir, f"keypoints_2d_{video_name}.csv"),
            "kp3d_path": os.path.join(output_dir, f"keypoints_3d_{video_name}.npy"),
            "kp3d_refined_path": os.path.join(output_dir, f"keypoints_3d_refined_{video_name}.npy"),
            "stgcn_path": os.path.join(output_dir, f"skeleton_stgcn_{video_name}.npy"),
            "csv_path": os.path.join(output_dir, f"skeleton_{video_name}.csv"),
            "vis_path": os.path.join(output_dir, f"visualized_{video_name}.mp4"),
            # per_clip 안에 새로 추가
            "detections_csv_path": os.path.join(output_dir, f"detections_{video_name}.csv"),
            "barbell_path":   os.path.join(output_dir, f"barbell_in_skeleton_{video_name}.npy"),
            "sk_19_path":     os.path.join(output_dir, f"skeleton_with_barbell_{video_name}.npy"),
            "adjacency_path": os.path.join(output_dir, f"adjacency_19_{video_name}.npy"),
            "alignment_diag_path": os.path.join(output_dir, f"alignment_diagnostics_{video_name}.json"),
        }

    if layout == "by_type":
        return {
            "video_name": video_name,
            "output_layout": layout,
            "kp2d_path": os.path.join(output_dir, BY_TYPE_SUBDIRS["kp2d_path"], f"keypoints_2d_{video_name}.npy"),
            "kp2d_csv_path": os.path.join(output_dir, BY_TYPE_SUBDIRS["kp2d_csv_path"], f"keypoints_2d_{video_name}.csv"),
            "kp3d_path": os.path.join(output_dir, BY_TYPE_SUBDIRS["kp3d_path"], f"keypoints_3d_{video_name}.npy"),
            "kp3d_refined_path": os.path.join(output_dir, BY_TYPE_SUBDIRS["kp3d_refined_path"], f"keypoints_3d_refined_{video_name}.npy"),
            "stgcn_path": os.path.join(output_dir, BY_TYPE_SUBDIRS["stgcn_path"], f"skeleton_stgcn_{video_name}.npy"),
            "csv_path": os.path.join(output_dir, BY_TYPE_SUBDIRS["csv_path"], f"skeleton_{video_name}.csv"),
            "vis_path": os.path.join(output_dir, BY_TYPE_SUBDIRS["vis_path"], f"visualized_{video_name}.mp4"),
        }

    raise ValueError(f"Unsupported output layout: {layout}")


def run_step(step_name, func, **kwargs):
    """단일 step 실행 및 시간 측정."""
    print(f"\n{'='*60}")
    print(f"  {step_name}")
    print(f"{'='*60}")
    start = time.time()
    try:
        result = func(**kwargs)
        elapsed = time.time() - start
        print(f"\n[완료] {step_name} — {elapsed:.1f}초 소요")
        return result
    except Exception as e:
        elapsed = time.time() - start
        print(f"\n[실패] {step_name} — {elapsed:.1f}초 후 오류 발생")
        raise


def process_video(video_path=None, output_dir=None, device=None,
                  skip_existing=False, step=None, include_overlay=True,
                  output_layout="per_clip"):
    """단일 비디오에 대해 전체 또는 부분 파이프라인 실행."""
    video_path = video_path or config.INPUT_VIDEO
    output_dir = output_dir or config.OUTPUT_DIR
    device = device or config.DEVICE

    os.makedirs(output_dir, exist_ok=True)
    paths = build_output_paths(video_path, output_dir, layout=output_layout)
    kp2d_path = paths["kp2d_path"]
    kp2d_csv_path = paths["kp2d_csv_path"]
    kp3d_path = paths["kp3d_path"]
    kp3d_refined_path = paths["kp3d_refined_path"]
    stgcn_path = paths["stgcn_path"]
    csv_path = paths["csv_path"]
    vis_path = paths["vis_path"]

    print(f"입력 비디오: {video_path}")
    print(f"출력 디렉토리: {output_dir}")
    print(f"디바이스: {device}")
    print(f"skip-existing: {skip_existing}")
    print(f"include-overlay: {include_overlay}")
    print(f"output-layout: {output_layout}")

    total_start = time.time()

    # ---- Step 1: 2D Keypoint 추출 ----
    if step is None or step == 1:
        if skip_existing and os.path.exists(kp2d_path):
            print(f"\n[건너뛰기] Step1: {kp2d_path} 이미 존재")
        else:
            from step1_extract_2d import extract_2d_keypoints
            run_step("Step 1: ViTPose-B 2D Keypoint 추출",
                     extract_2d_keypoints,
                     video_path=video_path, output_path=kp2d_path,
                     csv_output_path=kp2d_csv_path, device=device)

    # ---- Step 2: 3D Lifting ----
    if step is None or step == 2:
        if skip_existing and os.path.exists(kp3d_path):
            print(f"\n[건너뛰기] Step2: {kp3d_path} 이미 존재")
        else:
            from step2_lift_to_3d import lift_to_3d
            run_step("Step 2: MotionAGFormer-S (AP3D) 2D→3D Lifting",
                     lift_to_3d,
                     keypoints_2d_path=kp2d_path, output_path=kp3d_path,
                     video_path=video_path, device=device)

    # ---- Step 2.5: SynSP 3D Pose Refinement ----
    if step is None or step == 25:
        if skip_existing and os.path.exists(kp3d_refined_path):
            print(f"\n[건너뛰기] Step2.5: {kp3d_refined_path} 이미 존재")
        else:
            from step2_5_refine_3d import refine_3d
            run_step("Step 2.5: SynSP 3D Pose Refinement",
                     refine_3d,
                     keypoints_3d_path=kp3d_path, output_path=kp3d_refined_path,
                     device=device)

    kp3d_final_path = kp3d_refined_path if os.path.exists(kp3d_refined_path) else kp3d_path

    # ---- Step 3: 시각화 ----
    if include_overlay and (step is None or step == 3):
        if skip_existing and os.path.exists(vis_path):
            print(f"\n[건너뛰기] Step3: {vis_path} 이미 존재")
        else:
            from step3_visualize import visualize
            run_step("Step 3: Skeleton 시각화 영상 생성",
                     visualize,
                     video_path=video_path, keypoints_2d_path=kp2d_path,
                     keypoints_3d_path=kp3d_final_path, output_path=vis_path)
    elif step == 3 and not include_overlay:
        print("\n[건너뛰기] Step3: include_overlay=False 이므로 시각화를 생성하지 않음")

    # ---- Step 4: ST-GCN Export ----
    if step is None or step == 4:
        if skip_existing and os.path.exists(stgcn_path):
            print(f"\n[건너뛰기] Step4: {stgcn_path} 이미 존재")
        else:
            from step4_export import export
            run_step("Step 4: ST-GCN Format 내보내기",
                    export,
                    keypoints_3d_path=kp3d_final_path,keypoints_2d_path=kp2d_path,
                    stgcn_path=stgcn_path, csv_path=csv_path)
            
    # ---- Step 5: 바벨 좌표계 정합 ----
    if step is None or step == 5:
        if skip_existing and os.path.exists(paths["sk_19_path"]):
            print(f"\n[건너뛰기] Step5: {paths['sk_19_path']} 이미 존재")
        else:
            detections_csv = paths.get("detections_csv_path")
            if not detections_csv or not os.path.exists(detections_csv):
                print(f"\n[건너뛰기] Step5: detections CSV 없음 ({detections_csv})")
            else:
                from step5_align_barbell import align_barbell
                run_step("Step 5: 바벨 좌표계 정합 (H36M + 두 plate)",
                        align_barbell,
                        keypoints_2d_path=kp2d_path,
                        skeleton_stgcn_path=stgcn_path,
                        detections_csv_path=detections_csv,
                        output_dir=output_dir,
                        video_name=paths["video_name"],
                        method="A")

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  전체 파이프라인 완료 — 총 {total_elapsed:.1f}초 소요")
    print(f"{'='*60}")
    print(f"\n출력 파일:")
    output_paths = [kp2d_path, kp2d_csv_path, kp3d_path, kp3d_refined_path, stgcn_path, csv_path]
    if include_overlay:
        output_paths.append(vis_path)
    for p in output_paths:
        exists = "✓" if os.path.exists(p) else "✗"
        print(f"  {exists} {p}")

    paths["kp3d_final_path"] = kp3d_final_path
    paths["total_elapsed"] = total_elapsed
    return paths


def main():
    parser = argparse.ArgumentParser(description="3D Skeleton 추출 파이프라인")
    parser.add_argument("--step", type=int, default=None,
                    help="특정 step만 실행 (1, 2, 25, 3, 4, 5)")
    parser.add_argument("--video", type=str, default=None,
                        help="입력 비디오 경로 (기본값: config.INPUT_VIDEO)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="출력 디렉토리 (기본값: config.OUTPUT_DIR)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="이미 존재하는 중간 결과 파일은 건너뛰기")
    parser.add_argument("--device", type=str, default=None,
                        help="디바이스 (cuda / cpu)")
    parser.add_argument("--step", type=int, default=None,
                        help="특정 step만 실행 (1, 2, 25, 3, 4)")
    parser.add_argument("--no-overlay", action="store_true",
                        help="Step 3 overlay 영상을 생성하지 않음")
    parser.add_argument("--output-layout", type=str, default="per_clip",
                        choices=["per_clip", "by_type"],
                        help="출력 폴더 구조 (기본값: per_clip)")
    args = parser.parse_args()

    process_video(
        video_path=args.video,
        output_dir=args.output_dir,
        device=args.device,
        skip_existing=args.skip_existing,
        step=args.step,
        include_overlay=not args.no_overlay,
        output_layout=args.output_layout,
    )


if __name__ == "__main__":
    main()
