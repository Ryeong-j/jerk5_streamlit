"""
step4_export.py — 3D keypoint를 ST-GCN format .npy + CSV로 저장

출력물:
  1) ST-GCN format .npy: shape (N, C, T, V, M) = (1, 3, T, 17, 1)
  2) CSV (wide format): 디버깅 및 시각적 확인용
"""
import os
import csv
import numpy as np

from config import (
    KEYPOINTS_3D_PATH, KEYPOINTS_2D_PATH,
    SKELETON_STGCN_PATH, SKELETON_CSV_PATH, OUTPUT_DIR,
    H36M_JOINTS, H36M_SKELETON,
    STGCN_NUM_CHANNELS, STGCN_NUM_JOINTS, STGCN_NUM_PERSONS,
)


def export_stgcn_npy(keypoints_3d, output_path=None):
    """
    3D keypoint를 ST-GCN 호환 .npy로 저장.

    shape: (N, C, T, V, M)
      N = 1 (샘플 수 — 영상 1개)
      C = 3 (x, y, z)
      T = 프레임 수
      V = 17 (H36M joints)
      M = 1 (사람 수)

    이 format은 ST-GCN, 2s-AGCN, CTR-GCN, InfoGCN 등
    대부분의 GCN 계열 시계열 분류 모델에서 사용하는 표준 format.

    Args:
        keypoints_3d: (T, 17, 3) numpy array — H36M 3D keypoints
        output_path: 저장 경로
    """
    output_path = output_path or SKELETON_STGCN_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    T = keypoints_3d.shape[0]
    N = 1
    C = STGCN_NUM_CHANNELS   # 3
    V = STGCN_NUM_JOINTS     # 17
    M = STGCN_NUM_PERSONS    # 1

    # ST-GCN format으로 reshape
    data = np.zeros((N, C, T, V, M), dtype=np.float32)

    # (T, V, C) → (N=1, C, T, V, M=1)
    data[0, 0, :, :, 0] = keypoints_3d[:, :, 0]  # x 좌표
    data[0, 1, :, :, 0] = keypoints_3d[:, :, 1]  # y 좌표
    data[0, 2, :, :, 0] = keypoints_3d[:, :, 2]  # z 좌표

    np.save(output_path, data)

    # shape 검증 출력
    print(f"[Step4] ST-GCN .npy 저장 완료: {output_path}")
    print(f"[Step4] shape: {data.shape} (N={N}, C={C}, T={T}, V={V}, M={M})")
    print(f"[Step4] dtype: {data.dtype}")
    print(f"[Step4] x 범위: [{data[0, 0].min():.4f}, {data[0, 0].max():.4f}]")
    print(f"[Step4] y 범위: [{data[0, 1].min():.4f}, {data[0, 1].max():.4f}]")
    print(f"[Step4] z 범위: [{data[0, 2].min():.4f}, {data[0, 2].max():.4f}]")

    return data


def export_csv(keypoints_3d, keypoints_2d=None, output_path=None):
    """
    3D keypoint를 CSV (wide format)로 저장.

    형식: frame_idx, joint0_x, joint0_y, joint0_z, joint0_conf, joint1_x, ...
    joint 이름은 H36M 17 joints 기준.

    Args:
        keypoints_3d: (T, 17, 3) — H36M 3D keypoints
        keypoints_2d: (T, 17, 3) — COCO 2D keypoints (confidence 포함) 또는 None
        output_path: 저장 경로
    """
    output_path = output_path or SKELETON_CSV_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    T = keypoints_3d.shape[0]

    # CSV 헤더 생성
    header = ["frame_idx"]
    for joint_name in H36M_JOINTS:
        header.extend([
            f"{joint_name}_x",
            f"{joint_name}_y",
            f"{joint_name}_z",
            f"{joint_name}_conf",
        ])

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for t in range(T):
            row = [t]
            for j in range(17):
                x, y, z = keypoints_3d[t, j]

                # confidence는 2D keypoints에서 가져옴 (없으면 1.0)
                if keypoints_2d is not None and t < len(keypoints_2d):
                    # 2D는 COCO format이므로 H36M joint에 대응하는 conf를 찾아야 함
                    # 간단한 접근: 합성 joint는 관련 joint들의 평균 confidence 사용
                    conf = _get_h36m_confidence(keypoints_2d[t], j)
                else:
                    conf = 1.0

                row.extend([f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", f"{conf:.4f}"])

            writer.writerow(row)

    print(f"[Step4] CSV 저장 완료: {output_path}")
    print(f"[Step4] 행 수: {T}, 열 수: {len(header)}")


def _get_h36m_confidence(coco_keypoints, h36m_joint_idx):
    """
    H36M joint에 대응하는 confidence 값을 COCO keypoints에서 계산.

    Args:
        coco_keypoints: (17, 3) — COCO format (x, y, conf)
        h36m_joint_idx: H36M joint 인덱스 (0~16)
    Returns:
        confidence: float
    """
    # H36M → COCO 직접 매핑 (역방향)
    # H36M_COCO_ORDER = [9, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
    # COCO_ORDER      = [0,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16]
    h36m_to_coco = {}
    for h_idx, c_idx in zip(
        [9, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3],
        [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    ):
        h36m_to_coco[h_idx] = c_idx

    if h36m_joint_idx in h36m_to_coco:
        coco_idx = h36m_to_coco[h36m_joint_idx]
        return float(coco_keypoints[coco_idx, 2])

    # 합성 joint의 confidence
    if h36m_joint_idx == 0:  # pelvis
        return float(np.mean(coco_keypoints[11:13, 2]))
    elif h36m_joint_idx == 7:  # spine
        return float(np.mean(coco_keypoints[[5, 6, 11, 12], 2]))
    elif h36m_joint_idx == 8:  # thorax
        return float(np.mean(coco_keypoints[5:7, 2]))
    elif h36m_joint_idx == 10:  # head
        return float(np.mean(coco_keypoints[1:5, 2]))
    else:
        return 1.0


# ============================================================
# 메인: 내보내기
# ============================================================

def export(keypoints_3d_path=None, keypoints_2d_path=None,
           stgcn_path=None, csv_path=None):
    """
    3D keypoint를 ST-GCN .npy와 CSV로 내보내기.

    Args:
        keypoints_3d_path: 3D keypoint 파일 경로
        keypoints_2d_path: 2D keypoint 파일 경로 (confidence 포함용)
        stgcn_path: ST-GCN .npy 저장 경로
        csv_path: CSV 저장 경로
    """
    keypoints_3d_path = keypoints_3d_path or KEYPOINTS_3D_PATH
    keypoints_2d_path = keypoints_2d_path or KEYPOINTS_2D_PATH
    stgcn_path = stgcn_path or SKELETON_STGCN_PATH
    csv_path = csv_path or SKELETON_CSV_PATH

    # 3D keypoints 로드
    print(f"[Step4] 3D keypoints 로딩: {keypoints_3d_path}")
    keypoints_3d = np.load(keypoints_3d_path)  # (T, 17, 3)
    print(f"[Step4] 3D keypoints shape: {keypoints_3d.shape}")

    # 2D keypoints 로드 (confidence 정보용, 없으면 None)
    keypoints_2d = None
    if os.path.exists(keypoints_2d_path):
        keypoints_2d = np.load(keypoints_2d_path)
        print(f"[Step4] 2D keypoints shape: {keypoints_2d.shape}")

    # 1) ST-GCN format .npy 저장
    stgcn_data = export_stgcn_npy(keypoints_3d, stgcn_path)

    # 2) CSV 저장
    export_csv(keypoints_3d, keypoints_2d, csv_path)

    # 검증: ST-GCN 데이터를 다시 로드하여 shape 확인
    print("\n[Step4] === 검증 ===")
    loaded = np.load(stgcn_path)
    print(f"[Step4] 다시 로드한 shape: {loaded.shape}")
    assert loaded.shape[0] == 1, f"N should be 1, got {loaded.shape[0]}"
    assert loaded.shape[1] == 3, f"C should be 3, got {loaded.shape[1]}"
    assert loaded.shape[3] == 17, f"V should be 17, got {loaded.shape[3]}"
    assert loaded.shape[4] == 1, f"M should be 1, got {loaded.shape[4]}"
    print("[Step4] ST-GCN format 검증 통과! (N=1, C=3, T=?, V=17, M=1)")

    # H36M skeleton adjacency 출력 (참고용)
    print("\n[Step4] H36M 17 Joints Skeleton Adjacency:")
    for parent, child in H36M_SKELETON:
        print(f"  {H36M_JOINTS[parent]:>16s} ({parent:2d}) → {H36M_JOINTS[child]:>16s} ({child:2d})")


# ============================================================
# 직접 실행
# ============================================================

if __name__ == "__main__":
    export()
