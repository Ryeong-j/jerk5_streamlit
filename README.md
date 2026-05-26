# 역도 자동 판정 (referee_app)

업로드된 역도 시도 영상을 자동으로 분석해서 성공/실패를 판정합니다.

```
영상 업로드
  → ViTPose-B (2D pose)
  → MotionAGFormer-S (3D lifting)
  → SynSP (temporal refinement)
  → ★ 4-stage barbell pipeline (YOLO + CoTracker3, 팀 레포 통합)
  → barbell alignment (17 + 2 = 19 node)
  → STGCN++ 5-fold ensemble (snatch / clean_jerk)
  → 판정 + 오버레이 영상
```

---

## 1. 폴더 구조 (필수)

이 앱은 **두 외부 코드베이스를 통합**합니다:
1. **스켈레톤 추출** — step1/2/2.5 (jerk5 프로젝트)
2. **바벨 트래킹** — TeamJerk5/barbell 4-stage 레포

권장 폴더 구조:
```
C:\Users\babie\OneDrive\Desktop\
├── jerk5\                              ← 기존 스켈레톤 추출 프로젝트
│   ├── skeleton_extraction\
│   │   ├── step1_extract_2d.py
│   │   ├── step2_lift_to_3d.py
│   │   ├── step2_5_refine_3d.py
│   │   └── ...
│   ├── checkpoints\                    ← step1/2/2.5 가중치 (4개)
│   │   ├── rtmdet_nano_...pth
│   │   ├── td-hm_ViTPose-base_...pth
│   │   ├── motionagformer-s-ap3d.pth.tr
│   │   └── synsp_h36m_fcn_3D.pth.tar
│   └── repos\
│       ├── mmpose\, MotionAGFormer\, SynSP\
│
└── referee_app\                        ← 이 폴더
    ├── app.py
    ├── pipeline\                       ← 우리 오케스트레이션
    │   ├── config.py, pipeline.py
    │   ├── barbell.py                  ← team 레포 subprocess wrapper
    │   ├── barbell_align.py, classifier.py
    │   ├── overlay.py, stgcn_model.py
    │   └── __init__.py
    ├── barbell_pipeline\               ← team 레포 통째로 vendor
    │   ├── 5data_best.pt               ← YOLO 가중치 (131MB, Google Drive)
    │   ├── run_pipeline.py
    │   ├── inference_motion_v2.py
    │   ├── post_process_seg_v1.py
    │   ├── select_seeds.py
    │   ├── cotracker_seed_track.py
    │   ├── requirements.txt
    │   └── README.md
    ├── checkpoints\                    ← STGCN++ 가중치 (10개)
    │   └── stgcnpp_19node_C3_*_fold{0..4}_best.pth
    └── storage\                        ← 분석 결과 자동 저장
```

---

## 2. 환경변수 (한 번만)

PowerShell:
```powershell
setx JERK5_SKELETON_ROOT "C:\Users\babie\OneDrive\Desktop\jerk5\skeleton_extraction"
setx JERK5_SKELETON_PROJECT "C:\Users\babie\OneDrive\Desktop\jerk5"
```

또는 매번 실행 시:
```powershell
$env:JERK5_SKELETON_ROOT = "C:\Users\babie\OneDrive\Desktop\jerk5\skeleton_extraction"
$env:JERK5_SKELETON_PROJECT = "C:\Users\babie\OneDrive\Desktop\jerk5"
streamlit run app.py
```

---

## 3. 패키지 설치

Python 3.11 가상환경 안에서:

```powershell
pip install -r requirements.txt

# mmpose / mmdet (Step 1)
pip install -U openmim
mim install mmengine "mmcv>=2.0.0" "mmdet>=3.0.0" "mmpose>=1.1.0"

# mmaction2 (분류기 backbone)
mim install "mmaction2>=1.2.0"
```

---

## 4. 체크포인트 배치 (총 15개)

| 위치 | 파일 | 크기 |
|---|---|---|
| `$JERK5_SKELETON_PROJECT/checkpoints/` | rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth | 4.2 MB |
| `$JERK5_SKELETON_PROJECT/checkpoints/` | td-hm_ViTPose-base_8xb64-210e_coco-256x192-216eae50_20230314.pth | 360 MB |
| `$JERK5_SKELETON_PROJECT/checkpoints/` | motionagformer-s-ap3d.pth.tr | 60 MB |
| `$JERK5_SKELETON_PROJECT/checkpoints/` | synsp_h36m_fcn_3D.pth.tar | 50 MB |
| `referee_app/barbell_pipeline/` | **5data_best.pt** | 131 MB |
| `referee_app/checkpoints/` | stgcnpp_19node_C3_snatch_fold{0..4}_best.pth | 5.5 MB × 5 |
| `referee_app/checkpoints/` | stgcnpp_19node_C3_clean_jerk_fold{0..4}_best.pth | 5.5 MB × 5 |

`5data_best.pt`는 **반드시 `barbell_pipeline/` 안**에 있어야 합니다 — team의 `run_pipeline.py`가 `HERE / "5data_best.pt"` 경로로 찾기 때문.

Google Drive 다운로드:
- https://drive.google.com/file/d/1P1TfvX5zjHwE97-fRkn2zITloppjbkl7/view
- 또는 `gdown 1P1TfvX5zjHwE97-fRkn2zITloppjbkl7 -O barbell_pipeline/5data_best.pt`

---

## 5. CoTracker3 가중치 (첫 실행 시 자동 다운로드)

`barbell_pipeline/cotracker_seed_track.py`가 첫 실행 시 `torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")`를 호출해서 **~50 MB** 가중치를 `~/.cache/torch/hub/`에 캐시합니다. 인터넷 1회 필요.

미리 받아두려면:
```powershell
python -c "import torch; torch.hub.load('facebookresearch/co-tracker', 'cotracker3_offline')"
```

---

## 6. 실행

```powershell
streamlit run app.py
```

브라우저에서 http://localhost:8501 — **사이드바에서 15개 체크포인트 + barbell_pipeline 스크립트 모두 ✓** 확인 후 영상 업로드.

---

## 7. 분석 소요시간 (예상)

| GPU | 5초 영상 (~300 frame) |
|---|---|
| RunPod A40 / RTX 4000 Ada | **2~4분** |
| 노트북 CPU만 | 15~20분 (CoTracker3 stage가 느림) |

가장 오래 걸리는 단계: **CoTracker3 (Step 4)** — 영상 전체를 GPU/RAM에 올려 forward+backward 추론. 환경변수로 조절 가능:
```powershell
$env:COTRACKER_MAX_SIDE = "512"     # 기본 768 → 512로 줄이면 메모리↓ 속도↑ 정밀도↓
$env:COTRACKER_DEVICE = "cuda"      # auto / cpu / mps / cuda
```

---

## 8. 외부 공유 (선택)

```powershell
# Cloudflare Tunnel (가입 불필요)
cloudflared tunnel --url http://localhost:8501
```

서버 배포 시:
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

---

## 9. 분석 결과 저장 위치

각 분석은 `storage/job_<timestamp>_<id>/`에 다음 파일을 남깁니다:

```
input.mp4
keypoints_2d.npy / .csv
keypoints_3d.npy
keypoints_3d_refined.npy
barbell.csv                            ← cotracker 출력 (frame_idx, side, x, y, visible)
skeleton_with_barbell.npy              ← (1, 3, T, 19, 1) STGCN 입력 텐서
overlay.mp4
result.json                            ← 모든 메타데이터 + 판정 + 타이밍
barbell_pipeline_stdout.log            ← team 파이프라인의 stdout (디버깅용)

# barbell_pipeline 내부 중간 산출물 (team 레포 출력 그대로):
<job_id>/detections_selected_*.csv
<job_id>/detections_postproc_*.csv
<job_id>/cotracker_<job_id>.csv
<job_id>/run_log_v9_v4_*.txt
```

---

## 10. 트러블슈팅

| 증상 | 원인 / 해결 |
|---|---|
| "JERK5_SKELETON_ROOT not found" | 환경변수 확인 `echo $env:JERK5_SKELETON_ROOT` |
| "BARBELL_PIPELINE_DIR not found" | `barbell_pipeline/` 폴더가 app과 같은 위치인지 확인 |
| "YOLO model 5data_best.pt not found" | Google Drive에서 받아 `barbell_pipeline/`에 넣었는지 |
| barbell stage가 "exit 1" | `storage/<job_id>/barbell_pipeline_stdout.log` 마지막 40줄 확인 |
| CoTracker3가 너무 느림 | `$env:COTRACKER_MAX_SIDE = "512"` 또는 GPU 환경에서 실행 |
| MPS (Mac) `grid_sampler_3d` 에러 | `$env:PYTORCH_ENABLE_MPS_FALLBACK = "1"` (코드가 자동 설정함) |
| AV1/HEVC 영상이 안 열림 | H.264로 트랜스코드: `ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4` |

`barbell_pipeline_stdout.log`에 4단계 모두의 출력이 합쳐서 저장되니, 어느 stage에서 실패했는지 거기서 확인할 수 있습니다.
