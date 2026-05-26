"""
app.py — Streamlit referee app entry point.

Flow:
  1. 사용자가 영상 업로드 (가이드라인 박스 위에 있음)
  2. 종목 + 메타데이터 폼 작성
  3. "분석 시작" 클릭
  4. 파이프라인 실행 (진행상황 표시)
  5. 결과 표시 — 오버레이 영상 + 판정 카드 + 메타데이터
"""
import os
import time
import json
import uuid

import streamlit as st

from pipeline.pipeline import run_pipeline, StageEvent
from pipeline.config import LIFT_CONFIG, STORAGE_DIR, CHECKPOINTS_DIR


# ============================================================
# Page setup
# ============================================================
st.set_page_config(
    page_title="역도 자동 판정 — Jerk5",
    page_icon="🏋️",
    layout="wide",
)

# IWF 공식 체급 (2018~)
WEIGHT_CLASSES_MEN = ["55", "61", "67", "73", "81", "89", "96", "102", "109", "+109"]
WEIGHT_CLASSES_WOMEN = ["45", "49", "55", "59", "64", "71", "76", "81", "87", "+87"]


# ============================================================
# Session state
# ============================================================
def _init_state():
    if "result" not in st.session_state:
        st.session_state.result = None
    if "uploaded_path" not in st.session_state:
        st.session_state.uploaded_path = None
    if "job_id" not in st.session_state:
        st.session_state.job_id = None


_init_state()


# ============================================================
# Header
# ============================================================
st.title("🏋️ 역도 자동 판정 시스템")
st.caption("ViTPose-B → MotionAGFormer-S → SynSP → YOLO26 barbell → STGCN++ 19-node ensemble")


# ============================================================
# 1. 가이드라인 박스
# ============================================================
with st.expander("📖 영상 업로드 가이드라인 (꼭 확인하세요)", expanded=True):
    st.markdown(
        """
        ### 🎥 영상 촬영 가이드라인

        **카메라 설정**
        - **각도**: 선수 정면을 향한 **고정 카메라** (삼각대 권장)
        - **방향**: **가로(landscape)** 로 촬영 — 세로 영상은 정확도가 떨어집니다
        - **거리**: 선수의 **전신 + 바닥의 바벨 + 머리 위 lockout 자세**가 모두 프레임 안에 들어와야 합니다
        - **흔들림 / 줌 / 팬 금지**: 시도 중 카메라가 움직이면 분석 실패

        **영상 사양**
        - **해상도**: 1080p (1920×1080) 권장, 최소 720p
        - **프레임 레이트**: 60fps 권장, 최소 30fps
        - **길이**: 4~10초 — lift-off 직전부터 lockout 직후까지
        - **포맷**: mp4 (H.264 / HEVC / AV1 모두 지원, 50MB 이하 권장)

        **촬영 조건**
        - **한 명만**: 분석 대상 선수만 명확히 잡혀야 합니다
        - **충분한 조명**: 실내 경기장 수준이면 충분
        - **시도 1회**: 한 영상에 한 번의 시도만

        **❗ 이렇게 찍으면 정확도가 떨어집니다**
        - 세로 영상, 손떨림, 줌 인/아웃, 선수가 프레임 밖으로 나감
        - 카메라가 선수 등 뒤 또는 위에서 내려보는 각도
        - 여러 명이 동시에 잡힘, 코치/심판이 선수를 가림
        """
    )


# ============================================================
# 2. 업로드 위젯
# ============================================================
st.markdown("### 📤 영상 업로드")
uploaded_file = st.file_uploader(
    "역도 시도 영상을 업로드하세요 (mp4 / mov / mkv)",
    type=["mp4", "mov", "mkv", "MP4"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    # save to storage
    job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    job_dir = os.path.join(STORAGE_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    save_path = os.path.join(job_dir, "input.mp4")
    with open(save_path, "wb") as f:
        f.write(uploaded_file.read())
    st.session_state.uploaded_path = save_path
    st.session_state.job_id = job_id
    st.session_state.result = None     # invalidate previous result

if st.session_state.uploaded_path:
    st.video(st.session_state.uploaded_path)


# ============================================================
# 3. 메타데이터 + 종목 폼
# ============================================================
st.markdown("### 📝 시도 정보")

with st.form("metadata_form", clear_on_submit=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        lift_type_label = st.radio(
            "종목 *",
            options=[("snatch", "인상 (Snatch)"),
                     ("clean_jerk", "용상 (Clean & Jerk)")],
            format_func=lambda x: x[1],
            horizontal=False,
        )
        lift_type = lift_type_label[0]

    with col2:
        gender = st.radio("성별 *", options=["남자", "여자"], horizontal=False)
    with col3:
        age_group = st.radio("연령대 *",
                              options=["청소년", "일반", "마스터"], horizontal=False)

    col4, col5 = st.columns(2)
    with col4:
        weight_classes = (WEIGHT_CLASSES_MEN if gender == "남자"
                           else WEIGHT_CLASSES_WOMEN)
        weight_class = st.selectbox("체급 (kg) *", options=weight_classes,
                                     index=len(weight_classes) // 2)
    with col5:
        self_eval = st.radio("본인 판단",
                              options=["성공", "실패", "모르겠음"],
                              horizontal=True, index=2)

    caption = st.text_input("캡션 (선택)", placeholder="예: 1차 시기, 컨디션 메모…",
                             max_chars=120)

    submitted = st.form_submit_button("▶ 분석 시작", type="primary",
                                       use_container_width=True)


# ============================================================
# 4. Run pipeline
# ============================================================
def _run_with_progress(video_path, lift_type, metadata, job_id):
    """Run pipeline with Streamlit progress UI."""
    stage_status = st.status("⏳ 분석 시작...", expanded=True)
    progress_bar = st.progress(0.0)
    stage_progress = {
        "decode": 0.05,
        "step1": 0.20,
        "step2": 0.50,
        "step25": 0.55,
        "barbell": 0.75,
        "align": 0.78,
        "classify": 0.95,
        "overlay": 1.00,
    }
    timing_log = []

    def cb(ev: StageEvent):
        with stage_status:
            if ev.status == "start":
                st.write(f"▶ **{ev.stage}** — {ev.message}")
            elif ev.status == "done":
                st.write(f"  ✓ {ev.stage} 완료 ({ev.elapsed:.1f}s)")
                timing_log.append((ev.stage, ev.elapsed))
                if ev.stage in stage_progress:
                    progress_bar.progress(stage_progress[ev.stage])
            elif ev.status == "progress":
                # only show inner progress occasionally
                if ev.stage in ("barbell", "classify"):
                    # don't spam status box
                    pass

    try:
        result = run_pipeline(
            video_path=video_path, lift_type=lift_type,
            metadata=metadata, job_id=job_id, progress_cb=cb,
        )
        stage_status.update(label=f"✓ 분석 완료 — 총 {result['total_elapsed']:.1f}초",
                             state="complete", expanded=False)
        progress_bar.progress(1.0)
        return result
    except Exception as e:
        stage_status.update(label=f"❌ 분석 실패: {type(e).__name__}",
                             state="error", expanded=True)
        with stage_status:
            st.exception(e)
        raise


if submitted:
    if st.session_state.uploaded_path is None:
        st.error("먼저 영상을 업로드하세요.")
    else:
        metadata = {
            "gender": gender,
            "age_group": age_group,
            "weight_class": weight_class,
            "self_evaluation": self_eval,
            "caption": caption,
        }
        try:
            result = _run_with_progress(
                video_path=st.session_state.uploaded_path,
                lift_type=lift_type,
                metadata=metadata,
                job_id=st.session_state.job_id,
            )
            st.session_state.result = result
        except Exception:
            st.session_state.result = None


# ============================================================
# 5. Result display
# ============================================================
result = st.session_state.result
if result is not None:
    st.divider()
    st.markdown("## 📊 분석 결과")

    # ---- Verdict card ----
    verdict = result["verdict"]
    is_success = verdict["verdict_idx"] == 1
    prob_pct = (verdict["prob_success"] if is_success
                else verdict["prob_fail"]) * 100

    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        st.metric("판정", "✅ 성공" if is_success else "❌ 실패",
                   delta=f"{prob_pct:.1f}% 확신", delta_color="off")
    with c2:
        st.metric("종목", result["lift_label"])
    with c3:
        meta = result["metadata"]
        st.markdown(
            f"""
            **체급**: {meta['weight_class']}kg  ·  **성별**: {meta['gender']}  
            **연령대**: {meta['age_group']}  ·  **본인 판단**: {meta['self_evaluation']}  
            {('**캡션**: ' + meta['caption']) if meta.get('caption') else ''}
            """
        )

    # ---- Overlay video ----
    st.markdown("### 🎬 오버레이 영상")
    overlay_path = result["paths"]["overlay_video"]
    if os.path.exists(overlay_path):
        st.video(overlay_path)
        with open(overlay_path, "rb") as f:
            st.download_button("오버레이 영상 다운로드", f.read(),
                                file_name=f"overlay_{result['job_id']}.mp4",
                                mime="video/mp4")
    else:
        st.warning("오버레이 영상이 생성되지 않았습니다.")

    # ---- Probability bar ----
    st.markdown("### 📈 모델 확신도")
    pcol1, pcol2 = st.columns(2)
    with pcol1:
        st.markdown(f"**성공 확률**: {verdict['prob_success']:.3f}")
        st.progress(verdict["prob_success"])
    with pcol2:
        st.markdown(f"**실패 확률**: {verdict['prob_fail']:.3f}")
        st.progress(verdict["prob_fail"])

    # ---- Fold-level breakdown ----
    with st.expander("🔬 5-fold 앙상블 상세"):
        st.markdown(
            "각 fold 모델의 softmax 확률 (총 5개) — 평균하여 최종 판정을 결정합니다."
        )
        import pandas as pd
        fold_df = pd.DataFrame(verdict["fold_probs"],
                                columns=["P(fail)", "P(success)"],
                                index=[f"fold {k}" for k in range(5)])
        fold_df["pred"] = fold_df["P(success)"].apply(
            lambda p: "✅ success" if p > 0.5 else "❌ fail")
        st.dataframe(fold_df, use_container_width=True)

    # ---- Pipeline timings ----
    with st.expander("⏱ 단계별 소요시간"):
        t = result["timings"]
        timing_df = pd.DataFrame({
            "stage": list(t.keys()),
            "elapsed (s)": list(t.values()),
        })
        timing_df["%"] = timing_df["elapsed (s)"] / result["total_elapsed"] * 100
        st.dataframe(timing_df.style.format({"elapsed (s)": "{:.2f}",
                                              "%": "{:.1f}"}),
                     use_container_width=True)
        st.markdown(f"**총 소요**: {result['total_elapsed']:.1f}초")

    # ---- Raw JSON ----
    with st.expander("📄 분석 결과 JSON"):
        st.json(result)


# ============================================================
# Sidebar — dev info / paths
# ============================================================
with st.sidebar:
    st.markdown("### ⚙️ 시스템 설정")
    from pipeline.config import (
        JERK5_SKELETON_ROOT, CHECKPOINTS_DIR, STORAGE_DIR, DEVICE,
        BARBELL_PIPELINE_DIR, YOLO_MODEL_FILE,
    )
    st.code(
        f"""DEVICE = {DEVICE}

JERK5_SKELETON_ROOT
  = {JERK5_SKELETON_ROOT}
  → {'✓' if os.path.isdir(JERK5_SKELETON_ROOT) else '✗ NOT FOUND'}

BARBELL_PIPELINE_DIR
  = {BARBELL_PIPELINE_DIR}
  → {'✓' if os.path.isdir(BARBELL_PIPELINE_DIR) else '✗ NOT FOUND'}

CHECKPOINTS_DIR
  = {CHECKPOINTS_DIR}
  → {'✓' if os.path.isdir(CHECKPOINTS_DIR) else '✗ NOT FOUND'}

STORAGE_DIR
  = {STORAGE_DIR}""",
        language="text",
    )

    # Quick check: required files present?
    st.markdown("### 📦 체크포인트 상태")

    # 1) barbell pipeline scripts + YOLO weight (in barbell_pipeline/)
    barbell_files = [
        ("Barbell run_pipeline.py", "run_pipeline.py"),
        ("Barbell inference_motion_v2.py", "inference_motion_v2.py"),
        ("Barbell post_process_seg_v1.py", "post_process_seg_v1.py"),
        ("Barbell select_seeds.py", "select_seeds.py"),
        ("Barbell cotracker_seed_track.py", "cotracker_seed_track.py"),
        (f"YOLO model ({YOLO_MODEL_FILE})", YOLO_MODEL_FILE),
    ]
    for label, fn in barbell_files:
        path = os.path.join(BARBELL_PIPELINE_DIR, fn)
        if os.path.exists(path):
            st.success(f"✓ {label}", icon="✅")
        else:
            st.error(f"✗ {label} — {fn}", icon="🚫")

    # 2) STGCN classifier ckpts (in checkpoints/)
    stgcn_files = [
        (f"STGCN snatch fold {k}",
         f"stgcnpp_19node_C3_snatch_fold{k}_best.pth") for k in range(5)
    ] + [
        (f"STGCN CJ fold {k}",
         f"stgcnpp_19node_C3_clean_jerk_fold{k}_best.pth") for k in range(5)
    ]
    for label, fn in stgcn_files:
        path = os.path.join(CHECKPOINTS_DIR, fn)
        if os.path.exists(path):
            st.success(f"✓ {label}", icon="✓")
        else:
            st.error(f"✗ {label} — {fn}", icon="🚫")

    st.markdown("---")
    st.markdown("### 🔄 세션 초기화")
    if st.button("결과 지우기", use_container_width=True):
        st.session_state.result = None
        st.session_state.uploaded_path = None
        st.session_state.job_id = None
        st.rerun()
