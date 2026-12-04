"""
바벨 궤적 분석 실습 프로그램 — Streamlit 앱 (플레이트 또는 폼롤러)

실행:  streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import analysis as A
import tracking as T
import viz as V
import player as PL
import mobile as MB

st.set_page_config(page_title="바벨 궤적 분석 실습", page_icon="🏋️", layout="wide",
                   initial_sidebar_state="auto")

import plotly.graph_objects as go
import streamlit.components.v1 as components


# ----------------------------------------------------------------------------
# 유틸
# ----------------------------------------------------------------------------

# Streamlit 버전 호환 (1.49+ 는 width="stretch", 그 이전은 use_container_width=True)
def _wide() -> dict:
    try:
        from packaging.version import parse as _v
        return {"width": "stretch"} if _v(st.__version__) >= _v("1.49") else {"use_container_width": True}
    except Exception:
        return {"use_container_width": True}


WIDE = _wide()

# ROI 지정용 그래프: 툴바와 스크롤 줌은 휴대폰에서 방해만 된다.
PLOT_CFG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


def embed_html(html: str, height: int = 660):
    """Streamlit 버전에 따라 iframe 임베드 API가 다르다."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=False)

def theme_name() -> str:
    try:
        t = st.context.theme.type  # Streamlit 1.44+
        return "dark" if t == "dark" else "light"
    except Exception:
        return "light"


def save_upload(uploaded) -> str:
    d = tempfile.mkdtemp(prefix="barpath_")
    path = os.path.join(d, uploaded.name)
    with open(path, "wb") as f:
        f.write(uploaded.getbuffer())
    return path


def bgr2pil(frame) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def preview_pil(frame, max_w: int = 640) -> Image.Image:
    """미리보기용 축소 이미지. 프레임을 넘길 때마다 원본을 보내면 느려진다."""
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, max(1, int(round(h * max_w / w)))),
                           interpolation=cv2.INTER_AREA)
    return bgr2pil(frame)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_frame(path: str, index: int):
    return T.read_frame(path, int(index))


@st.cache_data(show_spinner=False, max_entries=4)
def cached_preview_video(path: str, mtime: float, nframes: int):
    """
    브라우저가 재생할 수 있는 H.264 영상을 만들어 둔다.

    휴대폰·캡처 프로그램의 mp4 는 코덱이 제각각이라(mpeg4, HEVC 등) 그대로 심으면
    까만 화면만 나온다. 프레임은 건너뛰지 않으므로 프레임 번호가 원본과 일치한다.
    """
    try:
        if os.path.getsize(path) > 300_000_000 or nframes > 4000:
            return None
        out = os.path.join(tempfile.mkdtemp(prefix="prev_"), "preview.mp4")
        ok, n = V.transcode_preview(path, out, 720)
        if not ok:
            return None
        with open(out, "rb") as f:
            data = f.read()
        return data if len(data) <= 60_000_000 else None
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=32)
def cached_plate_fit(path: str, index: int, bbox: tuple):
    """원판 타원 맞춤 결과를 캐시한다 (위젯을 움직일 때마다 다시 계산하지 않도록)."""
    frame = T.read_frame(path, int(index))
    if frame is None:
        return None
    return T.fit_plate_ellipse(frame, bbox)


def reset_results():
    for k in ("rows", "df", "phases", "path_info", "summary"):
        st.session_state.pop(k, None)


# ----------------------------------------------------------------------------
# 사이드바 — 입력
# ----------------------------------------------------------------------------
MB.setup()          # 휴대폰 대응 CSS + 떠 있는 설정 버튼

st.sidebar.title("🏋️ 바벨 궤적 분석")
st.sidebar.caption("시상면 영상 기반 바벨 궤적 분석 · 플레이트 또는 폼롤러")

uploaded = st.sidebar.file_uploader("① 분석할 영상 (mp4)", type=["mp4", "mov", "avi", "m4v"])

_HERE = os.path.dirname(os.path.abspath(__file__))
# 실제 촬영한 샘플(폼롤러 인상)을 기본 데모로 쓰고, 없으면 합성 영상으로 대체한다.
DEMO_PATH = next((os.path.join(_HERE, n) for n in ("sample_lift.mp4", "test_lift.mp4")
                  if os.path.exists(os.path.join(_HERE, n))), "")
use_demo = False
if DEMO_PATH:
    use_demo = st.sidebar.checkbox(
        "영상 없이 샘플 영상으로 체험하기", value=False,
        help="실제로 촬영한 폼롤러 인상 영상으로 기능을 전부 둘러볼 수 있습니다. "
             "수행자가 오른쪽을 보고 있고 폼롤러 지름은 15cm로 맞춰 둡니다.")

if uploaded is None and not use_demo:
    st.title("바벨 궤적 분석 실습")
    st.markdown(
        """
좌측에서 **mp4 영상을 업로드하면** 분석이 시작됩니다.
영상이 없다면 좌측의 **"영상 없이 샘플 영상으로 체험하기"** 를 켜 보세요.
실제로 촬영한 폼롤러 인상 영상이 들어 있어 전 과정을 그대로 따라해 볼 수 있습니다.

**촬영 가이드 (수업 전 준비)**

| 항목 | 권장 |
|---|---|
| 카메라 위치 | 수행자의 **정측면(시상면)**, 삼각대 고정, 렌즈 높이 = 무릎~허리 |
| 거리 | 전신과 플레이트의 최고점까지 화면에 들어오도록 3~4 m |
| 프레임레이트 | 60 fps 권장 (30 fps도 가능) |
| 배경 | 플레이트와 색이 뚜렷이 구분되는 단순한 배경 |
| 표식 | 플레이트 **중앙에** 형광 스티커/테이프를 붙이면 자동 검출 성공률이 크게 올라갑니다 |
| 실측 | 플레이트 **지름(cm)을** 미리 재 두세요 — 픽셀→미터 보정에 사용됩니다 (표준 원판 45cm) |

측면에서 보면 플레이트는 원으로 보입니다. 이 원의 중심을 바벨 중심으로 간주하여 궤적을 추적합니다.
강의실에서 폼롤러로 대체하는 경우에도 동일하게 동작합니다. 지름 값만 실측해서 넣으세요.

**사선에서 찍어도 괜찮습니다.** 비스듬히 보면 원판이 타원으로 보이는데,
원판은 실제로 완전한 원이므로 그 **가로/세로 비가 곧 촬영 각도**입니다.
이 앱은 그 비를 자동으로 재어 수평 압축을 되돌립니다. 각도를 입력할 필요는 없습니다.
다만 카메라를 **위아래로 기울이는 것**은 보정할 수 없으니 삼각대를 수평으로 맞춰 주세요.
        """
    )
    st.stop()

# 영상 로드 (업로드가 데모보다 우선)
if uploaded is not None:
    new_name, new_path = uploaded.name, None
else:
    new_name, new_path = "__demo__", DEMO_PATH

if st.session_state.get("video_name") != new_name:
    st.session_state["video_path"] = new_path if new_path else save_upload(uploaded)
    st.session_state["video_name"] = new_name
    st.session_state.pop("span_slider", None)
    st.session_state.pop("annotated", None)
    reset_results()

demo_active = (uploaded is None and use_demo)
if demo_active:
    st.sidebar.success("샘플 영상(폼롤러 인상)으로 실행 중입니다.")

video_path = st.session_state["video_path"]
info = T.probe_video(video_path)

st.sidebar.markdown(f"**영상 정보** · {info.width}×{info.height} · {info.n_frames} 프레임")
fps = st.sidebar.number_input("② 프레임레이트 (fps)", 1.0, 480.0, float(round(info.fps, 2)), 1.0,
                              help="영상 메타값이 틀린 경우(슬로모션 등) 직접 입력하세요.")

methods = ["ROI 지정 + 추적 (권장)", "색상 마커 자동 검출"]
if T.yolo_available():
    methods.insert(1, "ROI + YOLO 보정")
method = st.sidebar.selectbox("③ 검출 방식", methods)

trackers = T.available_trackers()
tracker_name = st.sidebar.selectbox("추적 알고리즘", trackers,
                                    help="CSRT가 가장 정확합니다(opencv-contrib-python 필요).")

st.sidebar.markdown("**④ 실측 보정**")
roller_cm = st.sidebar.number_input("플레이트 지름 (cm)", 3.0, 80.0,
                                    15.0 if demo_active else 45.0, 0.5,
                                    help="추적 박스의 크기와 비교하여 픽셀→미터로 환산합니다. "
                                         "표준 원판 45cm · 폼롤러로 대체할 때는 실측값(보통 14~15cm).")
facing = st.sidebar.radio("수행자가 바라보는 방향", ["왼쪽", "오른쪽"],
                          index=1 if demo_active else 0, horizontal=True,
                          help="화면에서 수행자의 정면이 향하는 쪽. 몸쪽/앞쪽 부호를 정합니다.")
smooth_win = st.sidebar.slider("스무딩 강도 (프레임)", 5, 31, 9, 2)

st.sidebar.markdown("**⑤ 종목**")
lift_name = st.sidebar.selectbox(
    "분석할 종목", list(A.LIFT_PRESETS.keys()),
    help="역도(인상·용상)는 국면과 바패스 유형을 분석합니다. "
         "스쿼트·데드리프트·프레스·벤치프레스는 세트를 반복별로 나누어 "
         "속도 기반 훈련(VBT) 지표를 냅니다.")
lift_cfg = A.LIFT_PRESETS[lift_name]
lift_mode = lift_cfg["mode"]
if lift_mode == "reps":
    st.sidebar.caption("세트 전체를 한 영상에 담아 업로드하세요. 반복을 자동으로 나눕니다.")
elif lift_mode == "clean_jerk":
    st.sidebar.caption("클린과 저크를 각각 나누어 분석합니다.")

# ----------------------------------------------------------------------------
# 1단계 — 분석 구간
# ----------------------------------------------------------------------------
st.title("바벨 궤적 분석")

st.subheader("1단계 · 분석 구간 설정")
st.caption("영상 앞부분의 준비동작을 잘라내고 **실제 리프트 구간만** 남기세요. "
           "구간을 좁힐수록 추적도 빨라지고 국면 검출도 정확해집니다.")

last_frame = max(0, info.n_frames - 1)
sec = max(1, int(round(fps)))          # 1초에 해당하는 프레임 수

if "span_slider" not in st.session_state:
    st.session_state["span_slider"] = (0, last_frame)
if "cursor" not in st.session_state:
    st.session_state["cursor"] = 0


def _move_cursor(delta: int):
    st.session_state["cursor"] = int(np.clip(st.session_state["cursor"] + delta, 0, last_frame))


def _set_span(kind: str):
    s0, e0 = (int(x) for x in st.session_state["span_slider"])
    c = int(st.session_state["cursor"])
    if kind == "start":
        a, b = c, max(c + 10, e0)
    else:
        a, b = min(s0, max(0, c - 10)), max(c, 10)
    st.session_state["span_slider"] = (max(0, min(a, last_frame)),
                                       max(0, min(b, last_frame)))
    reset_results()


# ── 영상 재생기 ─────────────────────────────────────────
try:
    _mtime = os.path.getmtime(video_path)
except OSError:
    _mtime = 0.0

with st.spinner("재생용 영상 준비 중…"):
    _preview = cached_preview_video(video_path, _mtime, info.n_frames)

_s0, _e0 = (int(x) for x in st.session_state["span_slider"])
_cur0 = int(st.session_state["cursor"])
_live = False

if _preview and PL.available():
    _url = PL.media_url(_preview)
    if _url:
        _live = True
        _new_span, _new_cur = PL.mount(
            _url, fps, info.n_frames, info.width, info.height,
            (_s0, _e0), _cur0, dark=(theme_name() == "dark"), disp_h=400)

        # 재생기 안에서 끌어 옮긴 값을 받아 Streamlit 상태에 반영한다.
        if (_new_span and list(_new_span) != st.session_state.get("_bp_span_seen")
                and len(_new_span) == 2):
            st.session_state["_bp_span_seen"] = list(_new_span)
            a, b = int(_new_span[0]), int(_new_span[1])
            if (a, b) != (_s0, _e0):
                st.session_state["span_slider"] = (max(0, a), min(last_frame, b))
                reset_results()
                st.rerun()
        if _new_cur is not None and _new_cur != st.session_state.get("_bp_cur_seen"):
            st.session_state["_bp_cur_seen"] = int(_new_cur)
            if int(_new_cur) != _cur0:
                st.session_state["cursor"] = int(np.clip(int(_new_cur), 0, last_frame))
                st.rerun()

        st.caption("재생바 안의 **주황색 ▶ / ■ 손잡이를 직접 끌어서** 분석 구간을 잡으세요. "
                   "재생바를 클릭하면 그 지점으로 이동하고, 멈춘 위치를 "
                   "**여기를 분석 시작/끝으로** 버튼으로 지정할 수도 있습니다.")

if _preview and not _live:
    _span_frac = ((_s0 / last_frame, _e0 / last_frame) if last_frame else None)
    _html, _h = V.player_html(_preview, fps, theme_name(),
                              info.width, info.height, 400, span=_span_frac)
    embed_html(_html, height=_h)
    st.caption("재생바 위의 **주황 띠와 시작·끝 표시**가 현재 분석 구간입니다. "
               "재생하다 멈춘 지점의 **프레임 번호**가 오른쪽에 크게 뜨니, "
               "그 번호를 아래 **프레임 번호** 칸에 넣고 시작/끝으로 지정하세요.")
elif not _preview:
    st.info("이 영상은 재생기를 띄우지 못했습니다(용량이 크거나 코덱을 변환할 수 없음). "
            "아래 버튼과 슬라이더로 프레임을 넘겨 보세요.")

# ── 구간 지정 버튼 ──────────────────────────────────────
# 재생기 안에 같은 버튼이 있을 때는(=_live) 중복으로 띄우지 않는다.
sb = st.columns([1, 1, 1]) if not _live else [None, None, st.container()]
if not _live:
    with sb[0]:
        if st.button("▶ 이 프레임을 **분석 시작**으로", **WIDE):
            _set_span("start")
            st.rerun()
    with sb[1]:
        if st.button("■ 이 프레임을 **분석 끝**으로", **WIDE):
            _set_span("end")
            st.rerun()
with sb[2]:
    if st.button("🔎 움직임 자동 감지", **WIDE,
                 help="정지 상태가 끝나는 지점을 찾아 구간을 제안합니다."):
        with st.spinner("영상을 훑어 정지 구간을 찾는 중…"):
            st.session_state["span_slider"] = T.detect_motion_span(video_path)
        reset_results()
        st.rerun()

# ── 프레임 이동 ─────────────────────────────────────────
def _sync_cursor_num():
    st.session_state["cursor"] = int(np.clip(st.session_state["cursor_num"], 0, last_frame))


if _live:
    # 프레임 이동 버튼은 재생기 안에 있다. 여기서는 숫자 입력만 남긴다.
    st.session_state["cursor_num"] = int(st.session_state["cursor"])
    st.number_input("프레임 번호로 바로 가기", 0, last_frame, key="cursor_num",
                    step=1, on_change=_sync_cursor_num)
else:
    nav = st.columns([1, 1, 1, 1, 1, 1, 1.6, 3])
    _steps = [("⏮", "처음으로", -10**9), ("◀◀", "1초 뒤로", -sec), ("◀", "1프레임 뒤로", -1),
              ("▶", "1프레임 앞으로", 1), ("▶▶", "1초 앞으로", sec), ("⏭", "끝으로", 10**9)]
    for i, (lab, tip, delta) in enumerate(_steps):
        with nav[i]:
            if st.button(lab, help=tip, key=f"nav_{i}", **WIDE):
                _move_cursor(delta)
                st.rerun()
    with nav[6]:
        st.session_state["cursor_num"] = int(st.session_state["cursor"])
        st.number_input("프레임 번호", 0, last_frame, key="cursor_num",
                        step=1, on_change=_sync_cursor_num,
                        label_visibility="collapsed")
    with nav[7]:
        st.slider("재생 위치 (프레임)", 0, last_frame, key="cursor",
                  label_visibility="collapsed")

cur = int(st.session_state["cursor"])
cur_img = cached_frame(video_path, cur)

# ── 선택된 구간 ──────────────────────────────────────────
f_start, f_end = st.slider("분석 구간 (프레임) — 양쪽 손잡이를 끌어 조정", 0, last_frame,
                           key="span_slider")
dur = (f_end - f_start + 1) / fps
st.caption(f"선택 구간: **{f_start} ~ {f_end}** 프레임 · "
           f"{f_start / fps:.2f}s ~ {f_end / fps:.2f}s · 길이 {dur:.2f}초")

first_frame = cached_frame(video_path, f_start)
end_frame_img = cached_frame(video_path, f_end)
if first_frame is None:
    st.error("시작 프레임을 읽을 수 없습니다. 다른 구간을 선택하세요.")
    st.stop()

def _frame_previews():
    pv_main, pv_side = st.columns([2, 1])
    with pv_main:
        if cur_img is not None:
            st.image(preview_pil(cur_img, 720),
                     caption=f"현재 위치 — {cur} 프레임 · {cur / fps:.2f}s", **WIDE)
    with pv_side:
        st.caption("선택된 구간")
        st.image(preview_pil(first_frame, 360),
                 caption=f"▶ 시작 {f_start} ({f_start / fps:.2f}s)", **WIDE)
        if end_frame_img is not None:
            st.image(preview_pil(end_frame_img, 360),
                     caption=f"■ 끝 {f_end} ({f_end / fps:.2f}s)", **WIDE)


if _live:
    # 재생기에서 이미 보고 있으므로 기본은 접어 둔다 (휴대폰에서 스크롤이 길어지지 않게)
    with st.expander("선택한 프레임 이미지로 확인하기"):
        _frame_previews()
else:
    _frame_previews()

if f_end - f_start < 10:
    st.warning("구간이 너무 짧습니다. 최소 10프레임 이상 남겨 주세요.")

st.divider()

# ----------------------------------------------------------------------------
# 2단계 — 검출 대상 지정
# ----------------------------------------------------------------------------

bbox = None
color_range = None

if method.startswith("색상"):
    st.subheader("2단계 · 색상 마커 지정")
    c1, c2 = st.columns([1, 1])
    with c1:
        preset = st.selectbox("마커 색상", list(T.COLOR_PRESETS.keys()))
        lo, hi = T.COLOR_PRESETS[preset]
        h_lo, h_hi = st.slider("색조 H", 0, 179, (lo[0], hi[0]))
        s_lo = st.slider("채도 S 최소", 0, 255, lo[1])
        v_lo = st.slider("명도 V 최소", 0, 255, lo[2])
        min_area = st.slider("최소 면적 (px²)", 20, 3000, 120, 10)
        color_range = ((h_lo, s_lo, v_lo), (h_hi, 255, 255))
    with c2:
        box, mask = T.detect_color_mask(first_frame, color_range[0], color_range[1], min_area)
        prev = first_frame.copy()
        if box:
            x, y, w, h = box
            cv2.rectangle(prev, (x, y), (x + w, y + h), (52, 104, 235), 2)
            st.success(f"마커 검출됨 — 크기 {w}×{h} px")
        else:
            st.warning("첫 프레임에서 마커를 찾지 못했습니다. 색조/채도 범위를 넓혀 보세요.")
        st.image(bgr2pil(prev), caption="첫 프레임 검출 결과", **WIDE)
        st.image(mask, caption="색상 마스크", **WIDE)
    bbox = box

else:
    st.subheader("2단계 · 분석 시작 프레임에서 플레이트 지정")
    st.caption("측면 촬영이므로 플레이트는 **원으로** 보입니다. 그 원을 감싸도록 박스를 지정하세요. "
           "폼롤러로 대체한 경우에는 끝면의 원을 지정하면 됩니다.")

    ORANGE_HEX, BLUE_HEX = "#eb6834", "#2a78d6"
    ORANGE, BLUE = (52, 104, 235), (214, 120, 42)   # OpenCV 는 BGR 순서

    # ── (1) 전체 화면에서 대략 지정 ─────────────────────────
    # 박스를 다 그린 뒤에도 그래프를 띄워 두면 휴대폰에서 그 위를 쓸어도 화면이
    # 내려가지 않는다(드래그를 그래프가 가져가 버린다). 그래서 지정이 끝나면
    # 평범한 이미지로 바꾸고, '다시 그리기'를 눌렀을 때만 그래프를 띄운다.
    nonce = st.session_state.get("roi_nonce", 0)
    _cur = st.session_state.get("drag_bbox")
    if "roi_edit" not in st.session_state:
        st.session_state["roi_edit"] = _cur is None

    if st.session_state["roi_edit"]:
        st.markdown("**전체 화면에서 플레이트를 감싸도록 드래그하세요**")
        st.caption("손가락(또는 마우스)으로 원판을 감싸게 끌면 됩니다. "
                   "이미 그려진 박스 위에 다시 끌면 새 박스로 바뀝니다.")

        disp_w = 640
        scale = disp_w / first_frame.shape[1]
        disp_h = int(first_frame.shape[0] * scale)
        pil = bgr2pil(cv2.resize(first_frame, (disp_w, disp_h)))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, info.width], y=[0, info.height],
                                 mode="markers", marker=dict(opacity=0), hoverinfo="skip"))
        fig.add_layout_image(dict(source=pil, xref="x", yref="y", x=0, y=0,
                                  sizex=info.width, sizey=info.height,
                                  sizing="stretch", layer="below"))
        fig.update_xaxes(range=[0, info.width], visible=False, constrain="domain")
        fig.update_yaxes(range=[info.height, 0], visible=False,
                         scaleanchor="x", scaleratio=1)
        # 세로 영상은 640px 기준으로 재면 그래프가 1000px 를 넘어 휴대폰에서 끔찍해진다.
        # 높이를 묶어 두면 plotly 가 비율을 지키며 가운데에 맞춰 넣는다.
        chart_h = int(min(disp_h + 40, 560))
        fig.update_layout(dragmode="select", height=chart_h,
                          margin=dict(l=0, r=0, t=0, b=0),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          showlegend=False,
                          newselection=dict(line=dict(color=ORANGE_HEX, width=2)))

        # 지정된 박스는 '그림'으로만 겹쳐 둔다. 선택 영역으로 남기면 그 위를 끌 때
        # 새로 그려지지 않고 통째로 끌려간다.
        if _cur:
            cx0, cy0, cw0, ch0 = _cur
            fig.add_shape(type="rect", x0=cx0, y0=cy0, x1=cx0 + cw0, y1=cy0 + ch0,
                          line=dict(color=ORANGE_HEX, width=2),
                          fillcolor="rgba(235,104,52,0.10)", layer="above")

        ev = st.plotly_chart(fig, key=f"roi_pick_{nonce}", on_select="rerun",
                             selection_mode="box", config=PLOT_CFG, **WIDE)

        sel = None
        try:
            boxes = ev.selection.get("box") if ev and ev.selection else None
            if boxes:
                b = boxes[-1]
                xs, ys = sorted(b["x"]), sorted(b["y"])
                sel = (int(xs[0]), int(ys[0]), int(xs[1] - xs[0]), int(ys[1] - ys[0]))
        except Exception:
            sel = None

        if sel and sel[2] > 5 and sel[3] > 5 and sel != _cur:
            st.session_state["drag_bbox"] = sel
            st.session_state["roi_nonce"] = nonce + 1
            st.session_state["roi_edit"] = False      # 지정 끝 → 화면이 다시 스크롤된다
            st.session_state.pop("plate_sig", None)
            reset_results()
            st.rerun()

        if _cur is not None and st.button("↩ 지정 끝내기 (지금 박스 유지)", **WIDE):
            st.session_state["roi_edit"] = False
            st.rerun()

    bbox = st.session_state.get("drag_bbox")

    if bbox is None:
        if not st.session_state["roi_edit"]:
            st.session_state["roi_edit"] = True
            st.rerun()
        st.info("이미지 위에서 플레이트를 감싸도록 드래그하세요.")
    elif not st.session_state["roi_edit"]:
        _prev = first_frame.copy()
        _th = max(2, int(first_frame.shape[1] / 300))
        cv2.rectangle(_prev, (bbox[0], bbox[1]), (bbox[0] + bbox[2], bbox[1] + bbox[3]),
                      ORANGE, _th)
        st.image(preview_pil(_prev, 640), caption="지정한 플레이트 위치", **WIDE)
        if st.button("✎ 박스 다시 그리기", **WIDE):
            st.session_state["roi_edit"] = True
            st.rerun()

    # ── (2) 확대 화면에서 원 맞추기 ─────────────────────────
    if bbox is not None:
        plate_fit = None
        auto_on = st.checkbox("원판 자동 맞춤 (지름 측정 정확도 ↑ · 사선 보정 근거)", value=True,
                              help="원판 테두리를 정밀하게 재어 자동으로 맞춥니다. "
                                   "결과가 어긋나면 아래 확대 화면에서 직접 드래그해 고치세요.")
        if auto_on:
            plate_fit = cached_plate_fit(video_path, int(f_start), tuple(int(v) for v in bbox))
            if plate_fit is not None:
                bbox = plate_fit["bbox"]

        auto_box = tuple(int(v) for v in bbox)
        if st.session_state.get("plate_sig") != auto_box:
            st.session_state["plate_sig"] = auto_box
            st.session_state["edge_l"] = auto_box[0]
            st.session_state["edge_r"] = auto_box[0] + auto_box[2]
            st.session_state["edge_t"] = auto_box[1]
            st.session_state["edge_b"] = auto_box[1] + auto_box[3]

        el, er = int(st.session_state["edge_l"]), int(st.session_state["edge_r"])
        et, eb = int(st.session_state["edge_t"]), int(st.session_state["edge_b"])
        if er - el < 6:
            er = el + 6
        if eb - et < 6:
            eb = et + 6
        bbox = (el, et, er - el, eb - et)
        px, py, pw, phh = bbox
        manual_edit = tuple(bbox) != auto_box

        zoom_edit = st.session_state.setdefault("zoom_edit", False)
        st.markdown("**원판 테두리 확인**")
        if zoom_edit:
            st.caption("주황 원과 네 점이 원판 테두리에 겹치도록 **원판을 감싸게 드래그**하세요. "
                       "맞췄으면 아래 **맞추기 끝내기**를 누르면 화면이 다시 스크롤됩니다.")
        else:
            st.caption("원이 원판 테두리와 맞으면 그대로 두세요. "
                       "어긋났을 때만 **원 직접 맞추기**를 누르거나, 아래 화살표로 1픽셀씩 밀면 됩니다.")

        zpad = int(max(pw, phh) * 0.75)
        zx0, zy0 = max(0, px - zpad), max(0, py - zpad)
        zx1 = min(info.width, px + pw + zpad)
        zy1 = min(info.height, py + phh + zpad)
        crop = first_frame[zy0:zy1, zx0:zx1]

        zc1, zc2 = st.columns([3, 2])
        with zc1:
            if crop.size and not zoom_edit:
                # 정적 이미지 — 터치로 화면을 넘길 수 있다.
                _z = crop.copy()
                _cxp, _cyp = px - zx0 + pw / 2.0, py - zy0 + phh / 2.0
                _th = max(1, int(max(pw, phh) / 40))
                cv2.ellipse(_z, (int(round(_cxp)), int(round(_cyp))),
                            (max(1, pw // 2), max(1, phh // 2)), 0, 0, 360, ORANGE, _th + 1)
                cv2.rectangle(_z, (px - zx0, py - zy0),
                              (px - zx0 + pw, py - zy0 + phh), BLUE, max(1, _th))
                for _pt in ((px - zx0, _cyp), (px - zx0 + pw, _cyp),
                            (_cxp, py - zy0), (_cxp, py - zy0 + phh)):
                    cv2.circle(_z, (int(round(_pt[0])), int(round(_pt[1]))),
                               _th * 3, ORANGE, -1)
                    cv2.circle(_z, (int(round(_pt[0])), int(round(_pt[1]))),
                               _th * 3, (255, 255, 255), max(1, _th))
                st.image(preview_pil(_z, 560), **WIDE)
                if st.button("✎ 원 직접 맞추기", **WIDE):
                    st.session_state["zoom_edit"] = True
                    st.rerun()

            if crop.size and zoom_edit:
                zw = 560
                zh = max(1, int(round(crop.shape[0] * zw / crop.shape[1])))
                zpil = bgr2pil(cv2.resize(crop, (zw, zh), interpolation=cv2.INTER_NEAREST))

                zfig = go.Figure()
                zfig.add_trace(go.Scatter(x=[zx0, zx1], y=[zy0, zy1], mode="markers",
                                          marker=dict(opacity=0), hoverinfo="skip"))
                zfig.add_layout_image(dict(source=zpil, xref="x", yref="y",
                                           x=zx0, y=zy0, sizex=zx1 - zx0, sizey=zy1 - zy0,
                                           sizing="stretch", layer="below"))
                zfig.add_shape(type="rect", x0=px, y0=py, x1=px + pw, y1=py + phh,
                               line=dict(color=BLUE_HEX, width=1), layer="above")
                zfig.add_shape(type="circle", x0=px, y0=py, x1=px + pw, y1=py + phh,
                               line=dict(color=ORANGE_HEX, width=3), layer="above")
                zfig.add_trace(go.Scatter(
                    x=[px, px + pw, px + pw / 2, px + pw / 2],
                    y=[py + phh / 2, py + phh / 2, py, py + phh],
                    mode="markers",
                    marker=dict(color=ORANGE_HEX, size=13,
                                line=dict(color="#ffffff", width=2)),
                    hoverinfo="skip"))
                zfig.update_xaxes(range=[zx0, zx1], visible=False, constrain="domain")
                zfig.update_yaxes(range=[zy1, zy0], visible=False,
                                  scaleanchor="x", scaleratio=1)
                zfig.update_layout(dragmode="select", height=int(min(zh + 40, 460)),
                                   margin=dict(l=0, r=0, t=0, b=0),
                                   paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                                   newselection=dict(line=dict(color=ORANGE_HEX, width=2)))

                znonce = st.session_state.get("zoom_nonce", 0)
                zev = st.plotly_chart(zfig, key=f"plate_zoom_{znonce}",
                                      on_select="rerun", selection_mode="box",
                                      config=PLOT_CFG, **WIDE)
                zsel = None
                try:
                    zb = zev.selection.get("box") if zev and zev.selection else None
                    if zb:
                        b = zb[-1]
                        xs, ys = sorted(b["x"]), sorted(b["y"])
                        zsel = (int(round(xs[0])), int(round(ys[0])),
                                int(round(xs[1])), int(round(ys[1])))
                except Exception:
                    zsel = None

                if zsel and zsel[2] - zsel[0] > 5 and zsel[3] - zsel[1] > 5:
                    if (zsel[0], zsel[1], zsel[2], zsel[3]) != (el, et, er, eb):
                        st.session_state["edge_l"] = zsel[0]
                        st.session_state["edge_t"] = zsel[1]
                        st.session_state["edge_r"] = zsel[2]
                        st.session_state["edge_b"] = zsel[3]
                        st.session_state["zoom_nonce"] = znonce + 1
                        reset_results()
                        st.rerun()

                if st.button("✓ 맞추기 끝내기", **WIDE):
                    st.session_state["zoom_edit"] = False
                    st.rerun()

            # ── 1픽셀 미세 조정 ──────────────────────────────
            def _nudge(key: str, d: int):
                st.session_state[key] = int(st.session_state[key]) + d

            with st.expander("1픽셀씩 미세 조정"):
                _rows = [[("좌 ◀", "edge_l", -1), ("좌 ▶", "edge_l", 1),
                          ("우 ◀", "edge_r", -1), ("우 ▶", "edge_r", 1)],
                         [("위 ▲", "edge_t", -1), ("위 ▼", "edge_t", 1),
                          ("아래 ▲", "edge_b", -1), ("아래 ▼", "edge_b", 1)]]
                for r, row in enumerate(_rows):
                    nb = st.columns(4)
                    for i, (lab, key, d) in enumerate(row):
                        with nb[i]:
                            if st.button(lab, key=f"nudge_{r}_{i}", **WIDE):
                                _nudge(key, d)
                                reset_results()
                                st.rerun()
                st.caption("각 변을 1픽셀씩 움직입니다 — 좌·우는 ◀▶, 위·아래는 ▲▼")

        with zc2:
            st.metric("원판 크기", f"{pw} × {phh} px")
            if manual_edit:
                st.caption("✏️ **직접 맞춘 값**을 사용합니다.")
            if plate_fit is not None and not manual_edit:
                st.caption(f"원판 가로/세로 비 **{plate_fit['ratio']:.3f}** → "
                           f"추정 촬영 각도 약 **{plate_fit['angle_deg']:.0f}°**")
            elif plate_fit is None and auto_on:
                st.caption("원판 테두리를 자동으로 찾지 못했습니다. "
                           "확대 화면에서 직접 맞춰 주세요.")
            ratio_now = pw / max(1, phh)
            st.caption(f"현재 비 {ratio_now:.3f} · 지름 {roller_cm} cm 기준 → "
                       f"약 {phh / (roller_cm/100):.0f} px/m (수직축)")
            if st.button("↺ 자동 맞춤으로", **WIDE):
                st.session_state.pop("plate_sig", None)
                reset_results()
                st.rerun()

    # YOLO 후보 제안
    if "YOLO" in method:
        with st.expander("YOLO 후보 박스 보기 (클릭하여 자동 제안 받기)"):
            model_path = st.text_input("모델 경로", "yolo11n.pt",
                                       help="직접 학습한 플레이트 검출 모델(best.pt)이 있으면 그 경로를 넣으세요.")
            conf = st.slider("신뢰도 임계값", 0.05, 0.9, 0.25, 0.05)
            if st.button("첫 프레임 검출 실행"):
                helper = T.YoloHelper(model_path=model_path, conf=conf)
                with st.spinner("YOLO 모델 로드 및 검출 중…"):
                    dets = helper.detect(first_frame)
                if not dets:
                    st.warning("검출된 객체가 없습니다. ROI를 직접 지정하세요.")
                else:
                    prev = first_frame.copy()
                    for k, d in enumerate(dets):
                        x, y, w, h = d["bbox"]
                        cv2.rectangle(prev, (x, y), (x + w, y + h), (122, 175, 27), 2)
                        cv2.putText(prev, f"{k}:{d['name']}", (x, max(15, y - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (122, 175, 27), 2)
                    st.image(bgr2pil(prev), **WIDE)
                    st.session_state["yolo_dets"] = dets
            dets = st.session_state.get("yolo_dets")
            if dets:
                labels = [f"{k}: {d['name']} ({d['conf']:.2f})" for k, d in enumerate(dets)]
                pick = st.selectbox("추적에 사용할 박스", labels)
                if st.button("이 박스를 ROI로 사용"):
                    st.session_state["forced_bbox"] = dets[int(pick.split(":")[0])]["bbox"]
        if st.session_state.get("forced_bbox"):
            bbox = st.session_state["forced_bbox"]
            st.success(f"YOLO 박스 사용 중: {bbox}")

st.divider()

# ----------------------------------------------------------------------------
# 실행
# ----------------------------------------------------------------------------
st.subheader("3단계 · 추적 및 분석 실행")
run = st.button("▶ 분석 실행", type="primary", disabled=(bbox is None))
if bbox is None:
    st.info("먼저 플레이트 위치를 지정하세요.")

if run:
    bar = st.progress(0.0, text="준비 중…")

    def prog(p, msg):
        bar.progress(min(1.0, p), text=msg)

    try:
        if method.startswith("색상"):
            rows = T.track_color(video_path, color_range[0], color_range[1],
                                 f_start, f_end, min_area, prog)
        else:
            helper = None
            if "YOLO" in method:
                helper = T.YoloHelper(model_path=st.session_state.get("yolo_model", "yolo11n.pt"))
            rows = T.track_roi(video_path, bbox, f_start, f_end, tracker_name,
                               yolo_helper=helper, yolo_every=10, progress=prog)
        if len(rows) < 10:
            st.error("추적된 프레임이 너무 적습니다. 구간이나 ROI를 다시 확인하세요.")
            st.stop()

        d_m = roller_cm / 100.0
        axes = T.measure_plate_axes(video_path, rows)
        if axes is not None and 0.55 <= axes["ratio"] <= 1.05:
            # 원판은 실제로 원이므로 가로/세로 비 = cos(촬영각).
            # 축별로 축척을 따로 두면 사선 촬영의 수평 압축이 그대로 되돌아온다.
            calib = A.Calibration(
                px_per_m=axes["h_px"] / d_m,
                px_per_m_x=axes["w_px"] / d_m,
                angle_deg=axes["angle_deg"],
                source=(f"원판 지름 {roller_cm} cm ↔ 화면상 "
                        f"가로 {axes['w_px']:.1f} px · 세로 {axes['h_px']:.1f} px "
                        f"({axes['n']}프레임 중앙값)"),
                facing="left" if facing == "왼쪽" else "right")
        else:
            sizes = np.array([r["w_px"] for r in rows])
            calib = A.Calibration(
                px_per_m=float(np.median(sizes)) / d_m,
                source=(f"플레이트 지름 {roller_cm} cm ↔ 중앙값 {np.median(sizes):.1f} px "
                        f"(원판 테두리를 찾지 못해 사선 보정 없음)"),
                facing="left" if facing == "왼쪽" else "right")

        df = A.build_kinematics(rows, fps, calib, info.height, smooth_win)
        phases = A.detect_phases(df)
        path_info = A.classify_bar_path(df, phases)
        summary = A.summarize(df, phases, path_info, fps)

        reps, rep_tbl, rep_sum, cj = [], None, {}, None
        if lift_mode == "reps":
            reps = A.segment_concentric(df, min_rom=lift_cfg["min_rom"])
            rep_tbl = A.analyze_reps(df, reps)
            rep_sum = A.summarize_rep_set(reps)
        elif lift_mode == "clean_jerk":
            cj = A.split_clean_jerk(df, min_rom=lift_cfg["min_rom"])

        st.session_state.update(rows=rows, df=df, phases=phases,
                                path_info=path_info, summary=summary, calib=calib,
                                lift_name=lift_name, lift_mode=lift_mode,
                                reps=reps, rep_tbl=rep_tbl, rep_sum=rep_sum, cj=cj)
        bar.empty()
    except Exception as e:  # noqa: BLE001
        bar.empty()
        st.exception(e)

# ----------------------------------------------------------------------------
# 결과
# ----------------------------------------------------------------------------
if "df" in st.session_state:
    df = st.session_state["df"]
    rows = st.session_state["rows"]
    phases = st.session_state["phases"]
    path_info = st.session_state["path_info"]
    summary = st.session_state["summary"]
    calib = st.session_state["calib"]
    th = theme_name()
    lift_mode = st.session_state.get("lift_mode", "single")
    lift_name = st.session_state.get("lift_name", "")
    reps = st.session_state.get("reps") or []
    rep_tbl = st.session_state.get("rep_tbl")
    rep_sum = st.session_state.get("rep_sum") or {}
    cj = st.session_state.get("cj")

    st.divider()
    st.subheader("4단계 · 결과")
    if calib.corrected:
        st.caption(f"보정 근거: {calib.source} → 수직 {calib.px_per_m:.1f} px/m · "
                   f"수평 {calib.ppm_x:.1f} px/m")
        ang = calib.angle_deg or 0.0
        if ang >= 35:
            st.warning(f"원판이 많이 눌려 보입니다 — **추정 촬영 각도 약 {ang:.0f}°**. "
                       "축별 보정을 적용했지만 이 정도로 비스듬하면 오차가 커집니다. "
                       "가능하면 정측면에 가깝게 다시 촬영하세요.")
        elif ang >= 8:
            st.info(f"사선 촬영으로 판단됩니다 — **추정 촬영 각도 약 {ang:.0f}°**. "
                    "원판의 가로/세로 비로 수평 압축을 보정했습니다.")
        else:
            st.caption(f"정측면에 가깝습니다 (추정 각도 약 {ang:.0f}°).")
    else:
        st.caption(f"보정 근거: {calib.source} → {calib.px_per_m:.1f} px/m")

    if lift_name:
        st.caption(f"종목: **{lift_name}**")

    m = st.columns(4)
    if lift_mode == "reps" and rep_sum:
        m[0].metric("반복 횟수", f"{rep_sum['반복 횟수']}회")
        m[1].metric("1회차 평균 속도", f"{rep_sum['1회차 평균 구심성 속도(m/s)']:.2f} m/s")
        m[2].metric("최대 속도 손실", f"{rep_sum['최대 속도 손실(%)']:.0f} %")
        m[3].metric("가동범위 평균", f"{rep_sum['가동범위 평균(cm)']:.0f} cm")
    elif lift_mode == "clean_jerk" and cj and cj.get("ok"):
        m[0].metric("클린 상승", f"{cj['clean']['rom']*100:.1f} cm")
        m[1].metric("클린 최대속도", f"{cj['clean']['v_peak']:.2f} m/s")
        m[2].metric("저크 상승", f"{cj['jerk']['rom']*100:.1f} cm")
        m[3].metric("저크 최대속도", f"{cj['jerk']['v_peak']:.2f} m/s")
    else:
        m[0].metric("최대 높이", f"{summary['최대 높이(상승량, m)']*100:.1f} cm")
        m[1].metric("최대 수직속도", f"{summary['최대 수직속도(m/s)']:.2f} m/s")
        m[2].metric("수평 변위 폭", f"{summary['수평 변위 폭(loop width, m)']*100:.1f} cm")
        m[3].metric("바패스 유형", summary["바패스 유형"])

    if lift_mode == "reps" and not reps:
        st.warning("반복 구간을 찾지 못했습니다. 분석 구간에 세트 전체가 들어 있는지, "
                   "그리고 종목 선택이 맞는지 확인하세요.")
    if lift_mode == "clean_jerk" and cj and not cj.get("ok"):
        st.warning(f"클린과 저크를 나누지 못했습니다 — {cj.get('reason','')} "
                   "단일 리프트로 보고 아래 결과를 읽으세요.")

    g1, g2 = st.columns([1, 1])
    with g1:
        st.plotly_chart(V.fig_bar_path(df, phases, th), **WIDE)
    with g2:
        st.plotly_chart(V.fig_velocity(df, phases, th), **WIDE)
        st.plotly_chart(V.fig_height(df, phases, th), **WIDE)

    st.plotly_chart(V.fig_horizontal(df, phases, th), **WIDE)

    # ── 반복(세트) 분석 ──────────────────────────────────
    if lift_mode == "reps" and reps:
        st.markdown("### 반복별 분석 (VBT)")
        st.dataframe(rep_tbl, hide_index=True, **WIDE)
        rc1, rc2 = st.columns([1, 1])
        with rc1:
            st.plotly_chart(V.fig_rep_velocity(rep_tbl, th), **WIDE)
        with rc2:
            st.plotly_chart(V.fig_rep_rom(rep_tbl, th), **WIDE)
        st.plotly_chart(V.fig_rep_paths(df, reps, th), **WIDE)

    # ── 용상: 클린 / 저크 ────────────────────────────────
    if lift_mode == "clean_jerk" and cj and cj.get("ok"):
        st.markdown("### 클린 / 저크 구간별 지표")
        rowsd = []
        for key, label in (("clean", "클린"), ("jerk", "저크")):
            r = cj[key]
            rowsd.append({"구간": label,
                          "시작(s)": round(r["t_start"], 2),
                          "소요(s)": round(r["duration"], 2),
                          "상승량(cm)": round(r["rom"] * 100, 1),
                          "평균 구심성 속도(m/s)": round(r["v_mean"], 3),
                          "최대 속도(m/s)": round(r["v_peak"], 3)})
        st.dataframe(pd.DataFrame(rowsd), hide_index=True, **WIDE)
        if cj.get("dip"):
            st.caption(f"저크 직전 **딥 깊이 {cj['dip']['depth']*100:.1f} cm**. "
                       "딥이 너무 깊으면 드라이브로 전환하는 데 시간이 걸리고, "
                       "너무 얕으면 다리의 신전력을 충분히 쓰지 못합니다.")
        st.plotly_chart(V.fig_rep_paths(df, [cj["clean"], cj["jerk"]], th), **WIDE)
        st.caption("위 그래프의 1회차 = 클린, 2회차 = 저크입니다.")

    st.markdown("### 자동 해석")
    if lift_mode == "reps" and reps:
        for line in A.interpret_rep_set(rep_sum, reps):
            st.markdown("- " + line)
    else:
        for line in A.interpret(summary, path_info, phases, df):
            st.markdown("- " + line)

    with st.expander("전체 지표 표 (그래프의 표 뷰)"):
        tbl = pd.DataFrame({"지표": list(summary.keys()),
                            "값": [str(v) for v in summary.values()]})
        st.dataframe(tbl, hide_index=True, **WIDE)

    st.markdown("### 영상 위 궤적")
    oc1, oc2 = st.columns([1, 1])
    with oc1:
        idx = st.slider("표시할 프레임", int(df["frame"].iloc[0]), int(df["frame"].iloc[-1]),
                        int(df["frame"].iloc[phases["max_height"]]))
        try:
            st.image(V.overlay_image(video_path, rows, idx), **WIDE)
        except Exception as e:  # noqa: BLE001
            st.warning(f"오버레이 생성 실패: {e}")
    with oc2:
        st.markdown("**내보내기**")
        st.download_button("궤적 데이터 CSV 내려받기",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           "bar_path.csv", "text/csv")
        st.download_button("지표 요약 CSV 내려받기",
                           pd.DataFrame([summary]).to_csv(index=False).encode("utf-8-sig"),
                           "bar_path_summary.csv", "text/csv")
        if rep_tbl is not None and not rep_tbl.empty:
            st.download_button("반복별 지표 CSV 내려받기",
                               rep_tbl.to_csv(index=False).encode("utf-8-sig"),
                               "bar_path_reps.csv", "text/csv")
        size_opt = st.selectbox("분석 영상 해상도",
                                ["원본 그대로 (권장)", "가로 960px로 축소", "가로 720px로 축소"],
                                help="원본 유지가 기본입니다. 영상이 너무 커서 느리면 축소하세요.")
        max_w = {"원본 그대로 (권장)": None, "가로 960px로 축소": 960,
                 "가로 720px로 축소": 720}[size_opt]
        if st.button("🎬 분석 영상 만들기", **WIDE):
            b2 = st.progress(0.0, text="렌더링 준비…")
            out = os.path.join(tempfile.mkdtemp(), "annotated.mp4")
            try:
                _, playable = V.export_annotated_video(
                    video_path, rows, df, out, fps,
                    lambda p, m: b2.progress(min(1.0, p), text=m),
                    max_width=max_w)
                vinfo = T.probe_video(out)
                st.session_state["annotated"] = out
                st.session_state["annotated_playable"] = playable
                st.session_state["annotated_size"] = (vinfo.width, vinfo.height)
            except Exception as e:  # noqa: BLE001
                st.warning(f"영상 생성 실패: {e}")
            b2.empty()

    if st.session_state.get("annotated"):
        st.markdown("### 분석 영상 재생")
        with open(st.session_state["annotated"], "rb") as f:
            vdata = f.read()
        vw, vh = st.session_state.get("annotated_size", (0, 0))
        mb = len(vdata) / 1_000_000

        zc1, zc2 = st.columns([1, 3])
        with zc1:
            zoom = st.selectbox("재생 화면 크기", ["보통", "크게", "아주 크게"], index=1)
        disp_h = {"보통": 480, "크게": 700, "아주 크게": 900}[zoom]

        if st.session_state.get("annotated_playable", True) and mb <= 60:
            html, ih = V.player_html(vdata, fps, th, vw, vh, disp_h)
            embed_html(html, height=ih)
            st.caption(f"원본 해상도 {vw}×{vh} 그대로 표시합니다. "
                       "재생/정지, 0.1x~2x 배속, 한 프레임씩 이동, 반복 재생을 지원합니다.")
        else:
            if mb > 60:
                st.info(f"영상이 커서({mb:.0f} MB) 내장 재생기를 건너뜁니다. "
                        "해상도를 낮춰 다시 만들거나 내려받아 재생하세요.")
            st.video(vdata)
        st.download_button("분석 영상 내려받기", vdata, "bar_path_annotated.mp4", "video/mp4")

    with st.expander("추적 품질 점검"):
        counts = pd.Series([r["method"] for r in rows]).value_counts()
        st.write("프레임별 검출 방법 분포:", counts.to_dict())
        if counts.get("hold", 0) > len(rows) * 0.1:
            st.warning("추적 실패로 위치를 유지한 프레임이 10%를 넘습니다. ROI를 다시 지정하거나 색상 마커 방식을 사용하세요.")
