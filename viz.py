"""viz.py — 궤적 그래프(Plotly)와 영상 오버레이(OpenCV) 생성."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go


# 검증된 팔레트(라이트/다크 각각 별도 스텝)
PALETTE = {
    "light": {
        "surface": "#fcfcfb", "text": "#0b0b0b", "text2": "#52514e",
        "grid": "#e6e5e1", "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19", "text": "#ffffff", "text2": "#c3c2b7",
        "grid": "#3a3a38", "s1": "#3987e5", "s2": "#d95926", "s3": "#199e70",
    },
}

PHASE_LABELS = {
    "lift_off": "리프트 시작",
    "first_pull_peak": "1차 풀 정점",
    "transition": "전환(더블 니 벤드)",
    "second_pull_peak": "2차 풀 정점",
    "max_height": "최고점",
    "catch": "캐치",
}


def _base_layout(c, title: str, height: int = 420) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=15, color=c["text"])),
        paper_bgcolor=c["surface"], plot_bgcolor=c["surface"],
        font=dict(color=c["text2"], size=12),
        margin=dict(l=60, r=30, t=50, b=50),
        height=height, showlegend=False, hovermode="closest",
        xaxis=dict(gridcolor=c["grid"], zerolinecolor=c["grid"], linecolor=c["grid"]),
        yaxis=dict(gridcolor=c["grid"], zerolinecolor=c["grid"], linecolor=c["grid"]),
    )


def fig_bar_path(df: pd.DataFrame, phases: dict, theme: str = "light") -> go.Figure:
    """수평 변위 - 높이 평면의 바 궤적. 역도 분석의 대표 그래프."""
    c = PALETTE[theme]
    x = df["x_m"].to_numpy() * 100.0   # cm
    y = df["y_m"].to_numpy() * 100.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", line=dict(color=c["s1"], width=2),
        name="궤적",
        hovertemplate="수평 %{x:.1f} cm<br>높이 %{y:.1f} cm<extra></extra>",
    ))
    # 시작선(수직 기준선)
    fig.add_vline(x=float(x[phases["lift_off"]]), line=dict(color=c["text2"], width=1, dash="dot"))

    for key in ("lift_off", "max_height", "catch"):
        i = phases.get(key)
        if i is None or i >= len(df):
            continue
        fig.add_trace(go.Scatter(
            x=[x[i]], y=[y[i]], mode="markers+text",
            marker=dict(color=c["s2"], size=10, line=dict(color=c["surface"], width=2)),
            text=[PHASE_LABELS[key]], textposition="middle right",
            textfont=dict(color=c["text"], size=11),
            hovertemplate=f"{PHASE_LABELS[key]}<br>수평 %{{x:.1f}} cm<br>높이 %{{y:.1f}} cm<extra></extra>",
        ))

    lay = _base_layout(c, "바 궤적 (시상면) — 음수 = 몸쪽, 양수 = 앞쪽", 520)
    lay["xaxis"].update(title="수평 변위 (cm)", scaleanchor="y", scaleratio=1)
    lay["yaxis"].update(title="높이 (cm)")
    fig.update_layout(**lay)
    return fig


def fig_velocity(df: pd.DataFrame, phases: dict, theme: str = "light") -> go.Figure:
    """수직 속도-시간 곡선 + 국면 표시."""
    c = PALETTE[theme]
    t = df["t"].to_numpy()
    vy = df["vy"].to_numpy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=vy, mode="lines", line=dict(color=c["s2"], width=2),
        hovertemplate="%{x:.2f} s<br>수직속도 %{y:.2f} m/s<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color=c["text2"], width=1))

    for key in ("lift_off", "first_pull_peak", "transition", "second_pull_peak", "max_height", "catch"):
        i = phases.get(key)
        if i is None or i >= len(df):
            continue
        fig.add_vline(x=float(t[i]), line=dict(color=c["s3"], width=1, dash="dot"))
        fig.add_annotation(x=float(t[i]), y=float(np.nanmax(vy)), yshift=6,
                           text=PHASE_LABELS[key], showarrow=False,
                           textangle=-60, font=dict(size=10, color=c["text"]))

    lay = _base_layout(c, "수직 속도 - 시간 곡선", 440)
    lay["xaxis"].update(title="시간 (s)")
    lay["yaxis"].update(title="수직 속도 (m/s)")
    lay["margin"]["t"] = 90
    fig.update_layout(**lay)
    return fig


def fig_height(df: pd.DataFrame, phases: dict, theme: str = "light") -> go.Figure:
    c = PALETTE[theme]
    t = df["t"].to_numpy()
    y = df["y_m"].to_numpy() * 100.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=y, mode="lines", line=dict(color=c["s1"], width=2),
        hovertemplate="%{x:.2f} s<br>높이 %{y:.1f} cm<extra></extra>",
    ))
    i = phases.get("max_height")
    if i is not None and i < len(df):
        fig.add_trace(go.Scatter(
            x=[t[i]], y=[y[i]], mode="markers+text",
            marker=dict(color=c["s2"], size=10, line=dict(color=c["surface"], width=2)),
            text=[f"최고점 {y[i]:.1f} cm"], textposition="top center",
            textfont=dict(color=c["text"], size=11), hoverinfo="skip",
        ))
    lay = _base_layout(c, "높이 - 시간 곡선", 380)
    lay["xaxis"].update(title="시간 (s)")
    lay["yaxis"].update(title="높이 (cm, 시작점 기준)")
    fig.update_layout(**lay)
    return fig


def fig_horizontal(df: pd.DataFrame, phases: dict, theme: str = "light") -> go.Figure:
    c = PALETTE[theme]
    t = df["t"].to_numpy()
    x = df["x_m"].to_numpy() * 100.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=x, mode="lines", line=dict(color=c["s3"], width=2),
        hovertemplate="%{x:.2f} s<br>수평 %{y:.1f} cm<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color=c["text2"], width=1, dash="dot"))
    lay = _base_layout(c, "수평 변위 - 시간 곡선 (음수 = 몸쪽)", 380)
    lay["xaxis"].update(title="시간 (s)")
    lay["yaxis"].update(title="수평 변위 (cm)")
    fig.update_layout(**lay)
    return fig


# ----------------------------------------------------------------------------
# 영상 오버레이
# ----------------------------------------------------------------------------
def _bgr(hexstr: str) -> tuple[int, int, int]:
    h = hexstr.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _scale_of(frame) -> tuple[int, int, float]:
    """해상도에 맞춘 (선 두께, 마커 반지름, 글자 크기)."""
    w = frame.shape[1]
    return (max(2, int(round(w / 420))),
            max(5, int(round(w / 100))),
            max(0.6, w / 1100.0))


def draw_trail(frame, rows: list[dict], upto: int, trail: int = 0, radius: int = 0):
    """프레임 위에 궤적 선과 현재 위치를 그린다."""
    th, rr, _ = _scale_of(frame)
    radius = radius or rr
    pts = [(int(r["x_px"]), int(r["y_px"])) for r in rows[:upto + 1]]
    if trail > 0:
        pts = pts[-trail:]
    if len(pts) >= 2:
        cv2.polylines(frame, [np.array(pts, np.int32)], False, _bgr("#eb6834"), th, cv2.LINE_AA)
    if pts:
        cv2.circle(frame, pts[-1], radius, _bgr("#2a78d6"), th, cv2.LINE_AA)
        cv2.circle(frame, pts[-1], max(2, th), _bgr("#2a78d6"), -1, cv2.LINE_AA)
    return frame


def overlay_image(video_path: str, rows: list[dict], frame_index: Optional[int] = None) -> np.ndarray:
    """전체 궤적이 그려진 정지 이미지(RGB) 한 장."""
    idx = frame_index if frame_index is not None else rows[len(rows) // 2]["frame"]
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError("오버레이용 프레임을 읽을 수 없습니다.")
    lw, rr, _ = _scale_of(frame)
    # 시작선
    x0 = int(rows[0]["x_px"])
    cv2.line(frame, (x0, 0), (x0, frame.shape[0]), _bgr("#1baf7a"), max(1, lw // 2), cv2.LINE_AA)
    # 전체 궤적
    pts = [(int(r["x_px"]), int(r["y_px"])) for r in rows]
    if len(pts) >= 2:
        cv2.polylines(frame, [np.array(pts, np.int32)], False, _bgr("#eb6834"), lw, cv2.LINE_AA)
    # 지금 보고 있는 프레임의 위치를 표시
    here = min(range(len(rows)), key=lambda k: abs(rows[k]["frame"] - int(idx)))
    cv2.circle(frame, pts[here], rr, _bgr("#2a78d6"), lw, cv2.LINE_AA)
    cv2.circle(frame, pts[here], max(2, lw), _bgr("#2a78d6"), -1, cv2.LINE_AA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _open_writer(out_path: str, fps: float, size: tuple[int, int]):
    """
    브라우저에서 바로 재생되도록 H.264로 저장한다.
    imageio-ffmpeg 가 있으면 그것을 쓰고, 없으면 OpenCV 코덱으로 대체한다.
    반환: (write_fn(bgr_frame), close_fn, 브라우저 재생 가능 여부)
    """
    try:
        import imageio.v2 as imageio  # imageio-ffmpeg 필요
        w = imageio.get_writer(out_path, fps=float(fps), codec="libx264",
                               quality=7, macro_block_size=None,
                               ffmpeg_params=["-pix_fmt", "yuv420p"])
        return (lambda f: w.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)),
                w.close, True)
    except Exception:
        pass

    for fourcc in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if vw.isOpened():
            return vw.write, vw.release, (fourcc == "avc1")
        vw.release()
    raise RuntimeError("영상 저장용 코덱을 찾을 수 없습니다. imageio-ffmpeg 를 설치하세요.")


def transcode_preview(src: str, dst: str, max_width: int = 720,
                      progress=None) -> tuple[bool, int]:
    """
    원본 영상을 브라우저가 재생할 수 있는 H.264 로 다시 인코딩한다.

    휴대폰·캡처 프로그램이 만든 mp4 는 코덱이 제각각이라(mpeg4, HEVC 등)
    브라우저에서 까맣게만 보이는 경우가 많다. 프레임은 하나도 건너뛰지 않으므로
    재생기에 표시되는 프레임 번호가 원본과 정확히 일치한다.

    반환: (성공 여부, 기록한 프레임 수)
    """
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return False, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if w <= 0 or h <= 0:
        cap.release()
        return False, 0

    ow, oh = w, h
    if max_width and w > max_width:
        ow = int(max_width)
        oh = int(round(h * ow / w / 2) * 2)

    try:
        write, close, playable = _open_writer(dst, fps, (ow, oh))
    except Exception:
        cap.release()
        return False, 0

    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (ow, oh) != (w, h):
                frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
            write(frame)
            n += 1
            if progress and total and n % 30 == 0:
                progress(min(1.0, n / total), f"재생용 변환 중… {n}/{total}")
    finally:
        cap.release()
        close()
    return (playable and n > 0), n


def export_annotated_video(video_path: str, rows: list[dict], df: pd.DataFrame,
                           out_path: str, fps: float, progress=None,
                           max_width: Optional[int] = None,
                           only_span: bool = True) -> tuple[str, bool]:
    """궤적·속도 표시가 얹힌 분석 영상을 저장한다. (경로, 브라우저재생가능) 반환.

    max_width : 이 폭보다 크면 축소해서 저장(파일 크기·재생 부담 감소). None이면 원본 크기.
    only_span : True면 추적된 구간만 잘라서 저장.
    """
    by_frame = {r["frame"]: i for i, r in enumerate(rows)}
    f_lo, f_hi = rows[0]["frame"], rows[-1]["frame"]
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ow, oh = w, h
    if max_width and w > max_width:
        ow = int(max_width)
        oh = int(round(h * ow / w / 2) * 2)
    write, close, playable = _open_writer(out_path, fps, (ow, oh))

    idx, total = 0, len(rows)
    x0 = int(rows[0]["x_px"])
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in by_frame:
                i = by_frame[idx]
                lw, _, fs = _scale_of(frame)
                cv2.line(frame, (x0, 0), (x0, h), _bgr("#1baf7a"), max(1, lw // 2), cv2.LINE_AA)
                draw_trail(frame, rows, i)
                if i < len(df):
                    txt = f"h={df['y_m'].iloc[i]*100:6.1f}cm  vy={df['vy'].iloc[i]:5.2f}m/s"
                    org = (int(12 * fs / 0.7), int(34 * fs / 0.7))
                    cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs,
                                (0, 0, 0), max(3, lw * 2), cv2.LINE_AA)
                    cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs,
                                (255, 255, 255), max(1, lw // 2), cv2.LINE_AA)
                if progress and total and i % 10 == 0:
                    progress(min(1.0, i / total), f"영상 렌더링… {i}/{total}")
            if not only_span or (f_lo <= idx <= f_hi):
                if (ow, oh) != (w, h):
                    frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                write(frame)
            idx += 1
            if only_span and idx > f_hi:
                break
    finally:
        cap.release()
        close()
    if progress:
        progress(1.0, "영상 저장 완료")
    return out_path, playable


# ----------------------------------------------------------------------------
# 분석 영상 재생기 (재생 / 정지 / 속도 / 프레임 이동)
# ----------------------------------------------------------------------------
def player_html(video_bytes: bytes, fps: float, theme: str = "light",
                vid_w: int = 0, vid_h: int = 0, disp_h: int = 560,
                span: Optional[tuple[float, float]] = None) -> tuple[str, int]:
    """
    base64로 영상을 삽입한 자체 재생기 HTML을 만든다.
    영상 원본 비율 그대로 표시하므로 세로 영상에도 검은 여백이 생기지 않는다.
    반환: (HTML, 필요한 iframe 높이)
    """
    import base64

    c = PALETTE[theme]
    b64 = base64.b64encode(video_bytes).decode("ascii")

    # 원본 비율을 유지한 표시 크기 계산
    if vid_w > 0 and vid_h > 0:
        dh = int(disp_h)
        dw = int(round(vid_w * dh / vid_h))
        if dw > 940:                     # 가로 영상이 너무 넓으면 폭 기준으로 맞춘다
            dw = 940
            dh = int(round(vid_h * dw / vid_w))
        size_css = f"width:{dw}px; height:{dh}px;"
    else:
        dh, dw = int(disp_h), 0
        size_css = f"max-height:{dh}px; max-width:100%; width:auto; height:auto;"

    if span is not None:
        span_js = "[%.6f, %.6f]" % (max(0.0, span[0]), min(1.0, span[1]))
    else:
        span_js = "null"

    html = f"""
<style>
  .bp-wrap {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
              color: {c['text']}; background: {c['surface']};
              padding: 8px; border-radius: 10px; }}
  .bp-stage {{ display: flex; justify-content: center; }}
  .bp-wrap video {{ {size_css} background: #000; border-radius: 8px;
                    display: block; object-fit: contain; }}
  .bp-ctl {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
             margin-top: 8px; }}
  .bp-ctl button {{ font-size: 13px; padding: 6px 11px; cursor: pointer;
                    border: 1px solid {c['grid']}; background: {c['surface']};
                    color: {c['text']}; border-radius: 7px; line-height: 1.2; }}
  .bp-ctl button:hover {{ border-color: {c['s1']}; color: {c['s1']}; }}
  .bp-ctl button.bp-play {{ background: {c['s1']}; border-color: {c['s1']};
                            color: #fff; min-width: 118px; height: 76px;
                            font-size: 17px; font-weight: 700; }}
  .bp-stack {{ display: flex; flex-direction: column; gap: 4px; }}
  .bp-stack button {{ height: 36px; min-width: 104px; font-size: 13px; }}
  .bp-ctl select {{ font-size: 13px; padding: 5px 8px; border-radius: 7px;
                    border: 1px solid {c['grid']}; background: {c['surface']};
                    color: {c['text']}; }}
  .bp-time {{ font-variant-numeric: tabular-nums; font-size: 15px; font-weight: 700;
              color: {c['text']}; margin-left: auto; padding: 10px 14px;
              border: 1px solid {c['grid']}; border-radius: 8px;
              background: {c['surface']}; text-align: right; line-height: 1.35; }}
  .bp-time small {{ display: block; font-size: 11px; font-weight: 500;
                    color: {c['text2']}; }}
  .bp-bar {{ position: relative; margin-top: 22px; }}
  .bp-seek {{ width: 100%; accent-color: {c['s1']}; position: relative; z-index: 2; }}
  .bp-span {{ position: absolute; top: 7px; height: 8px; border-radius: 4px;
              background: rgba(235,104,52,0.35); pointer-events: none; z-index: 1; }}
  .bp-mark {{ position: absolute; top: -16px; transform: translateX(-50%);
              pointer-events: none; z-index: 3; text-align: center; }}
  .bp-mark span {{ font-size: 10px; font-weight: 700; color: {c['s2']};
                   background: {c['surface']}; padding: 0 3px; border-radius: 3px; }}
  .bp-mark::after {{ content: ""; display: block; width: 2px; height: 20px;
                     margin: 0 auto; background: {c['s2']}; }}
  .bp-lab {{ font-size: 12px; color: {c['text2']}; }}
</style>
<div class="bp-wrap">
  <div class="bp-stage">
    <video id="bpv" src="data:video/mp4;base64,{b64}" playsinline preload="metadata"></video>
  </div>
  <div class="bp-bar">
    <div class="bp-span" id="bpspan"></div>
    <div class="bp-mark" id="bpmks"><span>시작</span></div>
    <div class="bp-mark" id="bpmke"><span>끝</span></div>
    <input class="bp-seek" id="bpseek" type="range" min="0" max="1000" value="0" step="1">
  </div>
  <div class="bp-ctl">
    <button class="bp-play" id="bpplay">▶ 재생</button>
    <div class="bp-stack">
      <button id="bpnext" title="다음 프레임">프레임 ▶</button>
      <button id="bpprev" title="이전 프레임">◀ 프레임</button>
    </div>
    <div class="bp-stack">
      <button id="bpfwd" title="1초 앞으로">1초 ▶▶</button>
      <button id="bpback" title="1초 뒤로">◀◀ 1초</button>
    </div>
    <div class="bp-stack">
      <button id="bpstart" title="처음으로">⏮ 처음</button>
      <button id="bpend" title="끝으로">끝 ⏭</button>
    </div>
    <span class="bp-lab">속도</span>
    <select id="bprate">
      <option value="0.1">0.1x</option>
      <option value="0.25">0.25x</option>
      <option value="0.5">0.5x</option>
      <option value="1" selected>1x</option>
      <option value="1.5">1.5x</option>
      <option value="2">2x</option>
    </select>
    <label class="bp-lab"><input type="checkbox" id="bploop" checked> 반복</label>
    <span class="bp-time" id="bptime">0 프레임<small>0.00 s</small></span>
  </div>
</div>
<script>
(function() {{
  const FPS = {float(fps)};
  const v = document.getElementById('bpv');
  const play = document.getElementById('bpplay');
  const seek = document.getElementById('bpseek');
  const time = document.getElementById('bptime');
  const rate = document.getElementById('bprate');
  const loop = document.getElementById('bploop');
  let dragging = false;

  function label() {{
    const t = v.currentTime || 0;
    time.innerHTML = Math.round(t * FPS) + ' 프레임<small>' + t.toFixed(2) + ' s</small>';
  }}
  function step(n) {{ v.pause(); v.currentTime = Math.max(0,
      Math.min((v.duration || 0) - 0.001, (v.currentTime || 0) + n / FPS)); }}

  play.onclick = () => {{ if (v.paused) {{ v.play(); }} else {{ v.pause(); }} }};
  v.onplay  = () => {{ play.textContent = '⏸ 정지'; }};
  v.onpause = () => {{ play.textContent = '▶ 재생'; }};
  document.getElementById('bpstart').onclick = () => {{ v.currentTime = 0; label(); }};
  document.getElementById('bpend').onclick = () => {{ v.pause();
    v.currentTime = Math.max(0, (v.duration || 0) - 0.001); label(); }};
  document.getElementById('bpprev').onclick = () => step(-1);
  document.getElementById('bpnext').onclick = () => step(1);
  document.getElementById('bpback').onclick = () => step(-FPS);
  document.getElementById('bpfwd').onclick = () => step(FPS);
  rate.onchange = () => {{ v.playbackRate = parseFloat(rate.value); }};
  loop.onchange = () => {{ v.loop = loop.checked; }};
  v.loop = true;

  v.ontimeupdate = () => {{
    if (!dragging && v.duration) seek.value = String(1000 * v.currentTime / v.duration);
    label();
  }};
  seek.oninput = () => {{ dragging = true;
    if (v.duration) {{ v.currentTime = v.duration * seek.value / 1000; label(); }} }};
  seek.onchange = () => {{ dragging = false; }};
  // 분석 구간을 재생바 위에 겹쳐 표시한다
  const SPAN = {span_js};
  function drawSpan() {{
    const band = document.getElementById('bpspan');
    const ms = document.getElementById('bpmks');
    const me = document.getElementById('bpmke');
    if (!SPAN) {{ band.style.display = 'none'; ms.style.display = 'none';
                  me.style.display = 'none'; return; }}
    const a = Math.max(0, Math.min(1, SPAN[0])), b = Math.max(0, Math.min(1, SPAN[1]));
    band.style.left = (a * 100) + '%';
    band.style.width = Math.max(0, (b - a) * 100) + '%';
    ms.style.left = (a * 100) + '%';
    me.style.left = (b * 100) + '%';
  }}
  drawSpan();

  v.onloadedmetadata = () => {{
    // 첫 프레임을 그려 두지 않으면 재생 전까지 검은 화면만 보인다
    try {{ v.currentTime = 0.001; }} catch (e) {{}}
    label();
  }};
  v.onerror = () => {{
    time.innerHTML = '재생 불가<small>코덱 문제</small>';
  }};
}})();
</script>
"""
    return html, dh + 145


# ----------------------------------------------------------------------------
# 반복(세트) 분석 그래프
# ----------------------------------------------------------------------------
_RAMP = {  # 회차는 순서가 있는 값이므로 한 가지 색의 밝기 단계로 표현한다
    "light": ("#bcd8f6", "#143e72"),
    "dark":  ("#1c4a86", "#a9cdf4"),
}


def _lerp_hex(c1: str, c2: str, t: float) -> str:
    a = [int(c1.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(c2.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#%02x%02x%02x" % tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def ramp_colors(n: int, theme: str = "light") -> list[str]:
    lo, hi = _RAMP[theme]
    if n <= 1:
        return [hi]
    return [_lerp_hex(lo, hi, i / (n - 1)) for i in range(n)]


def fig_rep_velocity(tbl: pd.DataFrame, theme: str = "light") -> go.Figure:
    """회차별 평균 구심성 속도. 1회차 대비 -20% 선을 기준으로 함께 그린다."""
    c = PALETTE[theme]
    reps = tbl["회차"].to_numpy()
    v = tbl["평균 구심성 속도(m/s)"].to_numpy()
    loss = tbl["속도 손실(%)"].to_numpy()
    colors = ramp_colors(len(reps), theme)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=reps, y=v, marker=dict(color=colors, line=dict(color=c["surface"], width=2)),
        text=[f"{val:.2f}" for val in v], textposition="outside",
        textfont=dict(color=c["text"], size=11),
        customdata=loss,
        hovertemplate="%{x}회차<br>평균 구심성 속도 %{y:.3f} m/s"
                      "<br>1회차 대비 %{customdata:.1f}% 손실<extra></extra>",
    ))
    if len(v):
        fig.add_hline(y=float(v[0]) * 0.8, line=dict(color=c["s2"], width=2, dash="dash"),
                      annotation_text="1회차 대비 −20%",
                      annotation_font=dict(color=c["s2"], size=11),
                      annotation_position="right")
    lay = _base_layout(c, "회차별 평균 구심성 속도", 400)
    lay["xaxis"].update(title="회차", dtick=1)
    lay["yaxis"].update(title="평균 구심성 속도 (m/s)", rangemode="tozero")
    lay["margin"]["r"] = 110
    fig.update_layout(**lay)
    return fig


def fig_rep_rom(tbl: pd.DataFrame, theme: str = "light") -> go.Figure:
    """회차별 가동범위. 뒤로 갈수록 얕아지는지 한눈에 본다."""
    c = PALETTE[theme]
    reps = tbl["회차"].to_numpy()
    rom = tbl["가동범위(cm)"].to_numpy()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=reps, y=rom, marker=dict(color=ramp_colors(len(reps), theme),
                                   line=dict(color=c["surface"], width=2)),
        text=[f"{val:.0f}" for val in rom], textposition="outside",
        textfont=dict(color=c["text"], size=11),
        hovertemplate="%{x}회차<br>가동범위 %{y:.1f} cm<extra></extra>",
    ))
    lay = _base_layout(c, "회차별 가동범위", 360)
    lay["xaxis"].update(title="회차", dtick=1)
    lay["yaxis"].update(title="가동범위 (cm)", rangemode="tozero")
    fig.update_layout(**lay)
    return fig


def fig_rep_paths(df: pd.DataFrame, reps: list[dict], theme: str = "light") -> go.Figure:
    """회차별 바 궤적을 겹쳐 그린다. 색이 진할수록 뒤 회차."""
    c = PALETTE[theme]
    colors = ramp_colors(len(reps), theme)
    fig = go.Figure()
    for k, (r, col) in enumerate(zip(reps, colors), start=1):
        seg = df.iloc[r["start"]:r["end"] + 1]
        x = (seg["x_m"].to_numpy() - seg["x_m"].to_numpy()[0]) * 100
        y = (seg["y_m"].to_numpy() - seg["y_m"].to_numpy()[0]) * 100
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=f"{k}회차",
            line=dict(color=col, width=2),
            hovertemplate=f"{k}회차<br>수평 %{{x:.1f}} cm<br>높이 %{{y:.1f}} cm<extra></extra>",
        ))
    lay = _base_layout(c, "회차별 바 궤적 (각 회차 시작점을 원점으로)", 520)
    lay["xaxis"].update(title="수평 변위 (cm)", scaleanchor="y", scaleratio=1)
    lay["yaxis"].update(title="상승 높이 (cm)")
    lay["showlegend"] = True
    lay["legend"] = dict(font=dict(color=c["text2"], size=11),
                         bgcolor="rgba(0,0,0,0)", orientation="v",
                         x=1.02, y=1, xanchor="left")
    lay["margin"]["r"] = 90
    fig.update_layout(**lay)
    return fig
