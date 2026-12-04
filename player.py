"""분석 구간 설정용 영상 재생기 (Streamlit 양방향 컴포넌트).

재생바 안의 **시작·끝 손잡이를 직접 끌어서** 분석 구간을 정할 수 있게 한다.
Streamlit 1.68+ 의 ``st.components.v2`` 가 있으면 이 컴포넌트를 쓰고,
없으면 app.py 가 viz.player_html() 기반의 단방향 재생기로 되돌아간다.
"""
from __future__ import annotations

from typing import Optional, Tuple

_HTML = """
<div class="bp" data-bp>
  <div class="bp-stage"><video class="bp-v" playsinline preload="auto"></video></div>

  <div class="bp-barwrap">
    <div class="bp-bar">
      <div class="bp-track"></div>
      <div class="bp-played"></div>
      <div class="bp-span"></div>
      <div class="bp-head"></div>
      <div class="bp-h bp-hs" data-h="s" title="분석 시작 — 끌어서 옮기세요"><b>▶</b></div>
      <div class="bp-h bp-he" data-h="e" title="분석 끝 — 끌어서 옮기세요"><b>■</b></div>
    </div>
    <div class="bp-ticks"><span class="bp-t0">0</span><span class="bp-t1"></span></div>
  </div>

  <div class="bp-row">
    <button class="bp-play" type="button">▶ 재생</button>
    <div class="bp-grid">
      <button type="button" data-step="first" title="처음으로">⏮</button>
      <button type="button" data-step="-sec" title="1초 뒤로">◀◀</button>
      <button type="button" data-step="-1" title="1프레임 뒤로">◀</button>
      <button type="button" data-step="1" title="1프레임 앞으로">▶</button>
      <button type="button" data-step="sec" title="1초 앞으로">▶▶</button>
      <button type="button" data-step="last" title="끝으로">⏭</button>
    </div>
    <div class="bp-mid">
      <div class="bp-read"><span class="bp-f">0</span><small> 프레임 · <span class="bp-s">0.00</span>s</small></div>
      <label class="bp-rate">배속
        <select class="bp-sel">
          <option value="0.1">0.1x</option><option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option><option value="1" selected>1x</option>
          <option value="1.5">1.5x</option><option value="2">2x</option>
        </select>
      </label>
    </div>
    <div class="bp-set">
      <button type="button" class="bp-mk" data-set="s">▶ 여기를 분석 <b>시작</b>으로</button>
      <button type="button" class="bp-mk" data-set="e">■ 여기를 분석 <b>끝</b>으로</button>
      <div class="bp-span-read">구간 <b class="bp-sv">0 ~ 0</b> <small class="bp-dv"></small></div>
    </div>
  </div>
</div>
"""

_CSS = """
:host { display:block; }
.bp { font-family: "Source Sans Pro", -apple-system, system-ui, sans-serif;
      color: var(--fg); background: var(--bg2); border:1px solid var(--bd);
      border-radius:14px; padding:12px; box-sizing:border-box; }
.bp-stage { display:flex; justify-content:center; align-items:center;
            background:var(--bg); border:1px solid var(--bd);
            border-radius:10px; overflow:hidden; }
.bp-v { display:block; max-width:100%; width:auto; height:auto;
        max-height:var(--bp-maxh, 420px); background:#000; }

.bp-barwrap { margin:12px 2px 2px; }
.bp-bar { position:relative; height:30px; cursor:pointer; touch-action:none; }
.bp-track, .bp-span, .bp-played { position:absolute; top:11px; height:8px; border-radius:4px; }
.bp-track { left:0; right:0; background: var(--bd); }
.bp-span  { background: rgba(235,104,52,.45); border-top:2px solid var(--acc);
            border-bottom:2px solid var(--acc); box-sizing:border-box; }
.bp-played{ left:0; width:0; top:14px; height:2px; background: var(--acc2); }
.bp-head { position:absolute; top:5px; width:3px; height:20px; margin-left:-1.5px;
           background: var(--fg); border-radius:2px; pointer-events:none; }
.bp-h { position:absolute; top:0; width:22px; height:30px; margin-left:-11px;
        display:flex; align-items:center; justify-content:center; cursor:grab;
        touch-action:none; user-select:none; }
.bp-h b { display:block; width:18px; height:18px; line-height:18px; text-align:center;
          font-size:9px; border-radius:50%; background: var(--acc); color:#fff;
          box-shadow:0 1px 4px rgba(0,0,0,.35); }
.bp-h.drag { cursor:grabbing; }
.bp-h.drag b { transform:scale(1.25); }
.bp-ticks { display:flex; justify-content:space-between; font-size:11px;
            color: var(--mut); margin-top:-2px; }

.bp-row { display:flex; gap:12px; align-items:stretch; margin-top:10px; flex-wrap:wrap; }
.bp button { font-family:inherit; color:var(--fg); background:var(--bg);
             border:1px solid var(--bd); border-radius:9px; cursor:pointer; }
.bp button:hover { border-color: var(--acc); color: var(--acc); }
.bp-play { min-width:124px; font-size:17px; font-weight:700; }
.bp-grid { display:grid; grid-template-columns:repeat(3,44px); grid-auto-rows:1fr; gap:4px; }
.bp-grid button { font-size:13px; }
.bp-mid { display:flex; flex-direction:column; justify-content:center; gap:4px; min-width:150px; }
.bp-read { font-size:24px; font-weight:800; font-variant-numeric:tabular-nums; line-height:1.1; }
.bp-read small { font-size:12px; font-weight:500; color:var(--mut); }
.bp-rate { font-size:12px; color:var(--mut); }
.bp-sel { font-family:inherit; font-size:12px; color:var(--fg); background:var(--bg);
          border:1px solid var(--bd); border-radius:6px; padding:1px 4px; }
.bp-set { display:flex; flex-direction:column; gap:4px; flex:1 1 230px; min-width:200px; }
.bp-set button { padding:7px 10px; font-size:13px; text-align:left; }
.bp-span-read { font-size:12px; color:var(--mut); font-variant-numeric:tabular-nums; }
.bp-span-read b { color:var(--acc); }

/* ── 휴대폰 ─────────────────────────────────────────── */
@media (max-width: 680px) {
  .bp { padding:8px; border-radius:12px; }
  .bp { --bp-maxh:40vh !important; }
  .bp-bar { height:40px; }
  .bp-track, .bp-span { top:16px; }
  .bp-played { top:19px; }
  .bp-head { top:9px; height:24px; }
  .bp-h { width:36px; height:40px; margin-left:-18px; }
  .bp-h b { width:28px; height:28px; line-height:28px; font-size:12px; }
  .bp-row { flex-direction:column; gap:8px; }
  .bp-play { flex:0 0 auto; width:100%; min-height:54px; font-size:18px; }
  .bp-grid { flex:0 0 auto; grid-template-columns:repeat(6,1fr); width:100%; }
  .bp-grid button { min-height:46px; font-size:15px; }
  .bp-mid { flex:0 0 auto; flex-direction:row; align-items:center;
            justify-content:space-between; gap:10px; min-width:0; }
  .bp-read { font-size:22px; }
  .bp-set { flex:0 0 auto; width:100%; }
  .bp-set button { min-height:46px; text-align:center; font-size:14px; }
  .bp-span-read { text-align:center; }
}
"""

_JS = r"""
export default function ({ data, key, parentElement, setStateValue }) {
  const d = data || {};
  const root = parentElement.querySelector('[data-bp]');
  if (!root) return;

  const q = (s) => root.querySelector(s);
  const v = q('.bp-v'), bar = q('.bp-bar'), band = q('.bp-span'), played = q('.bp-played'),
        head = q('.bp-head'), hs = q('.bp-hs'), he = q('.bp-he'),
        fRead = q('.bp-f'), sRead = q('.bp-s'), spanRead = q('.bp-sv'), durRead = q('.bp-dv'),
        playBtn = q('.bp-play'), sel = q('.bp-sel'), t1 = q('.bp-t1');

  const fps = Math.max(1e-6, +d.fps || 30), N = Math.max(1, +d.n || 1), LAST = N - 1;
  const sec = Math.max(1, Math.round(fps));

  // 리런(=JS 재실행) 사이에 재생 위치를 잃지 않도록 전역에 보관한다.
  const G = (window.__barpath = window.__barpath || {});
  const S = (G[key] = G[key] || { t: null, rate: 1, drag: null });
  if (S.abort) S.abort.abort();
  S.abort = new AbortController();
  const sig = { signal: S.abort.signal };

  let span = [Math.min(+d.span?.[0] || 0, LAST), Math.min(+d.span?.[1] || LAST, LAST)];
  let cursor = Math.min(Math.max(+d.cursor || 0, 0), LAST);

  // Streamlit Community Cloud 는 앱을 /~/+/ 아래에서 서비스한다.
  // '/media/...' 를 그대로 쓰면 404 가 나므로 문서 기준 경로로 바꿔 준다.
  const raw = String(d.src || '');
  const src = raw.startsWith('/') ? new URL(raw.slice(1), document.baseURI).href : raw;
  if (v.dataset.src !== src) { v.dataset.src = src; v.src = src; S.t = null; }
  if (d.disp) {
    // 가로·세로 어느 쪽도 넘치지 않게 최대치만 준다. 비율은 브라우저가 지킨다.
    // 변수로 넘겨야 휴대폰용 CSS 가 이 값을 덮어쓸 수 있다.
    root.style.setProperty('--bp-maxh', d.disp + 'px');
  }
  v.playbackRate = S.rate || 1;
  if (sel) sel.value = String(S.rate || 1);
  if (t1) t1.textContent = LAST + ' 프레임 · ' + (LAST / fps).toFixed(2) + 's';

  const frameOf = (t) => Math.min(LAST, Math.max(0, Math.round(t * fps)));
  const timeOf = (f) => Math.min((LAST + 0.5) / fps, (f + 0.25) / fps);
  const pct = (f) => (LAST ? (f / LAST) * 100 : 0);

  function paint() {
    const f = frameOf(v.currentTime || 0);
    fRead.textContent = f; sRead.textContent = (f / fps).toFixed(2);
    head.style.left = pct(f) + '%'; played.style.width = pct(f) + '%';
    band.style.left = pct(span[0]) + '%';
    band.style.width = Math.max(0, pct(span[1]) - pct(span[0])) + '%';
    hs.style.left = pct(span[0]) + '%'; he.style.left = pct(span[1]) + '%';
    spanRead.textContent = span[0] + ' ~ ' + span[1];
    durRead.textContent = '(' + ((span[1] - span[0] + 1) / fps).toFixed(2) + '초)';
    playBtn.textContent = v.paused ? '▶ 재생' : '⏸ 정지';
  }

  function seek(f, push) {
    f = Math.min(LAST, Math.max(0, f));
    v.currentTime = timeOf(f); S.t = v.currentTime; paint();
    if (push !== false) pushCursor(f);
  }

  let cTimer = null, lastSentC = cursor, lastSentS = span.join(',');
  function pushCursor(f) {
    clearTimeout(cTimer);
    cTimer = setTimeout(() => {
      if (f !== lastSentC) { lastSentC = f; setStateValue('cursor', f); }
    }, 420);
  }
  function pushSpan() {
    const j = span.join(',');
    if (j !== lastSentS) { lastSentS = j; setStateValue('span', [span[0], span[1]]); }
  }

  // ── 재생 / 프레임 이동 ─────────────────────────────
  playBtn.addEventListener('click', () => {
    if (v.paused) { v.play().catch(() => {}); } else { v.pause(); }
  }, sig);
  v.addEventListener('pause', () => { paint(); pushCursor(frameOf(v.currentTime)); }, sig);
  v.addEventListener('play', paint, sig);
  v.addEventListener('timeupdate', () => { S.t = v.currentTime; paint(); }, sig);
  v.addEventListener('loadedmetadata', () => {
    v.currentTime = S.t != null ? S.t : timeOf(cursor); paint();
  }, sig);
  if (sel) sel.addEventListener('change', () => {
    S.rate = +sel.value || 1; v.playbackRate = S.rate;
  }, sig);

  root.querySelectorAll('[data-step]').forEach((b) => b.addEventListener('click', () => {
    const k = b.dataset.step, f = frameOf(v.currentTime);
    v.pause();
    if (k === 'first') seek(0);
    else if (k === 'last') seek(LAST);
    else if (k === 'sec') seek(f + sec);
    else if (k === '-sec') seek(f - sec);
    else seek(f + (+k));
  }, sig));

  root.querySelectorAll('[data-set]').forEach((b) => b.addEventListener('click', () => {
    const f = frameOf(v.currentTime);
    if (b.dataset.set === 's') span = [f, Math.max(f + 5, span[1])];
    else span = [Math.min(span[0], Math.max(0, f - 5)), f];
    span = [Math.max(0, span[0]), Math.min(LAST, span[1])];
    paint(); pushSpan();
  }, sig));

  // ── 재생바: 클릭 탐색 + 손잡이 드래그 ──────────────
  const frameAt = (clientX) => {
    const r = bar.getBoundingClientRect();
    const x = Math.min(Math.max(clientX - r.left, 0), r.width);
    return Math.round((x / Math.max(1, r.width)) * LAST);
  };

  function startDrag(which) {
    return (ev) => {
      ev.preventDefault(); ev.stopPropagation();
      const node = which === 's' ? hs : he;
      node.classList.add('drag');
      const move = (e) => {
        const f = frameAt(e.clientX);
        if (which === 's') span[0] = Math.min(f, span[1] - 1);
        else span[1] = Math.max(f, span[0] + 1);
        span = [Math.max(0, span[0]), Math.min(LAST, span[1])];
        v.pause(); v.currentTime = timeOf(which === 's' ? span[0] : span[1]);
        paint();
      };
      const up = () => {
        node.classList.remove('drag');
        window.removeEventListener('pointermove', move);
        window.removeEventListener('pointerup', up);
        pushSpan(); pushCursor(frameOf(v.currentTime));
      };
      window.addEventListener('pointermove', move, sig);
      window.addEventListener('pointerup', up, sig);
    };
  }
  hs.addEventListener('pointerdown', startDrag('s'), sig);
  he.addEventListener('pointerdown', startDrag('e'), sig);

  bar.addEventListener('pointerdown', (ev) => {
    if (ev.target.closest('.bp-h')) return;
    v.pause(); seek(frameAt(ev.clientX));
    const move = (e) => { seek(frameAt(e.clientX), false); };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      pushCursor(frameOf(v.currentTime));
    };
    window.addEventListener('pointermove', move, sig);
    window.addEventListener('pointerup', up, sig);
  }, sig);

  if (v.readyState >= 1) { v.currentTime = S.t != null ? S.t : timeOf(cursor); }
  paint();
  return () => { S.abort && S.abort.abort(); };
}
"""


def theme_vars(dark: bool) -> str:
    if dark:
        return (":host{--fg:#e6e6e6;--mut:#9aa0a6;--bg:#1b1f24;--bg2:#121619;"
                "--bd:#39414a;--acc:#eb6834;--acc2:#5aa2f0;}")
    return (":host{--fg:#1f2328;--mut:#6b7280;--bg:#ffffff;--bg2:#f6f7f9;"
            "--bd:#d7dbe0;--acc:#eb6834;--acc2:#2a78d6;}")


def available() -> bool:
    try:
        import streamlit as st
        return hasattr(st, "components") and hasattr(st.components, "v2")
    except Exception:
        return False


_RENDERER = {}


def _renderer(dark: bool):
    import streamlit as st
    name = "barpath_player_dark" if dark else "barpath_player"
    if name not in _RENDERER:
        _RENDERER[name] = st.components.v2.component(
            name, html=_HTML, css=theme_vars(dark) + _CSS, js=_JS)
    return _RENDERER[name]


def media_url(path: str, mimetype: str = "video/mp4") -> Optional[str]:
    """영상을 Streamlit 미디어 서버에 올리고 URL 을 돌려준다(base64 없이 스트리밍)."""
    try:
        from streamlit import runtime
        if not runtime.exists():
            return None
        return runtime.get_instance().media_file_mgr.add(path, mimetype, "barpath.player")
    except Exception:
        return None


def mount(src: str, fps: float, n_frames: int, vid_w: int, vid_h: int,
          span: Tuple[int, int], cursor: int, dark: bool, disp_h: int = 420,
          key: str = "bp_player"):
    """재생기를 띄우고 (새 구간, 새 커서) 를 돌려준다. 바뀐 게 없으면 None."""
    import streamlit as st

    r = _renderer(dark)
    res = r(
        key=key,
        data={"src": src, "fps": float(fps), "n": int(n_frames),
              "vw": int(vid_w), "vh": int(vid_h), "disp": int(disp_h),
              "span": [int(span[0]), int(span[1])], "cursor": int(cursor)},
        default={"span": [int(span[0]), int(span[1])], "cursor": int(cursor)},
        height="content",
        on_span_change=lambda: None,
        on_cursor_change=lambda: None,
    )
    state = dict(res) if res else {}
    return state.get("span"), state.get("cursor")
