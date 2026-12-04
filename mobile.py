"""휴대폰 화면 대응 — 반응형 CSS 와 어디서든 누를 수 있는 설정창 토글 버튼."""
from __future__ import annotations

CSS = """
<style>
/* ── 휴대폰·작은 태블릿 ───────────────────────────────── */
@media (max-width: 820px) {
  [data-testid="stMainBlockContainer"], .stMainBlockContainer {
    padding-left: .8rem !important; padding-right: .8rem !important;
    padding-top: 2.6rem !important; padding-bottom: 4.5rem !important;
  }
  h1 { font-size: 1.5rem !important; line-height: 1.25 !important; }
  h2 { font-size: 1.18rem !important; }
  h3 { font-size: 1.02rem !important; }

  /* 컬럼은 세로로 쌓지 말고 줄바꿈되는 격자로 — 버튼 줄이 길어지지 않게 */
  [data-testid="stHorizontalBlock"] {
    flex-direction: row !important; flex-wrap: wrap !important; gap: .4rem !important;
  }
  [data-testid="stColumn"] {
    flex: 1 1 calc(33.333% - .4rem) !important;
    min-width: calc(33.333% - .4rem) !important; width: auto !important;
  }

  /* 터치 영역 확보 */
  .stButton button, [data-testid="stBaseButton-secondary"] { min-height: 46px !important; }
  [data-testid="stNumberInput"] input { height: 42px !important; font-size: 16px !important; }

  /* 설정창: 화면을 거의 덮되, 헤더(닫기 버튼)는 항상 위에 붙어 있게 */
  [data-testid="stSidebar"] { width: 86vw !important; min-width: 0 !important; }
  [data-testid="stSidebarHeader"] {
    position: sticky !important; top: 0 !important; z-index: 6 !important;
    background: var(--background-color, #fff) !important;
  }
  [data-testid="stSidebarCollapseButton"] button { transform: scale(1.35); }

  /* 그래프는 한 줄에 하나씩 — 둘씩 놓으면 축·제목이 겹친다 */
  [data-testid="stColumn"]:has(.js-plotly-plot),
  [data-testid="stColumn"]:has(.stPlotlyChart) {
    flex: 1 1 100% !important; min-width: 100% !important;
  }
  /* 숫자 지표는 두 개씩, 값이 잘리지 않게 */
  [data-testid="stColumn"]:has([data-testid="stMetric"]) {
    flex: 1 1 calc(50% - .4rem) !important; min-width: calc(50% - .4rem) !important;
  }
  /* plotly 툴바는 제목 위에 겹치고 누르기도 어렵다 */
  .js-plotly-plot .modebar { display: none !important; }
  [data-testid="stMetricValue"] { font-size: 1.45rem !important; }
  [data-testid="stMetricLabel"] { font-size: .8rem !important; }

  /* 표·캡션이 너무 크지 않게 */
  table { font-size: .85rem !important; }
  [data-testid="stCaptionContainer"] { font-size: .8rem !important; }
}
</style>
"""

_HTML = '<button class="mt-fab" type="button" aria-label="설정 열기/닫기">⚙<small>설정</small></button>'

_COMP_CSS = """
.mt-fab {
  position: fixed; right: 14px; bottom: 16px; z-index: 999999;
  display: none; flex-direction: column; align-items: center; justify-content: center;
  width: 60px; height: 60px; border-radius: 50%; cursor: pointer;
  font-family: inherit; font-size: 20px; line-height: 1;
  color: #fff; background: #eb6834; border: none;
  box-shadow: 0 4px 14px rgba(0,0,0,.3);
}
.mt-fab small { font-size: 10px; margin-top: 2px; letter-spacing: -.3px; }
.mt-fab.open { background: #444c57; }
@media (max-width: 820px) { .mt-fab { display: flex; } }
"""

_JS = r"""
export default function ({ parentElement, key }) {
  const fab = parentElement.querySelector('.mt-fab');
  if (!fab) return;

  const G = (window.__bpMobile = window.__bpMobile || {});
  if (G.abort) G.abort.abort();
  G.abort = new AbortController();
  const sig = { signal: G.abort.signal };

  // Streamlit 버전마다 testid 가 버튼 자체이기도, 버튼을 감싼 div 이기도 하다.
  // 접기 화살표는 평소 숨어 있다가 포인터를 올려야 보이므로, 보이는지는 따지지 않는다.
  // (코드로 거는 click() 은 숨어 있어도 동작한다.)
  function btnIn(id) {
    const el = document.querySelector('[data-testid="' + id + '"]');
    if (!el) return null;
    return el.matches('button') ? el : (el.querySelector('button') || el);
  }
  const closeBtn = () => btnIn('stSidebarCollapseButton');
  const openBtn = () => btnIn('stExpandSidebarButton') || btnIn('stSidebarCollapsedControl');

  // 열림/닫힘은 설정창의 실제 너비로 판단한다.
  function isOpen() {
    const sb = document.querySelector('[data-testid="stSidebar"]');
    return !!sb && sb.offsetWidth > 40;
  }

  function paint() {
    const o = isOpen();
    fab.classList.toggle('open', o);
    fab.innerHTML = o ? '✕<small>닫기</small>' : '⚙<small>설정</small>';
  }

  fab.addEventListener('click', (e) => {
    e.preventDefault();
    const b = isOpen() ? closeBtn() : openBtn();
    if (b) b.click();
    setTimeout(paint, 200);
    setTimeout(paint, 600);
  }, sig);

  // 설정창을 다른 곳에서 열고 닫아도 버튼 모양이 따라가도록
  if (G.obs) G.obs.disconnect();
  G.obs = new MutationObserver(() => paint());
  G.obs.observe(document.body, { childList: true, subtree: true });
  paint();

  return () => { G.abort && G.abort.abort(); G.obs && G.obs.disconnect(); };
}
"""

_R = {}


def available() -> bool:
    try:
        import streamlit as st
        return hasattr(st, "components") and hasattr(st.components, "v2")
    except Exception:
        return False


def setup():
    """CSS 주입 + 떠 있는 설정 토글 버튼(가능한 경우)."""
    import streamlit as st
    st.markdown(CSS, unsafe_allow_html=True)
    if not available():
        return
    try:
        if "fab" not in _R:
            _R["fab"] = st.components.v2.component(
                "barpath_mobile_fab", html=_HTML, css=_COMP_CSS, js=_JS)
        _R["fab"](key="mobile_fab", height=1)
    except Exception:
        pass
