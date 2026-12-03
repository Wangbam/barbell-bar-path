"""테스트용 합성 영상 생성 — 전형적인 Type 1 바 궤적을 흉내낸다."""
import cv2, numpy as np

W, H, FPS, DUR = 720, 960, 60, 3.0
N = int(FPS * DUR)
# 브라우저에서 바로 재생되도록 H.264 로 저장한다 (mp4v 는 크롬에서 재생되지 않는다)
import viz as _V
_write, _close, _ = _V._open_writer("test_lift.mp4", FPS, (W, H))
rng = np.random.default_rng(0)
bg = (rng.integers(150, 175, (H, W, 3))).astype(np.uint8)
cv2.rectangle(bg, (0, H-120), (W, H), (110, 110, 115), -1)

R = 34  # 폼롤러 반지름(px) → 지름 68px
x0, y0 = 360, H - 160
for i in range(N):
    t = i / (N - 1)
    # 높이: 상승 후 최고점, 약간 하강하여 캐치
    if t < 0.62:
        u = t / 0.62
        h = 560 * (1 - np.cos(np.pi * u ** 0.85)) / 2
    else:
        u = (t - 0.62) / 0.38
        h = 560 - 90 * np.sin(np.pi * u / 2) ** 2
    # 수평: 뒤(-) → 앞(+) → 뒤(-)  : Type 1
    xs = -22 * np.sin(np.pi * min(t / 0.45, 1)) + 26 * np.sin(np.pi * max(0, (t - 0.4)) / 0.35) * (t > 0.4)
    if t > 0.75:
        xs -= 40 * (t - 0.75) / 0.25
    cx, cy = int(x0 + xs), int(y0 - h)
    f = bg.copy()
    cv2.circle(f, (cx, cy), R, (60, 60, 65), -1)
    cv2.circle(f, (cx, cy), R, (25, 25, 30), 3)
    cv2.circle(f, (cx, cy), R // 2, (200, 200, 205), -1)
    cv2.line(f, (cx - R, cy), (cx + R, cy), (140, 140, 145), 2)
    _write(f)
_close()
print("test_lift.mp4 생성 완료", N, "프레임")
