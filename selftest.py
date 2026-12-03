"""selftest.py — 합성 영상으로 전체 파이프라인을 점검한다. (수업 전 동작 확인용)"""
import sys
import numpy as np
import tracking as T, analysis as A, viz as V

path = sys.argv[1] if len(sys.argv) > 1 else "test_lift.mp4"
info = T.probe_video(path)
print("영상:", info)
print("사용 가능 트래커:", T.available_trackers())

f0 = T.read_frame(path, 0)
# 첫 프레임에서 어두운 원을 자동으로 찾아 ROI로 사용
g = 255 - __import__("cv2").cvtColor(f0, __import__("cv2").COLOR_BGR2GRAY)
_, th = __import__("cv2").threshold(g, 150, 255, 0)
cnts, _ = __import__("cv2").findContours(th, 0, 2)
c = max(cnts, key=__import__("cv2").contourArea)
bbox = __import__("cv2").boundingRect(c)
print("자동 ROI:", bbox)

rows = T.track_roi(path, bbox, tracker_name=T.available_trackers()[0],
                   progress=lambda p, m: None)
print("추적 프레임:", len(rows), "| 방법 분포:",
      {k: sum(1 for r in rows if r["method"] == k) for k in {r["method"] for r in rows}})

sizes = np.array([r["w_px"] for r in rows])
calib = A.Calibration(px_per_m=float(np.median(sizes)) / 0.15, source="테스트", facing="right")
df = A.build_kinematics(rows, info.fps, calib, info.height, 9)
ph = A.detect_phases(df)
pi = A.classify_bar_path(df, ph)
s = A.summarize(df, ph, pi, info.fps)

print("\n국면 인덱스:", ph)
print("\n--- 지표 ---")
for k, v in s.items():
    print(f"  {k}: {v}")
print("\n--- 해석 ---")
for m in A.interpret(s, pi, ph, df):
    print("  •", m)

for name, fn in [("bar_path", V.fig_bar_path), ("velocity", V.fig_velocity),
                 ("height", V.fig_height), ("horizontal", V.fig_horizontal)]:
    fig = fn(df, ph, "light")
    fig.write_image(f"_chk_{name}.png", width=800, height=520) if False else None
    fig.write_html(f"_chk_{name}.html", include_plotlyjs="cdn")
print("\n그래프 HTML 4종 생성 완료")

img = V.overlay_image(path, rows, rows[len(rows)//2]["frame"])
print("오버레이 이미지:", img.shape)
print("영상:", V.export_annotated_video(path, rows, df, "_chk_annotated.mp4", info.fps, lambda p, m: None))
print("주석 영상 생성 완료")
print("\n✅ 전체 파이프라인 정상")
