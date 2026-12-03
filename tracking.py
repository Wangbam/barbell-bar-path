"""
tracking.py — 영상에서 폼롤러(바벨 대용) 위치를 프레임별로 추출한다.

세 가지 검출 방식을 제공한다.
  1) ROI + 트래커  : 첫 프레임에서 박스를 지정하고 CSRT/KCF 트래커로 추적 (가장 안정적)
  2) YOLO 보조     : ultralytics YOLO로 N프레임마다 재검출하여 드리프트 보정
  3) 색상 마커     : 폼롤러 끝면에 붙인 형광 스티커를 HSV 색상으로 자동 검출

측면(시상면) 촬영 기준이므로 폼롤러는 '원형 단면'으로 보인다.
따라서 추적 박스의 크기는 폼롤러 지름에 해당하며, 이를 픽셀→미터 보정에 쓴다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# 영상 메타데이터
# ----------------------------------------------------------------------------
@dataclass
class VideoInfo:
    path: str
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def probe_video(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없습니다: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 1:
        fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if n <= 0:  # 일부 mp4는 프레임 수 메타가 없다 → 직접 센다
        n = _count_frames(path)
    return VideoInfo(path=path, fps=float(fps), n_frames=n, width=w, height=h)


def _count_frames(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        n += 1
    cap.release()
    return n


def read_frame(path: str, index: int) -> Optional[np.ndarray]:
    """특정 프레임 하나를 BGR로 읽는다."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# ----------------------------------------------------------------------------
# 트래커
# ----------------------------------------------------------------------------
def available_trackers() -> list[str]:
    names = []
    for name in ("CSRT", "KCF", "MIL"):
        if _tracker_ctor(name) is not None:
            names.append(name)
    return names or ["TEMPLATE"]


def _tracker_ctor(name: str):
    """OpenCV 버전에 따라 트래커 위치가 다르다(cv2.* / cv2.legacy.*)."""
    for holder in (cv2, getattr(cv2, "legacy", None)):
        if holder is None:
            continue
        for attr in (f"Tracker{name}_create", f"Tracker{name}"):
            fn = getattr(holder, attr, None)
            if fn is None:
                continue
            if attr.endswith("_create"):
                return fn
            create = getattr(fn, "create", None)
            if create is not None:
                return create
    return None


def create_tracker(name: str = "CSRT"):
    ctor = _tracker_ctor(name)
    if ctor is None:
        raise RuntimeError(
            f"{name} 트래커를 사용할 수 없습니다. opencv-python 4.5.1 이상을 설치하세요."
        )
    return ctor()


# ----------------------------------------------------------------------------
# 템플릿 매칭 (트래커 실패 시 복구용)
# ----------------------------------------------------------------------------
def _template_search(frame, template, last_center, search_scale=3.0):
    th, tw = template.shape[:2]
    H, W = frame.shape[:2]
    sw, sh = int(tw * search_scale), int(th * search_scale)
    cx, cy = last_center
    x0 = max(0, int(cx - sw / 2)); y0 = max(0, int(cy - sh / 2))
    x1 = min(W, int(cx + sw / 2)); y1 = min(H, int(cy + sh / 2))
    roi = frame[y0:y1, x0:x1]
    if roi.shape[0] < th or roi.shape[1] < tw:
        return None, 0.0
    res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    _, maxv, _, maxloc = cv2.minMaxLoc(res)
    bx, by = x0 + maxloc[0], y0 + maxloc[1]
    return (bx, by, tw, th), float(maxv)


# ----------------------------------------------------------------------------
# 1) ROI + 트래커 (+ 선택적 YOLO 보정)
# ----------------------------------------------------------------------------
def track_roi(
    path: str,
    bbox: tuple[int, int, int, int],
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    tracker_name: str = "CSRT",
    yolo_helper: Optional["YoloHelper"] = None,
    yolo_every: int = 10,
    progress: Optional[Callable[[float, str], None]] = None,
) -> list[dict]:
    """bbox=(x, y, w, h) 를 시작점으로 전 프레임 추적. 프레임별 결과 리스트 반환."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise IOError("시작 프레임을 읽을 수 없습니다.")

    x, y, w, h = [int(v) for v in bbox]
    tracker = create_tracker(tracker_name)
    tracker.init(frame, (x, y, w, h))
    template = frame[y:y + h, x:x + w].copy()

    rows: list[dict] = []
    idx = start_frame
    last_box = (x, y, w, h)
    total = (end_frame or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0) - start_frame

    while True:
        if idx > start_frame:
            ok, frame = cap.read()
            if not ok:
                break
        if end_frame is not None and idx > end_frame:
            break

        method = "tracker"
        if idx == start_frame:
            box, ok_track = (x, y, w, h), True
        else:
            ok_track, box = tracker.update(frame)
            box = tuple(int(v) for v in box) if ok_track else None

        # 트래커 실패 → 템플릿 매칭으로 복구
        if not ok_track or box is None or box[2] <= 0 or box[3] <= 0:
            cx = last_box[0] + last_box[2] / 2
            cy = last_box[1] + last_box[3] / 2
            box, score = _template_search(frame, template, (cx, cy))
            if box is not None and score > 0.45:
                method = "template"
                tracker = create_tracker(tracker_name)
                tracker.init(frame, tuple(int(v) for v in box))
            else:
                box, method = last_box, "hold"

        # YOLO 주기적 보정
        if yolo_helper is not None and yolo_every > 0 and (idx - start_frame) % yolo_every == 0:
            corr = yolo_helper.correct(frame, box)
            if corr is not None:
                box = corr
                method = "yolo"
                tracker = create_tracker(tracker_name)
                tracker.init(frame, tuple(int(v) for v in box))

        bx, by, bw, bh = [int(v) for v in box]
        rows.append({
            "frame": idx,
            "x_px": bx + bw / 2.0,
            "y_px": by + bh / 2.0,
            "w_px": float(bw),
            "h_px": float(bh),
            "method": method,
        })
        last_box = (bx, by, bw, bh)

        if progress and total > 0 and (idx - start_frame) % 5 == 0:
            progress(min(1.0, (idx - start_frame) / total), f"추적 중… {idx - start_frame}/{total} 프레임")
        idx += 1

    cap.release()
    if progress:
        progress(1.0, f"추적 완료 — {len(rows)} 프레임")
    return rows


# ----------------------------------------------------------------------------
# 2) 색상 마커 검출
# ----------------------------------------------------------------------------
COLOR_PRESETS = {
    "형광 초록": ((35, 80, 80), (85, 255, 255)),
    "형광 분홍/빨강": ((160, 90, 90), (179, 255, 255)),
    "형광 주황": ((5, 120, 120), (22, 255, 255)),
    "파랑": ((90, 90, 60), (130, 255, 255)),
    "노랑": ((22, 90, 90), (35, 255, 255)),
}


def detect_color_mask(frame, lower, upper, min_area=80):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in cnts:
        a = cv2.contourArea(c)
        if a >= min_area and a > best_area:
            best, best_area = c, a
    if best is None:
        return None, mask
    x, y, w, h = cv2.boundingRect(best)
    return (x, y, w, h), mask


def track_color(
    path: str,
    lower,
    upper,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    min_area: int = 80,
    progress: Optional[Callable[[float, str], None]] = None,
) -> list[dict]:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    rows: list[dict] = []
    idx = start_frame
    last = None
    total = (end_frame or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0) - start_frame

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if end_frame is not None and idx > end_frame:
            break
        box, _ = detect_color_mask(frame, lower, upper, min_area)
        method = "color"
        if box is None:
            if last is None:
                idx += 1
                continue
            box, method = last, "hold"
        x, y, w, h = box
        rows.append({
            "frame": idx, "x_px": x + w / 2.0, "y_px": y + h / 2.0,
            "w_px": float(w), "h_px": float(h), "method": method,
        })
        last = box
        if progress and total > 0 and (idx - start_frame) % 5 == 0:
            progress(min(1.0, (idx - start_frame) / total), f"색상 검출 중… {idx - start_frame}/{total}")
        idx += 1
    cap.release()
    if progress:
        progress(1.0, f"검출 완료 — {len(rows)} 프레임")
    return rows


# ----------------------------------------------------------------------------
# 3) YOLO 보조 검출
# ----------------------------------------------------------------------------
def yolo_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class YoloHelper:
    """
    COCO 사전학습 모델에는 '폼롤러' 클래스가 없다.
    그래서 (a) 첫 프레임 후보 박스를 사용자에게 보여 주고 고르게 하거나,
    (b) 추적 중 이전 위치와 가장 가까운 같은 클래스 박스로 위치를 보정하는 데만 쓴다.
    직접 학습한 폼롤러 모델(best.pt)이 있으면 그 경로를 주면 그대로 활용된다.
    """
    model_path: str = "yolo11n.pt"
    conf: float = 0.25
    target_class: Optional[int] = None
    max_shift_ratio: float = 1.5   # 이전 박스 크기의 몇 배까지 이동을 허용할지
    _model: object = field(default=None, repr=False)

    def load(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
        return self._model

    def detect(self, frame) -> list[dict]:
        model = self.load()
        res = model.predict(frame, conf=self.conf, verbose=False)[0]
        out = []
        names = getattr(res, "names", {}) or {}
        if res.boxes is None:
            return out
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            cls = int(b.cls[0]) if b.cls is not None else -1
            out.append({
                "bbox": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                "cls": cls,
                "name": names.get(cls, str(cls)),
                "conf": float(b.conf[0]) if b.conf is not None else 0.0,
            })
        return out

    def correct(self, frame, prev_box) -> Optional[tuple[int, int, int, int]]:
        try:
            dets = self.detect(frame)
        except Exception:
            return None
        if not dets:
            return None
        px, py = prev_box[0] + prev_box[2] / 2, prev_box[1] + prev_box[3] / 2
        limit = max(prev_box[2], prev_box[3]) * self.max_shift_ratio
        best, best_d = None, 1e18
        for d in dets:
            if self.target_class is not None and d["cls"] != self.target_class:
                continue
            x, y, w, h = d["bbox"]
            dist = math.hypot(x + w / 2 - px, y + h / 2 - py)
            if dist < best_d:
                best, best_d = d["bbox"], dist
        if best is None or best_d > limit:
            return None
        return best


# ----------------------------------------------------------------------------
# 움직임 시작/끝 자동 감지 (준비동작 구간 잘라내기)
# ----------------------------------------------------------------------------
def detect_motion_span(path: str, start: int = 0, end: Optional[int] = None,
                       stride: int = 2, min_run: int = 3,
                       margin_frames: int = 6) -> tuple[int, int]:
    """
    프레임 간 밝기 변화량으로 '실제 움직임'이 시작·종료되는 프레임을 추정한다.
    영상 앞부분의 준비동작(정지 자세)을 잘라내는 데 사용한다.
    반환: (시작 프레임, 끝 프레임)
    """
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
    last = end if end is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1

    diffs: list[float] = []
    idxs: list[int] = []
    prev = None
    idx = start
    while True:
        ok = cap.grab()
        if not ok or idx > last:
            break
        if (idx - start) % max(1, stride) == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            h = max(1, int(160 * f.shape[0] / f.shape[1]))
            g = cv2.cvtColor(cv2.resize(f, (160, h)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                # 작은 물체의 움직임도 잡히도록 상위 0.5% 화소 변화량의 평균을 쓴다
                dv = np.abs(g - prev).ravel()
                k = max(8, int(dv.size * 0.005))
                diffs.append(float(np.mean(np.partition(dv, -k)[-k:])))
                idxs.append(idx)
            prev = g
        idx += 1
    cap.release()

    if len(diffs) < 5:
        return start, last

    d = np.asarray(diffs)
    base = float(np.percentile(d, 20))
    thr = max(base * 2.5, base + 6.0, 8.0)

    onset = None
    run = 0
    for i, v in enumerate(d):
        if v > thr:
            run += 1
            if run >= min_run:
                onset = idxs[max(0, i - min_run + 1)]
                break
        else:
            run = 0

    # 끝점은 감속 구간이 잘리지 않도록 더 낮은 임계값을 쓴다
    thr_off = max(base * 1.5, base + 2.0, 3.0)
    offset = None
    run = 0
    for i in range(len(d) - 1, -1, -1):
        if d[i] > thr_off:
            run += 1
            if run >= min_run:
                offset = idxs[min(len(idxs) - 1, i + min_run - 1)]
                break
        else:
            run = 0

    s = max(start, (onset if onset is not None else start) - margin_frames)
    e = min(last, (offset if offset is not None else last) + margin_frames * 4)
    if e <= s:
        return start, last
    return int(s), int(e)
