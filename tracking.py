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
    refine_plate: bool = True,
) -> list[dict]:
    """
    bbox=(x, y, w, h) 를 시작점으로 전 프레임 추적. 프레임별 결과 리스트 반환.

    refine_plate=True 이면 트래커가 준 박스 안에서 매 프레임 원판 테두리를 다시 찾아
    중심을 소수점 단위로 보정한다. 트래커 박스는 수 픽셀씩 흔들리지만 원판 테두리는
    흔들리지 않으므로, 궤적의 떨림이 크게 줄어든다.
    """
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
        cx_f, cy_f = bx + bw / 2.0, by + bh / 2.0
        w_f, h_f = float(bw), float(bh)

        # 박스 안에서 원판 테두리를 다시 찾아 중심을 정밀하게 잡는다
        if refine_plate:
            fit = fit_plate_ellipse(frame, (bx, by, bw, bh))
            if fit is not None:
                fx, fy, fw, fh = fit["bbox"]
                ncx, ncy = fx + fw / 2.0, fy + fh / 2.0
                moved = np.hypot(ncx - cx_f, ncy - cy_f)
                size_ok = 0.6 <= fit["h_px"] / max(1.0, float(bh)) <= 1.6
                if moved <= max(bw, bh) * 0.45 and size_ok:
                    cx_f, cy_f = ncx, ncy
                    w_f, h_f = fit["w_px"], fit["h_px"]
                    if method == "tracker":
                        method = "refined"

        rows.append({
            "frame": idx,
            "x_px": cx_f,
            "y_px": cy_f,
            "w_px": w_f,
            "h_px": h_f,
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


def detect_color_mask(frame, lower, upper, min_area=80,
                      prev_box=None, max_jump=None):
    """
    색상 마스크에서 추적 대상을 고른다.

    단순히 '가장 큰 덩어리'를 고르면, 같은 색 옷을 입은 사람이 지나가는 순간
    추적이 그쪽으로 넘어간다. 그래서 이전 프레임 위치가 있으면
    '가깝고 크기가 비슷한' 후보를 우선한다.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        cands.append((a, cv2.boundingRect(c)))
    if not cands:
        return None, mask

    if prev_box is None:
        # 첫 프레임에는 비교 기준이 없으므로 가장 큰 덩어리를 쓴다
        return max(cands, key=lambda t: t[0])[1], mask

    px, py, pw, ph = prev_box
    pcx, pcy = px + pw / 2.0, py + ph / 2.0
    p_area = max(1.0, float(pw * ph))
    limit = float(max_jump) if max_jump else max(pw, ph) * 3.0

    best, best_cost = None, None
    for a, (x, y, w, h) in cands:
        d = float(np.hypot(x + w / 2.0 - pcx, y + h / 2.0 - pcy))
        if d > limit:                       # 한 프레임에 이만큼 튀지는 않는다
            continue
        size_ratio = (w * h) / p_area
        size_pen = abs(np.log(max(size_ratio, 1e-3)))   # 크기가 비슷할수록 유리
        cost = d / limit + 0.8 * size_pen
        if best_cost is None or cost < best_cost:
            best, best_cost = (x, y, w, h), cost

    if best is None:
        # 제한 안에 후보가 없으면 가장 큰 덩어리로 되돌아간다(재획득)
        return max(cands, key=lambda t: t[0])[1], mask
    return best, mask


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
        box, _ = detect_color_mask(frame, lower, upper, min_area, prev_box=last)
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


# ----------------------------------------------------------------------------
# 원판(타원) 맞춤 — 사선 촬영 왜곡 보정의 근거
# ----------------------------------------------------------------------------
def _subpixel_peak(prof: np.ndarray, i: int) -> float:
    """포물선 보간으로 피크 위치를 소수점 단위까지 잡는다."""
    if i <= 0 or i >= len(prof) - 1:
        return float(i)
    a, b, c = float(prof[i - 1]), float(prof[i]), float(prof[i + 1])
    d = a - 2.0 * b + c
    if abs(d) < 1e-9:
        return float(i)
    return float(i) + 0.5 * (a - c) / d


def fit_plate_ellipse(frame, bbox, pad: int = 20, iters: int = 2) -> Optional[dict]:
    """
    ROI 안에서 원판의 가로·세로 지름을 소수점 단위로 측정한다.

    원판은 실제로 완전한 원이므로, 화면에서 타원으로 보인다면
    그 가로/세로 비가 곧 촬영 각도의 cos 값이다.
    이 비로 수평축과 수직축의 축척을 따로 잡으면 사선 촬영의 원근 압축을 보정할 수 있다.

    중심을 지나는 가로선에서는 테두리가 수직이므로 |dI/dx| 가, 세로선에서는
    |dI/dy| 가 가장 커진다. 그 봉우리를 양쪽에서 찾아 지름을 잰다.
    원판이 어두운 바닥과 붙어 있어도 테두리의 밝기 변화만 보므로 분리된다.

    반환: {"bbox", "w_px", "h_px", "ratio", "angle_deg", "quality"} 또는 None
    """
    x, y, w, h = [int(v) for v in bbox]
    ref = float(max(w, h))
    if ref < 10:
        return None

    H, W = frame.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 12 or roi.shape[1] < 12:
        return None

    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    agx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    agy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    rh, rw = gray.shape

    cx = (x + w / 2.0) - x0
    cy = (y + h / 2.0) - y0
    band = max(1, int(round(ref * 0.045)))
    lo, hi = 0.25 * ref, 0.90 * ref

    def edges(prof, c, limit):
        """
        중심 c 양옆에서 '가장 바깥쪽' 테두리 봉우리를 찾는다.
        원판 안쪽의 구멍·허브·무늬도 봉우리를 만들기 때문에,
        단순 최대값이 아니라 바깥에서 안쪽으로 훑어 처음 만나는 봉우리를 쓴다.
        """
        n = len(prof)
        ref_level = float(prof.mean()) + 1e-9
        out = []
        for sign in (-1, 1):
            a = int(round(c + sign * lo))
            b = int(round(c + sign * hi))
            s_, e_ = max(1, min(a, b)), min(n - 2, max(a, b))
            if e_ - s_ < 2:
                return None
            seg = prof[s_:e_ + 1]
            thr = max(float(seg.max()) * 0.45, ref_level * 2.0)
            order = range(e_, s_ - 1, -1) if sign > 0 else range(s_, e_ + 1)
            k = None
            for i in order:
                if prof[i] >= thr and prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]:
                    k = i
                    break
            if k is None:
                k = int(np.argmax(seg)) + s_
            out.append((_subpixel_peak(prof, k), float(prof[k]) / ref_level))
        return out

    w_px = h_px = None
    quality = 0.0
    for _ in range(max(1, iters)):
        icy, icx = int(round(cy)), int(round(cx))
        r0, r1 = max(0, icy - band), min(rh, icy + band + 1)
        c0, c1 = max(0, icx - band), min(rw, icx + band + 1)
        if r1 - r0 < 1 or c1 - c0 < 1:
            return None
        row_prof = agx[r0:r1, :].mean(axis=0)
        col_prof = agy[:, c0:c1].mean(axis=1)

        ex = edges(row_prof, cx, rw)
        ey = edges(col_prof, cy, rh)
        if ex is None or ey is None:
            return None
        (xl, ql), (xr, qr) = ex
        (yt, qt), (yb, qb) = ey
        w_px, h_px = xr - xl, yb - yt
        if w_px < 6 or h_px < 6:
            return None
        cx, cy = (xl + xr) / 2.0, (yt + yb) / 2.0
        quality = float(min(ql, qr, qt, qb))

    if quality < 2.0:          # 테두리가 뚜렷하지 않으면 신뢰하지 않는다
        return None
    if not (0.35 <= w_px / h_px <= 1.25):
        return None

    gxc, gyc = cx + x0, cy + y0
    ratio = float(w_px / h_px)
    angle = float(np.degrees(np.arccos(np.clip(ratio, 0.0, 1.0)))) if ratio <= 1.0 else 0.0
    return {
        "bbox": (int(round(gxc - w_px / 2)), int(round(gyc - h_px / 2)),
                 int(round(w_px)), int(round(h_px))),
        "w_px": float(w_px), "h_px": float(h_px),
        "ratio": ratio, "angle_deg": angle, "quality": quality,
    }


def measure_plate_axes(path: str, rows: list[dict], n_samples: int = 9,
                       lo: float = 0.12, hi: float = 0.85) -> Optional[dict]:
    """
    추적된 구간에서 여러 프레임의 원판 가로·세로 지름을 재어 중앙값을 돌려준다.

    한 프레임만 보면 모션 블러·가림에 취약하므로 여러 장의 중앙값을 쓴다.
    영상을 한 번만 순회하므로 빠르다.

    반환: {"w_px", "h_px", "ratio", "angle_deg", "n", "frames"} 또는 None
    """
    if not rows:
        return None
    k = max(3, int(n_samples))
    picks = np.unique(np.linspace(len(rows) * lo, len(rows) * hi - 1, k).astype(int))
    picks = [p for p in picks if 0 <= p < len(rows)]
    want = {rows[p]["frame"]: rows[p] for p in picks}
    if not want:
        return None

    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(min(want)))
    idx = int(min(want))
    last = int(max(want))
    ws: list[float] = []
    hs: list[float] = []
    used: list[int] = []
    while idx <= last:
        ok = cap.grab()
        if not ok:
            break
        if idx in want:
            ok, frame = cap.retrieve()
            if ok:
                r = want[idx]
                box = (int(r["x_px"] - r["w_px"] / 2), int(r["y_px"] - r["h_px"] / 2),
                       int(r["w_px"]), int(r["h_px"]))
                e = fit_plate_ellipse(frame, box)
                if e is not None:
                    ws.append(e["w_px"])
                    hs.append(e["h_px"])
                    used.append(idx)
        idx += 1
    cap.release()

    if len(ws) < 3:
        return None
    w_px = float(np.median(ws))
    h_px = float(np.median(hs))
    if w_px < 6 or h_px < 6:
        return None
    ratio = w_px / h_px
    angle = float(np.degrees(np.arccos(np.clip(ratio, 0.0, 1.0)))) if ratio <= 1.0 else 0.0
    return {"w_px": w_px, "h_px": h_px, "ratio": float(ratio),
            "angle_deg": angle, "n": len(ws), "frames": used}
