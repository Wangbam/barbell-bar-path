"""
analysis.py — 추적 결과(픽셀 좌표)를 역도 바벨 궤적 분석 지표로 변환한다.

역도(스내치/클린) 바 궤적 분석에서 표준적으로 쓰는 항목:
  · 바 궤적(수평 변위 - 높이 평면)과 바패스 유형(Type 1/2/3)
  · 수직 속도-시간 곡선과 국면 구분 (1차 풀 → 전환 → 2차 풀 → 턴오버 → 캐치)
  · 최대 높이, 최대 수직속도, 수평 변위 폭(loop width), 바 드롭, 경로 효율
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

try:
    from scipy.signal import savgol_filter, find_peaks
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


# ----------------------------------------------------------------------------
# 스무딩
# ----------------------------------------------------------------------------
def smooth(arr: np.ndarray, window: int = 9, poly: int = 2) -> np.ndarray:
    arr = np.asarray(arr, float)
    n = len(arr)
    if n < 5:
        return arr
    win = int(window)
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    if win < 5:
        return arr
    if _HAS_SCIPY:
        return savgol_filter(arr, win, min(poly, win - 1))
    k = np.ones(win) / win
    pad = win // 2
    padded = np.pad(arr, pad, mode="edge")
    return np.convolve(padded, k, mode="valid")


# ----------------------------------------------------------------------------
# 좌표 변환 + 운동학
# ----------------------------------------------------------------------------
@dataclass
class Calibration:
    """
    픽셀 → 미터 환산 계수.

    사선 촬영에서는 원판이 타원으로 보이므로 수평축이 cos(각도)만큼 압축된다.
    이때 수평·수직 축척을 따로 두면 압축을 그대로 되돌릴 수 있다.
      · px_per_m   : 수직축 (원판의 세로 지름 기준)
      · px_per_m_x : 수평축 (원판의 가로 지름 기준). None 이면 수직과 동일(등방)
    """
    px_per_m: float
    source: str
    facing: str = "left"             # 리프터가 바라보는 방향 ('left' 또는 'right')
    px_per_m_x: Optional[float] = None
    angle_deg: Optional[float] = None   # 원판 가로/세로 비에서 추정한 촬영 각도

    @property
    def sign_x(self) -> int:
        """리프터 앞쪽(정면)을 + 로 만드는 부호."""
        return -1 if self.facing == "left" else 1

    @property
    def ppm_x(self) -> float:
        return float(self.px_per_m_x) if self.px_per_m_x else float(self.px_per_m)

    @property
    def corrected(self) -> bool:
        return self.px_per_m_x is not None and abs(self.ppm_x - self.px_per_m) > 1e-9


def build_kinematics(rows: list[dict], fps: float, calib: Calibration,
                     frame_height: int, smooth_win: int = 9) -> pd.DataFrame:
    """추적 결과 → 시간/위치/속도/가속도 데이터프레임."""
    df = pd.DataFrame(rows).sort_values("frame").reset_index(drop=True)
    if df.empty:
        raise ValueError("추적된 프레임이 없습니다.")

    df["t"] = (df["frame"] - df["frame"].iloc[0]) / float(fps)

    # 이미지 좌표(y는 아래로 증가) → 물리 좌표(y는 위로 증가), 단위 m
    # 축별 축척을 따로 적용해 사선 촬영의 수평 압축을 되돌린다
    ppm_y = float(calib.px_per_m)
    ppm_x = float(calib.ppm_x)
    x_m = df["x_px"].to_numpy() / ppm_x
    y_m = (frame_height - df["y_px"].to_numpy()) / ppm_y

    # 시작 위치를 원점으로, 리프터 앞쪽이 +x 가 되도록
    x_rel = calib.sign_x * (x_m - x_m[0])
    y_rel = y_m - y_m[0]

    df["x_m"] = smooth(x_rel, smooth_win)
    df["y_m"] = smooth(y_rel, smooth_win)

    dt = 1.0 / float(fps)
    df["vx"] = smooth(np.gradient(df["x_m"].to_numpy(), dt), smooth_win)
    df["vy"] = smooth(np.gradient(df["y_m"].to_numpy(), dt), smooth_win)
    df["speed"] = np.hypot(df["vx"], df["vy"])
    df["ay"] = smooth(np.gradient(df["vy"].to_numpy(), dt), smooth_win)
    return df


# ----------------------------------------------------------------------------
# 국면(phase) 검출
# ----------------------------------------------------------------------------
def detect_phases(df: pd.DataFrame, v_start: float = 0.15) -> dict:
    """수직 속도 곡선에서 역도 국면의 대표 시점(인덱스)을 찾는다."""
    vy = df["vy"].to_numpy()
    y = df["y_m"].to_numpy()
    n = len(df)
    ph: dict[str, Optional[int]] = {}

    i_top = int(np.argmax(y))
    if i_top == 0:                      # 첫 프레임이 최고점이면 분석 불가에 가깝다
        i_top = n - 1
    ph["max_height"] = i_top

    # 상승 구간의 최대 속도 지점 → 거기서 뒤로 걸어가며 리프트 시작점을 찾는다
    thr = max(v_start, 0.15 * float(np.nanmax(vy[: i_top + 1])) if i_top > 0 else v_start)
    i_vpeak = int(np.argmax(vy[: i_top + 1])) if i_top > 0 else 0
    i = i_vpeak
    while i > 0 and vy[i] > thr:
        i -= 1
    ph["lift_off"] = int(i)
    start = ph["lift_off"]

    vy_pull = vy[start : i_top + 1]

    # 1차 풀 정점 / 전환 저점 / 2차 풀 정점
    if len(vy_pull) >= 7:
        prom = max(0.05, 0.12 * float(np.nanmax(vy_pull)))
        if _HAS_SCIPY:
            peaks, _ = find_peaks(vy_pull, prominence=prom)
        else:
            peaks = np.array([k for k in range(1, len(vy_pull) - 1)
                              if vy_pull[k] > vy_pull[k - 1] and vy_pull[k] > vy_pull[k + 1]])
        i_second = int(np.argmax(vy_pull))
        ph["second_pull_peak"] = start + i_second
        earlier = [int(p) for p in peaks if p < i_second - 2]
        if earlier:
            i_first = earlier[0]
            ph["first_pull_peak"] = start + i_first
            seg = vy_pull[i_first : i_second + 1]
            ph["transition"] = start + i_first + int(np.argmin(seg)) if len(seg) > 2 else None
        else:
            ph["first_pull_peak"] = None
            ph["transition"] = None
    else:
        ph["second_pull_peak"] = start + int(np.argmax(vy_pull)) if len(vy_pull) else None
        ph["first_pull_peak"] = None
        ph["transition"] = None

    # 캐치: 최고점 이후 하강이 끝나고 속도가 다시 0 근처로 안정되는 지점
    catch, descended = None, False
    for k in range(i_top + 1, n):
        if vy[k] < -v_start:
            descended = True
        elif descended and abs(vy[k]) < v_start:
            catch = k
            break
    ph["catch"] = int(catch) if catch is not None else int(n - 1)
    return ph


# ----------------------------------------------------------------------------
# 바패스 유형 분류
# ----------------------------------------------------------------------------
def classify_bar_path(df: pd.DataFrame, phases: dict, tol_m: float = 0.015) -> dict:
    """
    역도 바패스 고전 분류(Baumann/Garhammer):
      Type 1 — 시작 직후 몸쪽(뒤)으로 당겨졌다가 2차 풀에서 앞으로 넘어간 뒤 다시 뒤로 캐치 (S자, 가장 흔함)
      Type 2 — 시작 직후 앞으로 나갔다가 몸쪽으로 되돌아와 시작선 뒤에서 캐치 (역S자)
      Type 3 — 시종일관 몸쪽으로만 이동, 시작선을 앞으로 넘지 않음
    (+x = 리프터 앞쪽, -x = 리프터 몸쪽/뒤쪽)
    """
    i0, i_top = phases["lift_off"], phases["max_height"]
    i_catch = phases.get("catch") or len(df) - 1
    x = df["x_m"].to_numpy() - df["x_m"].to_numpy()[i0]

    pull = x[i0:i_top + 1]
    if len(pull) < 3:
        return {"type": "판정 불가", "detail": "추적 구간이 너무 짧습니다."}

    early = pull[: max(2, len(pull) // 3)]
    fwd_max = float(np.max(pull))
    back_max = float(np.min(pull))
    x_catch = float(x[i_catch])
    early_mean = float(np.mean(early))

    if early_mean < -tol_m and fwd_max > tol_m:
        t, desc = "Type 1", "몸쪽으로 당겼다가 2차 풀에서 앞으로 넘어간 뒤 다시 몸쪽에서 받는 전형적 S자 궤적"
    elif early_mean > tol_m and x_catch < tol_m:
        t, desc = "Type 2", "초반에 바가 앞으로 밀렸다가 몸쪽으로 되돌아온 궤적"
    elif fwd_max <= tol_m:
        t, desc = "Type 3", "시작선을 앞으로 넘지 않고 계속 몸쪽으로만 이동한 궤적"
    else:
        t, desc = "혼합형", "전형적 세 유형에 뚜렷하게 들어맞지 않는 궤적"

    return {
        "type": t,
        "detail": desc,
        "forward_max_m": fwd_max,
        "backward_max_m": back_max,
        "x_at_top_m": float(x[i_top]),
        "x_at_catch_m": x_catch,
    }


# ----------------------------------------------------------------------------
# 종합 지표
# ----------------------------------------------------------------------------
def summarize(df: pd.DataFrame, phases: dict, path_info: dict, fps: float) -> dict:
    i0 = phases["lift_off"]
    i_top = phases["max_height"]
    i_catch = phases.get("catch") or len(df) - 1

    x = df["x_m"].to_numpy()
    y = df["y_m"].to_numpy()
    vy = df["vy"].to_numpy()
    t = df["t"].to_numpy()

    seg = slice(i0, i_catch + 1)
    path_len = float(np.sum(np.hypot(np.diff(x[seg]), np.diff(y[seg]))))
    vertical_rise = float(y[i_top] - y[i0])

    out = {
        "총 프레임 수": int(len(df)),
        "프레임레이트(fps)": round(float(fps), 2),
        "리프트 소요시간(s)": round(float(t[i_catch] - t[i0]), 3),
        "최대 높이(상승량, m)": round(vertical_rise, 3),
        "최대 높이 도달 시간(s)": round(float(t[i_top] - t[i0]), 3),
        "최대 수직속도(m/s)": round(float(np.max(vy[i0:i_top + 1])) if i_top > i0 else float(np.max(vy)), 3),
        "평균 상승 수직속도(m/s)": round(float(np.mean(vy[i0:i_top + 1])) if i_top > i0 else 0.0, 3),
        "수평 변위 폭(loop width, m)": round(float(np.max(x[seg]) - np.min(x[seg])), 3),
        "몸쪽 최대 이동(m)": round(abs(path_info.get("backward_max_m", 0.0)), 3),
        "앞쪽 최대 이동(m)": round(max(0.0, path_info.get("forward_max_m", 0.0)), 3),
        "캐치 위치(시작선 대비, m)": round(path_info.get("x_at_catch_m", 0.0), 3),
        "바 드롭(최고점→캐치, m)": round(float(y[i_top] - y[i_catch]), 3),
        "경로 효율(경로길이/수직상승)": round(path_len / vertical_rise, 3) if vertical_rise > 0.01 else None,
        "바패스 유형": path_info.get("type", "-"),
    }

    if phases.get("first_pull_peak") is not None:
        out["1차 풀 최대속도(m/s)"] = round(float(vy[phases["first_pull_peak"]]), 3)
    if phases.get("transition") is not None:
        out["전환 구간 최저속도(m/s)"] = round(float(vy[phases["transition"]]), 3)
    if phases.get("second_pull_peak") is not None:
        out["2차 풀 최대속도(m/s)"] = round(float(vy[phases["second_pull_peak"]]), 3)
    return out


# ----------------------------------------------------------------------------
# 자동 해석 문장
# ----------------------------------------------------------------------------
def interpret(summary: dict, path_info: dict, phases: dict, df: pd.DataFrame) -> list[str]:
    msgs: list[str] = []
    rise = summary.get("최대 높이(상승량, m)") or 0.0
    loop = summary.get("수평 변위 폭(loop width, m)") or 0.0
    fwd = summary.get("앞쪽 최대 이동(m)") or 0.0
    catch_x = summary.get("캐치 위치(시작선 대비, m)") or 0.0
    eff = summary.get("경로 효율(경로길이/수직상승)")

    msgs.append(
        f"**바패스 유형: {path_info.get('type','-')}** — {path_info.get('detail','')}"
    )

    if rise > 0:
        ratio = loop / rise
        if ratio < 0.12:
            msgs.append(f"수평 변위 폭이 상승 높이의 {ratio*100:.0f}% 로 **좁고 효율적인 궤적입니다**. 바가 몸에 가깝게 유지되었습니다.")
        elif ratio < 0.22:
            msgs.append(f"수평 변위 폭이 상승 높이의 {ratio*100:.0f}% 입니다. 숙련자 기준(약 10~20%) 범위에 들어옵니다.")
        else:
            msgs.append(f"수평 변위 폭이 상승 높이의 {ratio*100:.0f}% 로 **다소 큽니다**. 바가 몸에서 멀어지는 구간이 있는지 궤적 그래프의 앞쪽 돌출부를 확인해 보세요.")

    if fwd > 0.06:
        msgs.append(f"2차 풀 구간에서 바가 시작선보다 앞쪽으로 최대 {fwd*100:.1f}cm 이동했습니다. 힙 컨택이 과도하거나 무게중심이 앞으로 쏠렸을 가능성이 있습니다.")

    if catch_x < -0.005:
        msgs.append(f"캐치 지점이 시작선보다 {abs(catch_x)*100:.1f}cm 몸쪽(뒤)입니다. 지지면 안쪽에서 받는 안정적인 형태입니다.")
    elif catch_x > 0.02:
        msgs.append(f"캐치 지점이 시작선보다 {catch_x*100:.1f}cm 앞쪽입니다. 앞으로 끌려가며 받는 패턴으로 **실패 위험이 큰 신호입니다**.")

    v2 = summary.get("2차 풀 최대속도(m/s)")
    v1 = summary.get("1차 풀 최대속도(m/s)")
    if v1 is not None and v2 is not None:
        if v2 > v1:
            msgs.append(f"1차 풀 {v1:.2f} m/s → 2차 풀 {v2:.2f} m/s 로 속도가 증가했습니다. 가속 구조가 교과서적인 형태입니다.")
        else:
            msgs.append(f"1차 풀({v1:.2f} m/s)이 2차 풀({v2:.2f} m/s)보다 빠릅니다. 초반에 너무 급하게 당겨 2차 풀에서 추가 가속을 만들지 못한 패턴입니다.")

    vt = summary.get("전환 구간 최저속도(m/s)")
    if vt is not None and v2:
        drop = (v2 - vt) / v2 * 100 if v2 else 0
        if drop > 40:
            msgs.append(f"전환(더블 니 벤드) 구간에서 수직속도가 최대치 대비 {drop:.0f}% 까지 떨어졌습니다. 전환이 길어지면 2차 풀의 신전 반사를 활용하기 어렵습니다.")

    if eff is not None:
        if eff < 1.05:
            msgs.append(f"경로 효율 {eff:.3f} — 거의 수직에 가까운 경로입니다.")
        elif eff > 1.2:
            msgs.append(f"경로 효율 {eff:.3f} — 수직 상승량 대비 실제 이동 경로가 길어 불필요한 수평 움직임이 있습니다.")

    msgs.append("_참고: 폼롤러 등 가벼운 도구로 대체한 경우 관성이 작아 수평 흔들림이 크게 나타납니다. "
              "그때는 절대값보다 궤적의 '모양'과 국면 구분에 초점을 두고 해석하세요._")
    return msgs


# ----------------------------------------------------------------------------
# 종목별 분석 — 반복 분할과 VBT 지표
# ----------------------------------------------------------------------------
LIFT_PRESETS: dict[str, dict] = {
    "인상 (스내치)":          {"mode": "single",     "min_rom": 0.40},
    "용상 (클린 앤드 저크)":   {"mode": "clean_jerk", "min_rom": 0.25},
    "스쿼트":                {"mode": "reps",       "min_rom": 0.25},
    "데드리프트":             {"mode": "reps",       "min_rom": 0.25},
    "밀리터리 프레스":         {"mode": "reps",       "min_rom": 0.25},
    "벤치프레스":             {"mode": "reps",       "min_rom": 0.12},
    "기타 (단일 리프트)":      {"mode": "single",     "min_rom": 0.15},
}

WEIGHTLIFTING_MODES = ("single", "clean_jerk")


def segment_concentric(df: pd.DataFrame, min_rom: float = 0.2,
                       v_thresh: float = 0.12, gap_s: float = 0.12) -> list[dict]:
    """
    수직 속도에서 구심성(들어 올리는) 구간을 잘라낸다.

    속도가 임계값을 넘는 구간을 찾고, 짧은 끊김은 하나로 잇는다.
    그런 다음 속도가 0을 지나는 지점까지 양쪽으로 넓혀 실제 가동범위 전체를 담는다.
    상승량이 min_rom 보다 작은 구간은 반동·자세 고치기 등으로 보고 버린다.
    """
    if df.empty:
        return []
    vy = df["vy"].to_numpy()
    y = df["y_m"].to_numpy()
    t = df["t"].to_numpy()
    n = len(df)
    dt = float(np.median(np.diff(t))) if n > 2 else 1 / 60.0
    gap_frames = max(1, int(round(gap_s / max(dt, 1e-6))))

    up = vy > v_thresh
    runs: list[list[int]] = []
    i = 0
    while i < n:
        if up[i]:
            j = i
            while j + 1 < n and up[j + 1]:
                j += 1
            if runs and i - runs[-1][1] <= gap_frames:
                runs[-1][1] = j                 # 짧은 끊김은 이어 붙인다
            else:
                runs.append([i, j])
            i = j + 1
        else:
            i += 1

    out: list[dict] = []
    for a, b in runs:
        # 속도가 0을 지나는 지점까지 넓혀 가동범위 전체를 담는다
        s = a
        while s > 0 and vy[s - 1] > 0:
            s -= 1
        e = b
        while e < n - 1 and vy[e + 1] > 0:
            e += 1
        rom = float(y[e] - y[s])
        if rom < min_rom or e <= s:
            continue
        seg = vy[s:e + 1]
        out.append({
            "start": int(s), "end": int(e),
            "t_start": float(t[s]), "t_end": float(t[e]),
            "duration": float(t[e] - t[s]),
            "rom": rom,
            "v_mean": float(np.mean(seg)),       # 평균 구심성 속도 (VBT 표준 지표)
            "v_peak": float(np.max(seg)),
            "y_start": float(y[s]), "y_top": float(y[e]),
        })
    return out


def analyze_reps(df: pd.DataFrame, reps: list[dict]) -> pd.DataFrame:
    """반복별 지표 표를 만든다. 속도 손실률은 1회차 대비로 계산한다."""
    if not reps:
        return pd.DataFrame()
    x = df["x_m"].to_numpy()
    v1 = reps[0]["v_mean"] or 1e-9
    recs = []
    for k, r in enumerate(reps, start=1):
        seg_x = x[r["start"]:r["end"] + 1]
        recs.append({
            "회차": k,
            "시작(s)": round(r["t_start"], 2),
            "소요(s)": round(r["duration"], 2),
            "가동범위(cm)": round(r["rom"] * 100, 1),
            "평균 구심성 속도(m/s)": round(r["v_mean"], 3),
            "최대 속도(m/s)": round(r["v_peak"], 3),
            "수평 변위 폭(cm)": round(float(seg_x.max() - seg_x.min()) * 100, 1),
            "속도 손실(%)": round((1 - r["v_mean"] / v1) * 100, 1),
        })
    return pd.DataFrame(recs)


def split_clean_jerk(df: pd.DataFrame, min_rom: float = 0.25) -> dict:
    """
    용상 영상을 클린과 저크로 나눈다.

    바닥에서 어깨까지(클린), 어깨에서 머리 위까지(저크) 두 번의 큰 상승이 나타난다.
    상승량이 큰 두 구간을 시간 순서대로 집어 클린·저크로 본다.
    저크 직전의 하강(딥) 깊이도 함께 잰다.
    """
    segs = segment_concentric(df, min_rom=min_rom)
    if len(segs) < 2:
        return {"ok": False, "segments": segs,
                "reason": "큰 상승 구간을 두 개 찾지 못했습니다."}

    top2 = sorted(segs, key=lambda r: r["rom"], reverse=True)[:2]
    clean, jerk = sorted(top2, key=lambda r: r["start"])

    # 저크 직전 딥: 클린 최고점 이후 저크 시작 전까지의 최저점
    y = df["y_m"].to_numpy()
    lo, hi = clean["end"], jerk["start"]
    dip = None
    if hi > lo + 1:
        k = int(np.argmin(y[lo:hi + 1])) + lo
        dip = {"index": k, "depth": float(y[lo] - y[k])}

    return {"ok": True, "clean": clean, "jerk": jerk, "dip": dip, "segments": segs}


def summarize_rep_set(reps: list[dict]) -> dict:
    """세트 전체 요약 (VBT)."""
    if not reps:
        return {}
    v = np.array([r["v_mean"] for r in reps])
    rom = np.array([r["rom"] for r in reps])
    return {
        "반복 횟수": len(reps),
        "1회차 평균 구심성 속도(m/s)": round(float(v[0]), 3),
        "마지막 회차 평균 구심성 속도(m/s)": round(float(v[-1]), 3),
        "세트 평균 속도(m/s)": round(float(v.mean()), 3),
        "최대 속도 손실(%)": round(float((1 - v.min() / v[0]) * 100), 1),
        "가동범위 평균(cm)": round(float(rom.mean() * 100), 1),
        "가동범위 변동(cm)": round(float(rom.std() * 100), 1),
    }


def interpret_rep_set(summary: dict, reps: list[dict]) -> list[str]:
    """세트 단위 자동 해석."""
    if not summary or not reps:
        return []
    msgs = [f"**{summary['반복 횟수']}회**를 검출했습니다. "
            f"1회차 {summary['1회차 평균 구심성 속도(m/s)']:.2f} m/s → "
            f"마지막 {summary['마지막 회차 평균 구심성 속도(m/s)']:.2f} m/s"]
    loss = summary["최대 속도 손실(%)"]
    if loss >= 30:
        msgs.append(f"속도 손실이 **{loss:.0f}%** 입니다. 일반적으로 30%를 넘으면 "
                    "피로가 크게 누적된 구간으로 보며, 근비대보다 피로 축적이 커집니다.")
    elif loss >= 20:
        msgs.append(f"속도 손실 **{loss:.0f}%** — 근비대 목적에서 흔히 쓰는 20~30% 범위입니다.")
    elif loss >= 10:
        msgs.append(f"속도 손실 **{loss:.0f}%** — 근력·파워 목적의 저피로 구간입니다.")
    else:
        msgs.append(f"속도 손실이 **{loss:.0f}%** 로 작습니다. 여유가 남은 세트입니다.")

    var = summary["가동범위 변동(cm)"]
    if var > 5:
        msgs.append(f"회차별 가동범위 편차가 **{var:.1f} cm** 입니다. "
                    "뒤로 갈수록 깊이가 얕아지지 않았는지 확인해 보세요.")
    msgs.append("_평균 구심성 속도는 속도 기반 훈련(VBT)에서 부하·피로를 가늠하는 표준 지표입니다. "
                "절대값은 종목·개인차가 크므로 같은 사람의 세트 간 비교에 쓰는 것이 적절합니다._")
    return msgs
