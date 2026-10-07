"""④ 열화 추세: 구간마다 셀별 정전용량(F)과 내부저항(Ω)을 추정한다.

② 잔차 모델과 같은 등가회로 회귀를 짧은 구간마다 다시 풀면 계수가 곧 물리값이다.
    a ≈ -dt / 정전용량   →  정전용량 = -dt / a
    b ≈ -내부저항        →  내부저항 = -b
이 추정값의 시간 변화가 열화 추세이고, ⑤ 잔여 수명의 입력이 된다 (Ren SCs 데이터와 같은 지표).

학습하는 모델이 아니라 추정기라서 /train이 아니라 /predict/degradation에서 바로 계산한다.
"""
import numpy as np

from app.pipelines.residual import design

MIN_CURRENT_STD = 0.01   # 구간 안 전류 변화가 이보다 작으면 정전용량을 믿을 수 없다 [A]
MIN_CURRENT_STEPS = 3    # 전류가 계단처럼 바뀐 횟수가 이보다 적으면 내부저항을 믿을 수 없다
STEP_SIZE = 0.01         # 이 이상 바뀌면 전류 계단으로 센다 [A]


def estimate(d: dict, window_s: float = 120.0) -> list[dict]:
    """구간별·셀별 추정값 목록. 믿을 수 없는 구간은 값을 None으로 둔다."""
    X, y = design(d)
    dt = float(d["dt"])
    n = int(window_s / dt)
    rows = []
    for start in range(0, len(y) - n + 1, n):
        sl = slice(start, start + n)
        current = d["current"][start + 1:start + 1 + n]
        reliable = current.std() > MIN_CURRENT_STD and (np.abs(np.diff(current)) > STEP_SIZE).sum() >= MIN_CURRENT_STEPS
        for c in range(y.shape[1]):
            cap = esr = None
            if reliable:
                beta, *_ = np.linalg.lstsq(X[sl, c], y[sl, c], rcond=None)
                if beta[0] < 0:
                    cap = round(float(-dt / beta[0]), 4)
                esr = round(float(-beta[1]), 5)
            rows.append({"t_start": float(d["ts"][start]), "cell": c, "capacitance_f": cap, "esr_ohm": esr})
    return rows


def trend(rows: list[dict], cell: int) -> dict:
    """한 셀의 추이와 첫 구간 대비 변화율(%)."""
    points = [r for r in rows if r["cell"] == cell]
    base = next((r for r in points if r["capacitance_f"] and r["esr_ohm"]), None)
    for r in points:
        r["soh_pct"] = round(100 * r["capacitance_f"] / base["capacitance_f"], 2) if base and r["capacitance_f"] else None
        r["esr_change_pct"] = round(100 * (r["esr_ohm"] / base["esr_ohm"] - 1), 2) if base and r["esr_ohm"] else None
    latest = next((r for r in reversed(points) if r["capacitance_f"]), None)
    return {"points": points, "latest": latest}
