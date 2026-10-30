"""팩 보정: 리그(팩)마다 다른 셀 정전용량 비율을 정상 충·방전 데이터로 구한다.

②는 "셀 k의 전압 변화 ≈ 다른 셀 평균 변화"를 기준으로 본다. 그런데 셀마다 정전용량이 조금씩 달라서
같은 전하가 들어가도 정전용량이 작은 셀은 더 많이 변한다. 이 비율을 모르면 정상인 셀을 이상으로 본다.

    셀 이득 g_k = (1 / r_k) / 다른 셀들의 (1 / r_j) 평균        r_k = 상대 정전용량 (④ 열화 추정, C_k / 평균 C)

g_k는 ④와 같은 방식으로 전류 없이 구한다. 리그에 처음 설치할 때(셀이 건강할 때) 정상 충·방전 몇 번으로 한 번 구해 두고,
② pack_normalized 모델이 이 값을 곱해서 판단한다. 그래서 ② 모델 하나를 여러 리그에 쓸 수 있다.
"""
import numpy as np

from app.core import telemetry
from app.pipelines import degradation

MIN_SEGMENTS = 2      # 보정에 쓸 깨끗한 충·방전 구간 최소 개수


def gains_from_relcap(rel) -> list[float]:
    inv = 1.0 / np.asarray(rel, dtype=float)
    return [round(float(inv[k] / np.delete(inv, k).mean()), 5) for k in range(len(inv))]


def _clean(run: dict, row: dict) -> bool:
    """그 구간에 고장 라벨·센서 고장이 없는지 (실측처럼 라벨이 없으면 정상으로 본다)."""
    sl = (run["t"] >= row["t_start"]) & (run["t"] <= row["t_end"])
    if run["label"] is not None and run["label"][sl].any():
        return False
    return bool(telemetry.usable(run)[sl].all())


def estimate(runs: list[dict], min_segments: int = MIN_SEGMENTS) -> dict | None:
    """정상 충·방전 구간들의 상대 정전용량 중앙값으로 셀 이득을 구한다. 구간이 부족하면 None."""
    rel = {k: [] for k in range(1, 5)}
    segments = set()
    for run in runs:
        for row in degradation.estimate(run):
            if _clean(run, row):
                rel[row["cell"]].append(row["rel_capacitance"])
                segments.add((run["run_id"], row["t_start"]))
    if len(segments) < min_segments:
        return None
    r = [float(np.median(rel[k])) for k in range(1, 5)]
    return {"cell_gain": gains_from_relcap(r), "rel_capacitance": [round(x, 4) for x in r],
            "segments": len(segments), "method": "relative_capacitance_median"}


def oracle(run: dict) -> dict | None:
    """합성 데이터의 실제 정전용량으로 만든 보정 (평가에서 '보정이 완벽하면'의 상한선)."""
    c = run["params"].get("capacitance_f")
    if not isinstance(c, list) or len(c) != 4:
        return None
    r = np.asarray(c) / np.mean(c)
    return {"cell_gain": gains_from_relcap(r), "rel_capacitance": r.round(4).tolist(), "method": "oracle"}


def attach(runs: list[dict], mode: str = "estimated") -> dict:
    """run마다 팩 보정을 붙인다 (합성 데이터는 run마다 팩이 다를 수 있으므로 run별로).
    mode: estimated(그 run의 깨끗한 구간으로 추정, 구간 1개도 허용) / oracle(실제 정전용량) / none.
    추정할 구간이 없으면 보정 없이(이득 1) 둔다. 몇 개가 보정됐는지 돌려준다."""
    counts = {"calibrated": 0, "fallback": 0}
    for run in runs:
        cal = None
        if mode == "estimated":
            cal = estimate([run], min_segments=1)
        elif mode == "oracle":
            cal = oracle(run)
        run["calibration"] = cal
        counts["calibrated" if cal else "fallback"] += 1
    return counts
