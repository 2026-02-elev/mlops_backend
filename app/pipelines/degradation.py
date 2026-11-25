"""④ 열화 추세: 충전·방전 구간마다 셀별 정전용량과 내부저항을 추정한다. 학습이 아니라 추정이다.

전류가 없어도 되는 상대값 (INA219 미확보 대응)
    직렬이라 한 구간 동안 네 셀에 같은 전하 Q가 들어간다. 정전용량은 ΔV_k = Q / C_k 이므로
        상대 정전용량 C_k / 평균 C = 평균 ΔV / ΔV_k
    구간 첫 줄(전환 순간)은 빼고 두 번째 줄부터 마지막 줄까지의 ΔV를 쓴다 (내부저항 전압 강하가 상쇄됨).
    내부저항은 상태가 바뀌는 순간의 전압 점프에서 정전용량 몫(구간 기울기 × 1초)을 뺀 값으로 비교한다.
        상대 내부저항 = 셀 점프 / 네 셀 평균 점프
팩 전류가 있으면 절대값도 낸다
    정전용량 = ∫I dt / ΔV_k [F],  내부저항 = (점프 - 기울기 × Δt) / ΔI [Ω]
믿을 수 없는 구간(너무 짧거나 전압 변화가 작음)은 건너뛴다.
"""
import numpy as np

from app.core import telemetry

MIN_SEG_S = 10.0
MIN_DV = 0.03          # 구간 평균 전압 변화가 이보다 작으면 정전용량을 믿을 수 없다 [V]
MIN_JUMP_MV = 3.0      # 평균 점프가 이보다 작으면 내부저항 비교를 하지 않는다


def _segments(reg):
    out, k = [], 0
    while k < len(reg):
        j = k
        while j + 1 < len(reg) and reg[j + 1] == reg[k]:
            j += 1
        if reg[k] != 0:
            out.append((k, j, int(reg[k])))
        k = j + 1
    return out


def _jump(run, s, slope):
    """s-1 → s 전환 순간의 셀별 점프에서 정전용량 몫을 뺀 값 [V]."""
    if s < 1 or np.isnan(run["v"][s]).any() or np.isnan(run["v"][s - 1]).any():
        return None
    dt = run["t"][s] - run["t"][s - 1]
    return (run["v"][s] - run["v"][s - 1]) - slope * dt


def estimate(run: dict) -> list[dict]:
    reg = telemetry.regime(run["charge"], run["discharge"])
    rows = []
    for s, e, r in _segments(reg):
        a, b = s + 1, e
        if b <= a or run["t"][b] - run["t"][a] < MIN_SEG_S:
            continue
        if np.isnan(run["v"][a]).any() or np.isnan(run["v"][b]).any():
            continue
        dv = run["v"][b] - run["v"][a]
        if abs(dv.mean()) < MIN_DV or (np.sign(dv) != np.sign(dv.mean())).any():
            continue
        rel_cap = dv.mean() / dv
        slope = dv / (run["t"][b] - run["t"][a])
        cur = run["i"][a:b + 1]
        cap_abs = None
        if np.mean(np.isfinite(cur)) >= 0.8:
            tt = run["t"][a:b + 1]
            ok = np.isfinite(cur)
            q = float(np.trapezoid(cur[ok], tt[ok])) if hasattr(np, "trapezoid") else float(np.trapz(cur[ok], tt[ok]))
            cap_abs = q / dv
        jumps = []
        j1 = _jump(run, s, slope)                     # 휴지 → 부하
        if j1 is not None:
            jumps.append((j1, run["i"][s] - run["i"][s - 1]))
        if e + 1 < len(reg) and reg[e + 1] == 0:      # 부하 → 휴지
            j2 = _jump(run, e + 1, slope)
            if j2 is not None:
                jumps.append((-j2, run["i"][e] - run["i"][e + 1]))
        rel_esr = esr_abs = jump_mv = None
        if jumps:
            jm = np.mean([np.abs(j) for j, _ in jumps], axis=0) * 1000
            jump_mv = jm
            if jm.mean() >= MIN_JUMP_MV:
                rel_esr = jm / jm.mean()
            di = [abs(d) for _, d in jumps if np.isfinite(d) and abs(d) > 1e-3]
            if len(di) == len(jumps):
                esr_abs = jm / 1000 / np.mean(di)
        for k in range(len(dv)):
            rows.append({
                "run_id": run["run_id"], "t_start": round(float(run["t"][s]), 3), "t_end": round(float(run["t"][e]), 3),
                "start_at": telemetry.iso_at(run, s), "end_at": telemetry.iso_at(run, e),
                "regime": "charge" if r == 1 else "discharge", "cell": k + 1,
                "rel_capacitance": round(float(rel_cap[k]), 4),
                "capacitance_f": None if cap_abs is None else round(float(abs(cap_abs[k])), 4),
                "esr_jump_mv": None if jump_mv is None else round(float(jump_mv[k]), 2),
                "rel_esr": None if rel_esr is None else round(float(rel_esr[k]), 3),
                "esr_ohm": None if esr_abs is None else round(float(esr_abs[k]), 5),
            })
    return rows


def estimate_runs(runs: list[dict]) -> list[dict]:
    return [row for run in runs for row in estimate(run)]


def trend(rows: list[dict], cell: int) -> dict:
    """한 셀(1~4)의 추이. 절대 정전용량이 있으면 첫 구간 대비 %, 없으면 팩 평균 대비 %를 낸다."""
    points = [dict(r) for r in rows if r["cell"] == cell]
    base_c = next((r["capacitance_f"] for r in points if r["capacitance_f"]), None)
    base_e = next((r["esr_ohm"] or r["rel_esr"] for r in points if (r["esr_ohm"] or r["rel_esr"])), None)
    for r in points:
        r["soh_pct"] = (round(100 * r["capacitance_f"] / base_c, 2) if base_c and r["capacitance_f"]
                        else round(100 * r["rel_capacitance"], 2))
        e = r["esr_ohm"] or r["rel_esr"]
        r["esr_change_pct"] = round(100 * (e / base_e - 1), 2) if base_e and e else None
    return {"cell": cell, "basis": "absolute" if base_c else "relative_to_pack_mean",
            "points": points, "latest": points[-1] if points else None}


def repeatability(runs: list[dict]) -> dict:
    """정답 정전용량이 없는 실측용: 고장 라벨·제외 구간이 없는 충·방전 구간마다 같은 셀의 상대 정전용량이
    얼마나 같게 나오는지. 값이 일정하면 ④가 이 리그에서 안정적으로 동작한다는 뜻이다."""
    vals = {k: [] for k in range(1, 5)}
    segs = set()
    for run in runs:
        ok = telemetry.usable(run)
        for row in estimate(run):
            sl = (run["t"] >= row["t_start"]) & (run["t"] <= row["t_end"])
            if (run["label"] is not None and run["label"][sl].any()) or not ok[sl].all():
                continue
            vals[row["cell"]].append(row["rel_capacitance"])
            segs.add((run["run_id"], row["t_start"]))
    cells = []
    for k, v in vals.items():
        a = np.asarray(v)
        cells.append({"cell": k, "n": len(a),
                      "median": round(float(np.median(a)), 4) if len(a) else None,
                      "iqr": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 4) if len(a) else None,
                      "std": round(float(a.std()), 4) if len(a) else None})
    return {"segments": len(segs), "cells": cells}


def evaluate(runs: list[dict]) -> dict:
    """합성 run의 실제 정전용량(manifest 파라미터)과 비교한 상대 정전용량 오차."""
    errs, abs_errs = [], []
    for run in runs:
        true_c = run["params"].get("capacitance_f")
        if not isinstance(true_c, list) or len(true_c) != 4:
            continue
        true_rel = np.asarray(true_c) / np.mean(true_c)
        for row in estimate(run):
            errs.append(abs(row["rel_capacitance"] - true_rel[row["cell"] - 1]))
            if row["capacitance_f"]:
                abs_errs.append(abs(row["capacitance_f"] - true_c[row["cell"] - 1]) / true_c[row["cell"] - 1])
    return {"segments_x_cells": len(errs),
            "rel_capacitance_mae": round(float(np.mean(errs)), 4) if errs else None,
            "abs_capacitance_mape_pct": round(100 * float(np.mean(abs_errs)), 2) if abs_errs else None}
