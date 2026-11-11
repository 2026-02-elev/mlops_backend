"""⑤ 잔여 수명을 Ren 데이터로 학습·평가한다 (GPU 필요 없음, 오프라인용).

    python -m scripts.train_rul --cycles data/ren/cycles.csv --out reports_rul
    MODEL_DIR=models python -m scripts.train_rul --cycles ... --register      # 저장소에 등록 (승격은 --promote)

하는 일
    1. 수명 끝 기준별로 기준에 닿은 셀 수와 EOL 사이클 분포 (기준을 정한 근거)
    2. 셀 단위 5겹 교차검증: GPR vs 기준선 두 개 (평균적인 셀, 최근 기울기 연장).
       설정 네 가지 비교: 사이클 특징 유무 × 미도달 셀(1만 사이클 안에 기준에 안 닿은 셀) 외삽 학습 유무
    3. 배치 단위 교차검증 (한 배치를 통째로 빼고 학습): 충전 방식이 다른 배치(batch2)에도 맞는지 (최종 설정으로)
    4. 최종 모델 학습 (셀 80% 학습 / 20% 검증, --use-cycle·--include-censored로 설정), 보고서 report.md, report.json
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.pipelines import rul

THRESHOLDS = [0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90]


def eol_table(cells: dict) -> list[dict]:
    rows = []
    for th in THRESHOLDS:
        e = np.array([x for x in (rul.eol_cycle(c, th) for c in cells.values()) if x is not None])
        rows.append({"eol_soh": th, "cells_reached": int(e.size), "cells_total": len(cells),
                     "eol_p10": float(np.percentile(e, 10)) if e.size else None,
                     "eol_p50": float(np.percentile(e, 50)) if e.size else None,
                     "eol_p90": float(np.percentile(e, 90)) if e.size else None})
    return rows


def soh_profile(cells: dict) -> list[dict]:
    out = []
    for c in (10, 100, 300, 500, 1000, 2000, 3000, 5000, 7000, 10000):
        vals = []
        for cell in cells.values():
            soh = rul._smooth(cell["cap"] / rul._baseline(cell["cap"]), rul.SMOOTH_K)
            vals.append(soh[min(np.searchsorted(cell["cycle"], c), len(soh) - 1)])
        out.append({"cycle": c, "soh_p50": round(float(np.median(vals)), 4),
                    "soh_p10": round(float(np.percentile(vals, 10)), 4), "soh_p90": round(float(np.percentile(vals, 90)), 4)})
    return out


def batch_summary(cells: dict, eol_soh: float) -> dict:
    out = {}
    for b in sorted({cid.split("_")[0] for cid in cells}):
        cs = {k: v for k, v in cells.items() if k.startswith(b + "_")}
        final = [float(np.median(c["cap"][-50:]) / rul._baseline(c["cap"])) for c in cs.values()]
        esr = [float(np.median(c["esr"][-50:]) / rul._baseline(c["esr"])) for c in cs.values()]
        eols = [rul.eol_cycle(c, eol_soh) for c in cs.values()]
        reached = [e for e in eols if e is not None]
        out[b] = {"cells": len(cs), "c0_median_f": round(float(np.median([rul._baseline(c["cap"]) for c in cs.values()])), 4),
                  "esr0_median_ohm": round(float(np.median([rul._baseline(c["esr"]) for c in cs.values()])), 4),
                  "final_soh_median": round(float(np.median(final)), 4), "final_esr_ratio_median": round(float(np.median(esr)), 3),
                  "reached_eol": len(reached), "eol_median": float(np.median(reached)) if reached else None}
    return out


def _f(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else (f"{x:,.0f}" if isinstance(x, float) and abs(x) >= 100 else str(x))


def report_md(info: dict) -> str:
    L = [f"# ⑤ 잔여 수명 Ren 학습 결과 ({info['created_at']})", "",
         f"- 데이터: `{info['cycles_csv']}` — 셀 {info['n_cells']}개, 사이클 {info['n_rows']:,}행",
         f"- 수명 끝 기준: 정전용량 {info['eol_soh']:.0%} (초기 {rul.BASELINE_N}사이클 중앙값 대비, {rul.SMOOTH_K}사이클 이동 평균)",
         f"- 최종 설정: {info['final_variant']} (특징 {info['final']['model']['features']})", "",
         "## 수명 끝 기준별 도달 셀", "", "| 기준 | 도달 셀 | EOL 사이클 10% / 50% / 90% |", "| --- | --- | --- |"]
    for r in info["eol_table"]:
        L.append(f"| {r['eol_soh']:.0%} | {r['cells_reached']} / {r['cells_total']} | "
                 f"{_f(r['eol_p10'])} / {_f(r['eol_p50'])} / {_f(r['eol_p90'])} |")
    L += ["", "## SOH 곡선 (셀 전체 중앙값, 10~90%)", "", "| 사이클 | SOH 중앙 | 10% | 90% |", "| --- | --- | --- | --- |"]
    for r in info["soh_profile"]:
        L.append(f"| {r['cycle']:,} | {r['soh_p50']:.3f} | {r['soh_p10']:.3f} | {r['soh_p90']:.3f} |")
    L += ["", "## 배치", "", "| 배치 | 셀 | 초기 정전용량 F | 초기 내부저항 Ω | 1만 사이클 SOH | 내부저항 비율 | EOL 도달 | EOL 중앙 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for b, s in info["batches"].items():
        L.append(f"| {b} | {s['cells']} | {s['c0_median_f']} | {s['esr0_median_ohm']} | {s['final_soh_median']} | "
                 f"{s['final_esr_ratio_median']} | {s['reached_eol']} | {_f(s['eol_median'])} |")
    L += ["", "## 교차검증 (남은 사이클 평균 절대 오차, 사이클)", "",
          "| 평가 | 표본 | GPR | 기준선: 평균적인 셀 | 기준선: 기울기 연장 | GPR 95% 구간 포함률 | 구간 폭 | 미도달 셀 조기 EOL 오판 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, cv in info["cv"].items():
        L.append(f"| {name} | {cv['samples']} | {cv['gpr']['mae_cycles']:,} | {cv['baseline_population']['mae_cycles']:,} | "
                 f"{cv['baseline_linear']['mae_cycles']:,} | {_f(cv['gpr']['coverage_95'], True)} | "
                 f"{cv['gpr']['mean_interval_width']:,} | {_f(cv['censored_early_eol_rate'], True)} |")
    L += ["", "실제 남은 사이클 구간별 GPR 오차:", ""]
    for name, cv in info["cv"].items():
        L.append(f"- {name}: {cv['gpr']['mae_by_true_rul']}")
    L += ["", "1만 사이클 안에 기준에 닿지 않은 셀(관측 끝까지 수명이 남은 셀)에서 수명 끝을 관측 끝보다 이르게 예측한 비율과 "
          "그때 적어도 얼마나 이르게 예측했는지(중앙값):", ""]
    for name, cv in info["cv"].items():
        L.append(f"- {name}: {_f(cv['censored_early_eol_rate'], True)} (점 {cv['censored_points']}개), "
                 f"최소 {_f(cv['censored_early_shortfall_median'])} 사이클 이르게")
    fm = info["final"]["metrics"]
    L += ["", "## 최종 모델", "",
          f"셀 {fm['n_train_cells']}개 학습 / {fm['n_val_cells']}개 검증, 검증 MAE {fm['val_mae_cycles']:,} 사이클, "
          f"95% 구간 포함률 {_f(fm['val_coverage_95'], True)}, 커널 `{info['final']['model']['kernel']}`", ""]
    if info.get("registered"):
        L += ["## 저장소 등록", "", f"- {info['registered']}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", required=True, help="scripts/ren_to_cycles.py가 만든 cycles.csv")
    ap.add_argument("--out", default="reports_rul")
    ap.add_argument("--eol-soh", type=float, default=rul.EOL_SOH)
    ap.add_argument("--use-cycle", action=argparse.BooleanOptionalAction, default=rul.DEFAULT_USE_CYCLE,
                    help="최종 모델에 사이클 특징을 넣는다 (기본 켬)")
    ap.add_argument("--include-censored", action=argparse.BooleanOptionalAction, default=rul.DEFAULT_INCLUDE_CENSORED,
                    help="최종 모델 학습에 미도달 셀을 외삽한 수명 끝으로 넣는다 (기본 켬)")
    ap.add_argument("--register", action="store_true", help="MODEL_DIR 저장소에 새 버전으로 등록")
    ap.add_argument("--promote", action="store_true", help="등록 후 게이트를 통과하면 운영으로 승격")
    a = ap.parse_args()

    cells = rul.load_ren(a.cycles)
    info = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cycles_csv": a.cycles,
            "n_cells": len(cells), "n_rows": int(sum(len(c["cycle"]) for c in cells.values())), "eol_soh": a.eol_soh}
    info["eol_table"] = eol_table(cells)
    info["soh_profile"] = soh_profile(cells)
    info["batches"] = batch_summary(cells, a.eol_soh)
    print("기준별 도달:", [(r["eol_soh"], r["cells_reached"]) for r in info["eol_table"]], flush=True)

    cv = {}
    variants = [("셀 5겹", False, False), ("셀 5겹 + 사이클 특징", True, False),
                ("셀 5겹 + 미도달 셀 외삽", False, True), ("셀 5겹 + 사이클 특징 + 미도달 셀 외삽", True, True)]
    for name, use_cycle, cens in variants:
        cv[name] = rul.evaluate_cv(cells, a.eol_soh, use_cycle=use_cycle, include_censored=cens)
        print(name, cv[name]["gpr"]["mae_cycles"], cv[name]["gpr"]["coverage_95"], "미도달 조기",
              cv[name]["censored_early_eol_rate"], cv[name]["censored_early_shortfall_median"], flush=True)
    final_name = next(n for n, u, c in variants if u == a.use_cycle and c == a.include_censored)
    name = "배치 단위 (한 배치 통째로 빼기), 최종 설정"
    cv[name] = rul.evaluate_cv(cells, a.eol_soh, use_cycle=a.use_cycle, include_censored=a.include_censored,
                               group_of=lambda c: c.split("_")[0])
    print(name, cv[name]["gpr"], [f["mae_cycles"] for f in cv[name]["per_fold"]], flush=True)
    info["cv"] = cv
    info["final_variant"] = final_name

    res = rul.train({"cycles_csv": a.cycles, "eol_soh": a.eol_soh, "use_cycle": a.use_cycle,
                     "include_censored": a.include_censored})
    best_cv = cv[final_name]
    res["metrics"].update({"cv_mae_cycles": best_cv["gpr"]["mae_cycles"], "cv_coverage_95": best_cv["gpr"]["coverage_95"],
                           "cv_baseline_population_mae": best_cv["baseline_population"]["mae_cycles"],
                           "cv_baseline_linear_mae": best_cv["baseline_linear"]["mae_cycles"]})
    res["data_range"].update({"source": "figshare SCs 10.6084/m9.figshare.11522082 (CC BY 4.0)"})
    info["final"] = {k: v for k, v in res.items() if k != "extra_files"}

    if a.register:
        from app.core import gate, registry
        m = registry.register("rul", res["model"], res["metrics"], res["input_spec"], res["data_range"],
                              res["extra_files"])
        decision = gate.evaluate("rul", m["version"])
        promoted = bool(a.promote and decision["passed"])
        if promoted:
            registry.promote("rul", m["version"])
        info["registered"] = (f"rul {m['version']} 게이트 {'통과' if decision['passed'] else '탈락 ' + str(decision['reasons'])}"
                              + (", 운영 승격" if promoted else ""))

    out = Path(a.out) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text(report_md(info), encoding="utf-8")
    (out / "model.json").write_text(json.dumps(res["model"], ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "model.pkl").write_bytes(res["extra_files"]["model.pkl"])
    print(f"보고서: {out / 'report.md'}")


if __name__ == "__main__":
    main()
