"""② 잔차 + EWMA 학습. 정상 run으로만 계수를 맞추고(라벨 불필요), 고장 run은 평가에만 쓴다.

순서
  1. 정상 train run에서 상태(휴지·충전·방전·전환)별·셀별로 최소제곱 계수를 구한다 (edge_ref/residual.py의 식)
  2. 정상 val run의 잔차로 상태별·셀별 잔차 표준편차를 정한다
  3. EWMA λ 후보마다 임계값 = max(4, 정상 val run 최대 점수 × 1.2)로 두고, val 고장 run 탐지율이 가장 좋은 λ를 고른다
  4. test run으로 고장 종류별 탐지율·지연, 정상 run 오경보율을 낸다. 같은 이벤트에 대한 ① 고정 임계값(TRIP) 탐지율도 같이 낸다
  5. 엣지 기준 구현으로 test_vectors를 만들어 OTA 패키지에 넣는다

pack_normalized=true면 팩 보정(pipelines/calibration.py의 셀 이득)을 곱한 입력으로 학습한다.
팩마다 다른 셀 정전용량 비율을 보정값이 흡수하므로, 모델 하나를 여러 리그에 쓸 수 있다 (리그마다 보정값만 구함).
"""
import numpy as np

from app.core import data_client, telemetry
from app.edge_ref.residual import REGIMES, ResidualScorer, features, score_run, temp_deviation
from app.pipelines import calibration as pack_calibration
from app.pipelines import events

TEMP_BASE_LAMBDA = 1 / 300   # temp_mode=rise: 온도 편차 기준선 (시정수 약 5분)
TEMP_FAST_LAMBDA = 0.2       # temp_mode=rise: 상승 점수를 다듬는 짧은 EWMA (약 5초)
TEMP_MIN_STD_C = 0.02
LAMBDAS = [0.01, 0.02, 0.05, 0.1]
LAMBDAS_SLOW = [None, 0.005]   # 느린 EWMA (시정수 약 200초, 누설용). None이면 쓰지 않음
MIN_THRESHOLD = 4.0
THRESHOLD_MARGIN = 1.2
WARMUP_S = 30.0          # 시작 직후 EWMA가 자리 잡기 전 구간은 임계값 계산에서 뺀다
MIN_SAMPLES = 30         # 상태별 표본이 이보다 적으면 전체 상태를 합친 계수를 쓴다
N_TEST_VECTORS = 60
MAX_GAP_S = 2.5


def _good(run, use_current):
    ok = ~np.isnan(run["v"]).any(axis=1) & telemetry.usable(run)
    if use_current:
        ok &= ~np.isnan(run["i"])
    return ok


def _gain(run: dict, pack_normalized: bool):
    """ResidualScorer와 같은 규칙: pack_normalized면 run의 팩 보정, 없으면 이득 1."""
    if not pack_normalized:
        return None
    cal = run.get("calibration") or {}
    return np.asarray(cal.get("cell_gain") or [1.0] * run["v"].shape[1], dtype=float)


def design(run: dict, use_current: bool, pack_normalized: bool = False):
    """엣지 ResidualScorer와 같은 규칙으로 (상태, 입력 X (4,F), ΔV (4,)) 표본을 만든다."""
    ok = _good(run, use_current)
    reg = telemetry.regime(run["charge"], run["discharge"])
    gain = _gain(run, pack_normalized)
    rows = []
    for k in range(1, len(run["t"])):
        if not (ok[k] and ok[k - 1]) or run["t"][k] - run["t"][k - 1] > MAX_GAP_S:
            continue
        r = 3 if reg[k] != reg[k - 1] else int(reg[k])
        dv = run["v"][k] - run["v"][k - 1]
        if gain is not None:
            dv = dv / gain
        di = run["i"][k] - run["i"][k - 1] if use_current else 0.0
        rows.append((r, features(dv, run["v"][k - 1], run["i"][k], di, use_current), dv))
    return rows


def _stack(rows):
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4, 3)), np.zeros((0, 4))
    return (np.array([r for r, _, _ in rows]), np.stack([x for _, x, _ in rows]), np.stack([d for _, _, d in rows]))


def _temp_rise_std(runs, n_cells: int) -> list[float] | None:
    """temp_mode=rise의 표준편차: 엣지 ResidualScorer와 같은 순서로 (편차 - 느린 기준선)을 만들어 정상 run에서 잰다."""
    vals = []
    for run in runs:
        base = np.full(n_cells, np.nan)
        ok_run = telemetry.usable(run)
        for k in range(len(run["t"])):
            dev = temp_deviation(run["temp"][k])
            ok = np.isfinite(dev)
            base = np.where(ok & np.isnan(base), dev, base)
            if ok_run[k]:
                vals.append(np.where(ok, dev - base, np.nan))
            base = np.where(ok, (1 - TEMP_BASE_LAMBDA) * base + TEMP_BASE_LAMBDA * dev, base)
    if not vals or np.mean(np.isfinite(vals)) < 0.5:
        return None
    return np.maximum(np.nanstd(np.array(vals), axis=0), TEMP_MIN_STD_C).round(4).tolist()


def fit(train_runs, val_runs, use_current: bool, pack_normalized: bool = False, temp_mode: str = "level") -> dict:
    R, X, Y = _stack([row for run in train_runs for row in design(run, use_current, pack_normalized)])
    if len(R) < MIN_SAMPLES:
        raise ValueError(f"정상 학습 표본이 부족함 ({len(R)}개)")
    n_feat, n_cells = X.shape[2], X.shape[1]
    coef = np.zeros((len(REGIMES), n_cells, n_feat))
    for c in range(n_cells):
        pooled, *_ = np.linalg.lstsq(X[:, c], Y[:, c], rcond=None)
        for r in range(len(REGIMES)):
            m = R == r
            coef[r, c] = np.linalg.lstsq(X[m, c], Y[m, c], rcond=None)[0] if m.sum() >= MIN_SAMPLES else pooled

    Rv, Xv, Yv = _stack([row for run in val_runs for row in design(run, use_current, pack_normalized)])
    if len(Rv) < MIN_SAMPLES:
        Rv, Xv, Yv = R, X, Y
    resid = Yv - np.einsum("ncf,ncf->nc", Xv, coef[Rv])
    pooled_std = resid.std(axis=0)
    std = np.zeros((len(REGIMES), n_cells))
    for r in range(len(REGIMES)):
        m = Rv == r
        std[r] = resid[m].std(axis=0) if m.sum() >= 10 else pooled_std
    std = np.maximum(std, 1e-4)   # 양자화 때문에 0이 되는 경우 방지 (0.1 mV)

    temps = np.concatenate([run["temp"] for run in train_runs])
    temp_std = temp_offset = None
    if np.mean(~np.isnan(temps)) > 0.5:
        dev = np.full_like(temps, np.nan)
        for k in range(n_cells):
            others = np.nanmean(np.delete(temps, k, axis=1), axis=1)
            dev[:, k] = temps[:, k] - others
        temp_offset = np.nanmean(dev, axis=0).round(4).tolist()
        temp_std = np.maximum(np.nanstd(dev, axis=0), 0.05).round(4).tolist()
    temp_extra = {}
    if temp_mode == "rise":
        temp_std, temp_offset = _temp_rise_std(train_runs, n_cells), None
        temp_extra = {"temp_mode": "rise", "temp_base_lambda": TEMP_BASE_LAMBDA, "temp_fast_lambda": TEMP_FAST_LAMBDA}

    return {"type": "residual_xcell", "use_current": use_current, "pack_normalized": pack_normalized, **temp_extra,
            "features": ["dv_others", "v_prev", "bias"] + (["i", "di"] if use_current else []),
            "regimes": REGIMES, "coef": coef.round(8).tolist(),
            "residual_std_mv": (std * 1000).round(4).tolist(),
            "temp_std_c": temp_std, "temp_offset_c": temp_offset,
            "ewma_lambda": LAMBDAS[1], "ewma_lambda_slow": None, "threshold": MIN_THRESHOLD, "max_gap_s": MAX_GAP_S}


def _alarm(model, run):
    """경보 (T,4). 센서·통신 고장 구간의 경보는 셀 고장 판정이 아니므로 뺀다."""
    return score_run(model, run)["alarm"] & telemetry.usable(run)[:, None]


def _max_normal_score(model, runs):
    best = 0.0
    for run in runs:
        s = score_run(model, run)
        keep = (run["t"] - run["t"][0] >= WARMUP_S) & telemetry.usable(run)
        if keep.any():
            best = max(best, float(s["score"][keep].max()))
    return best


def target_recall(summ: dict, target_classes=None):
    """②가 맡은 고장 종류만의 이벤트 탐지율. target_classes가 없으면 전체."""
    if not target_classes:
        return summ["all"]["recall"]
    n = sum(summ[c]["events"] for c in target_classes)
    hit = sum(summ[c]["detected"] for c in target_classes)
    return round(hit / n, 3) if n else None


def calibrate(model: dict, val_normal, val_fault, target_classes=None) -> tuple[dict, list]:
    """λ와 임계값을 고른다. 오경보가 나지 않는 임계값에서 val 고장(맡은 종류) 탐지율이 가장 높은 λ."""
    trials = []
    for lam in LAMBDAS:
        for lam_slow in LAMBDAS_SLOW:
            m = {**model, "ewma_lambda": lam, "ewma_lambda_slow": lam_slow}
            m["threshold"] = round(max(MIN_THRESHOLD, THRESHOLD_MARGIN * _max_normal_score(m, val_normal)), 3)
            alarms = [_alarm(m, r) for r in val_fault]
            summ = events.summarize(val_fault, alarms)
            delays = [v["mean_delay_s"] for k, v in summ.items()
                      if k != "all" and (not target_classes or k in target_classes) and v["mean_delay_s"] is not None]
            trials.append({"ewma_lambda": lam, "ewma_lambda_slow": lam_slow, "threshold": m["threshold"],
                           "val_recall": target_recall(summ, target_classes),
                           "val_mean_delay_s": round(float(np.mean(delays)), 1) if delays else None})
    best = max(trials, key=lambda x: ((x["val_recall"] or 0), -(x["val_mean_delay_s"] or 1e9)))
    return {**model, "ewma_lambda": best["ewma_lambda"], "ewma_lambda_slow": best["ewma_lambda_slow"],
            "threshold": best["threshold"]}, trials


def evaluate(model: dict, runs: list[dict]) -> dict:
    normal = [r for r in runs if r["label"] is None or not r["label"].any()]
    fault = [r for r in runs if r["label"] is not None and r["label"].any()]
    alarms = {r["run_id"]: _alarm(model, r) for r in runs}
    out = {"residual": events.summarize(fault, [alarms[r["run_id"]] for r in fault]),
           "baseline_trip": events.summarize(fault, [r["trip"] for r in fault], per_cell=False),
           "false_alarms_per_h": events.false_alarms_per_hour(normal, [alarms[r["run_id"]] for r in normal]),
           "normal_runs": len(normal), "fault_runs": len(fault)}
    return out


def _vec(x):
    return [None if np.isnan(v) else float(v) for v in np.atleast_1d(x)]


def test_vectors(model: dict, run: dict) -> dict:
    cal = run.get("calibration") if model.get("pack_normalized") else None
    sc = ResidualScorer(model, cal)
    steps = []
    for k in range(min(N_TEST_VECTORS, len(run["t"]))):
        step = {"t": float(run["t"][k]), "v": _vec(run["v"][k]), "i": _vec(run["i"][k])[0],
                "temp": _vec(run["temp"][k]), "charge": bool(run["charge"][k]), "discharge": bool(run["discharge"][k])}
        o = sc.update({**step, "v": np.array(step["v"], dtype=float),
                       "i": np.nan if step["i"] is None else step["i"],
                       "temp": np.array(step["temp"], dtype=float)})
        steps.append({"input": step, "expected": {"score": o["score"].tolist(), "alarm": o["alarm"].astype(int).tolist(),
                                                  "valid": bool(o["valid"])}})
    return {"description": "엣지 OTA 적용 후 자체 확인용. 처음부터 순서대로 update()에 넣고 expected와 비교한다. "
                           "입력의 null은 NaN으로 넣는다. calibration이 있으면 그 팩 보정으로 추론기를 만든다",
            "reference": "app/edge_ref/residual.py", "tolerance": 1e-6, "calibration": cal, "steps": steps}


def train_on(runs: list[dict], use_current: bool = False, pack_normalized: bool = False,
             calibration_mode: str = "estimated", temp_mode: str = "level", target_classes=None) -> dict:
    """pack_normalized면 run마다 팩 보정을 붙여서(calibration_mode: estimated / oracle) 학습·평가한다.
    target_classes: ②가 맡는 고장 종류 (예: 실측은 ["heat"]. 내부저항 증가는 부하 측정 판정, 누설은 ③이 맡음).
    λ 선택과 게이트 지표(val_event_recall)를 이 종류로만 계산한다. 없으면 전체."""
    by = {s: [r for r in runs if r["split"] == s] for s in ("train", "val", "test")}
    normal = {s: [r for r in rs if r["label"] is None or not r["label"].any()] for s, rs in by.items()}
    fault = {s: [r for r in rs if r["label"] is not None and r["label"].any()] for s, rs in by.items()}
    if use_current and not any((~np.isnan(r["i"])).any() for r in normal["train"]):
        raise ValueError("use_current=true인데 학습 데이터에 팩 전류가 없음")
    cal_counts = pack_calibration.attach(runs, calibration_mode) if pack_normalized else None
    model = fit(normal["train"], normal["val"], use_current, pack_normalized, temp_mode)
    model, trials = calibrate(model, normal["val"] or normal["train"], fault["val"], target_classes)
    rv, xv, yv = _stack([row for run in normal["val"] for row in design(run, use_current, pack_normalized)])
    rmse = np.sqrt(np.mean((yv - np.einsum("ncf,ncf->nc", xv, np.asarray(model["coef"])[rv])) ** 2, axis=0)) * 1000 \
        if len(rv) else np.zeros(4)
    test = evaluate(model, by["test"] or by["val"])
    val = evaluate(model, by["val"])
    metrics = {
        "val_rmse_mv": rmse.round(4).tolist(), "val_rmse_mv_max": round(float(rmse.max()), 4),
        "val_event_recall": target_recall(val["residual"], target_classes),
        "val_event_recall_all": val["residual"]["all"]["recall"], "target_classes": target_classes or "all",
        "val_false_alarms_per_h": val["false_alarms_per_h"],
        "test": test, "lambda_search": trials,
        "pack_calibration": None if cal_counts is None else {"mode": calibration_mode, **cal_counts},
        "n_runs": {s: len(v) for s, v in by.items()},
    }
    vec_run = (normal["test"] or normal["val"] or normal["train"])[0]
    return {
        "model": model,
        "metrics": metrics,
        "input_spec": {"cells": 4, "sample_period_s": 1.0, "record": "normalized_sample_v1",
                       "channels": ["cell_voltage_v", "charge_commanded", "discharge_commanded", "cell_temperature_c"]
                       + (["pack_current_a"] if use_current else []),
                       "features": model["features"], "regimes": REGIMES},
        "data_range": {"runs": len(runs), "sources": sorted({r["source"] for r in runs}),
                       "samples": int(sum(len(r["t"]) for r in runs))},
        "extra_files": {"test_vectors.json": test_vectors(model, vec_run)},
    }


def train(params: dict) -> dict:
    runs = data_client.load_runs(params.get("pack_id", "pack-01"), params.get("start"), params.get("end"))
    return train_on(runs, use_current=bool(params.get("use_current") or False),
                    pack_normalized=bool(params.get("pack_normalized") or False))
