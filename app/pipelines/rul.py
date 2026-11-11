"""⑤ 잔여 수명: 정전용량·내부저항 추세로 수명 끝(EOL)까지 남은 사이클 수를 예측한다.

학습 데이터: Ren SCs (슈퍼커패시터 113개, 배치 4개, 1.0~2.7 V 정전류 1만 사이클, CC BY 4.0).
    원본 xls를 scripts/ren_to_cycles.py로 사이클별 표로 바꾼 파일을 쓴다.
    {DATA_DIR}/ren/cycles.csv    열: cell_id, cycle, capacitance_f, esr_ohm
데이터가 아직 없으면 학습 작업이 '데이터 없음'으로 실패한다. dataset="synthetic"은 코드 확인용 가짜 곡선이다.

수명 끝: 정전용량이 초기값(처음 BASELINE_N 사이클의 중앙값)의 EOL_SOH 아래로 처음 떨어진 사이클 (51사이클 이동 평균).
    EOL_SOH = 0.85. Ren 셀을 보고 정했다 (docs/results/2026-11-11_ren_rul.md):
      - 업계 기준 80%는 1만 사이클 안에 113개 중 5개만 도달해서 학습할 수 없다 (1만 사이클 SOH 중앙값 83.4%)
      - 88% 이상은 초기 1000사이클의 빠른 감소(약 -12%)에 걸려 노화가 아니라 초기 안정화를 수명 끝으로 잡는다
      - 85%: 86개(76%)가 도달하고 EOL이 약 1100~7300 사이클로 넓게 퍼진다
    내부저항은 1만 사이클 동안 0.8~1.3배라 '내부저항 2배' 기준은 쓰지 않는다.
    끝까지 기준에 닿지 않은 셀(27개)은 정답이 없다. 빼고 학습하면 '빨리 닳는 셀'만 보고 배워서 건강한 셀의 수명을 짧게 본다.
    include_censored=true면 그 셀의 수명 끝을 log10(사이클) 직선으로 외삽해서(pseudo_eol) 학습에 넣는다.
    오차 평가는 항상 정답이 있는 셀로만 하고, 닿지 않은 셀은 '관측 끝보다 이른 수명 끝 예측' 비율로 따로 본다.
특징 (현재 사이클 기준, 최근 WINDOW 사이클):
    soh        현재 정전용량 / 초기 정전용량
    soh_slope  최근 기울기 (1000사이클당)
    esr_ratio  현재 내부저항 / 초기 내부저항
    esr_slope  최근 기울기 (1000사이클당)
    cycle_k    현재 사이클 / 1000 (use_cycle=true일 때만. 감소가 초반에 몰려 있어 나이 정보가 도움이 되는지 비교)
모델: 가우시안 프로세스 회귀. 예측값과 함께 표준편차가 나와서 신뢰구간을 줄 수 있다.
학습·평가는 셀 단위로 나눈다 (같은 셀이 학습과 검증에 섞이지 않게).

서버에서만 쓰는 모델이라 OTA로 내려가지 않는다. 모델은 pickle로 저장하고, 우리 저장소에서 만든 파일만 읽는다.
"""
import csv
import pickle
from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from app.config import data_dir

BASE_FEATURES = ["soh", "soh_slope", "esr_ratio", "esr_slope"]
FEATURES = BASE_FEATURES                     # 기본 모델 (use_cycle=false)
EOL_SOH = 0.85
WINDOW = 200        # 특징을 계산할 최근 구간 (사이클)
STRIDE = 250        # 학습용 기준점 간격 (사이클)
BASELINE_N = 10     # 초기값으로 쓸 첫 측정 개수
SMOOTH_K = 51       # 수명 끝을 찾을 때 쓰는 이동 평균 길이 (사이클 단위 측정의 잡음을 줄임)
MAX_TRAIN = 1000    # 가우시안 프로세스는 표본이 많으면 급격히 느려져서 상한을 둔다
MIN_POINTS = BASELINE_N + 3
RUL_CAP = 20000     # 기준선 예측의 상한 (사이클)
PSEUDO_FIT_FROM = 1000   # 미도달 셀 외삽: 이 사이클 이후 SOH를 log10(사이클)에 직선으로 맞춘다 (초기 급감 구간 제외)
PSEUDO_EOL_CAP = 30000   # 외삽한 수명 끝의 상한 (관측 1만 사이클의 3배)
# 기본 설정 (Ren 교차검증으로 정함, docs/results/2026-11-11_ren_rul.md): 사이클 특징 + 미도달 셀 외삽.
# 오차는 조금 늘지만(530 → 650 사이클) 건강한 셀의 수명 끝을 수천 사이클 이르게 예측하는 비율이 51% → 2.6%
DEFAULT_USE_CYCLE = True
DEFAULT_INCLUDE_CENSORED = True


def load_ren(path=None) -> dict:
    path = Path(path) if path else data_dir() / "ren" / "cycles.csv"
    if not path.exists():
        raise FileNotFoundError(f"Ren 데이터가 아직 없음: {path} (열: cell_id, cycle, capacitance_f, esr_ohm)")
    cells = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            c = cells.setdefault(row["cell_id"], {"cycle": [], "cap": [], "esr": []})
            c["cycle"].append(float(row["cycle"]))
            c["cap"].append(float(row["capacitance_f"]))
            c["esr"].append(float(row["esr_ohm"]))
    out = {}
    for cid, c in cells.items():
        order = np.argsort(c["cycle"])
        out[cid] = {k: np.asarray(v)[order] for k, v in c.items()}
    return out


def synthetic(n_cells: int = 30, seed: int = 0, eol_soh: float = EOL_SOH) -> dict:
    """코드 확인용 가짜 열화 곡선. 셀마다 열화 속도와 모양이 다르다. 분석에는 쓰지 않는다."""
    rng = np.random.default_rng(seed)
    cycles = np.arange(0, 10001, 10, dtype=float)
    cells = {}
    for i in range(n_cells):
        eol = rng.uniform(3000, 9000)            # 이 사이클에서 SOH가 eol_soh가 되도록
        shape = rng.uniform(0.6, 1.4)
        soh = 1 - (1 - eol_soh) * (cycles / eol) ** shape
        cap = rng.uniform(0.95, 1.05) * soh * (1 + rng.normal(0, 0.003, cycles.size))
        esr = rng.uniform(0.04, 0.06) * (1 + 3 * (1 - soh)) * (1 + rng.normal(0, 0.01, cycles.size))
        cells[f"syn{i:02d}"] = {"cycle": cycles, "cap": cap, "esr": esr}
    return cells


def _baseline(x: np.ndarray) -> float:
    return float(np.median(x[:BASELINE_N]))


def _smooth(x: np.ndarray, k: int = 9) -> np.ndarray:
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def eol_cycle(cell: dict, eol_soh: float = EOL_SOH) -> float | None:
    """수명 끝 사이클. 기준에 닿지 않았으면 None."""
    c0 = _baseline(cell["cap"])
    k = min(SMOOTH_K, max(1, len(cell["cap"]) // 5))
    below = np.nonzero(_smooth(cell["cap"] / c0, k) < eol_soh)[0]
    return float(cell["cycle"][below[0]]) if below.size else None


def pseudo_eol(cell: dict, eol_soh: float = EOL_SOH) -> float:
    """끝까지 기준에 닿지 않은 셀의 수명 끝 추정. Ren 셀은 1000사이클 이후 SOH가 log10(사이클)에 거의 직선으로 준다
    (셀 전체 중앙값 1000: 0.875, 3000: 0.853, 10000: 0.834). 그 직선을 기준까지 늘린다. 관측 끝 ~ PSEUDO_EOL_CAP로 자른다."""
    c0 = _baseline(cell["cap"])
    soh = _smooth(cell["cap"] / c0, min(SMOOTH_K, max(1, len(cell["cap"]) // 5)))
    m = cell["cycle"] >= PSEUDO_FIT_FROM
    last = float(cell["cycle"][-1])
    if m.sum() < 10:
        return PSEUDO_EOL_CAP
    b, a = np.polyfit(np.log10(cell["cycle"][m]), soh[m], 1)
    if b >= 0:
        return PSEUDO_EOL_CAP
    return float(np.clip(10 ** ((eol_soh - a) / b), last, PSEUDO_EOL_CAP))


def features(cycle: np.ndarray, cap: np.ndarray, esr: np.ndarray, c0: float, r0: float,
             use_cycle: bool = False) -> np.ndarray:
    """지금까지의 이력으로 마지막 사이클 기준 특징을 만든다."""
    recent = cycle >= cycle[-1] - WINDOW
    soh, esr_ratio = cap / c0, esr / r0
    t = cycle[recent] / 1000.0
    enough = recent.sum() >= 3 and np.ptp(t) > 0
    soh_slope = float(np.polyfit(t, soh[recent], 1)[0]) if enough else 0.0
    esr_slope = float(np.polyfit(t, esr_ratio[recent], 1)[0]) if enough else 0.0
    f = [np.median(soh[recent][-BASELINE_N:]), soh_slope, np.median(esr_ratio[recent][-BASELINE_N:]), esr_slope]
    if use_cycle:
        f.append(float(cycle[-1]) / 1000.0)
    return np.array(f)


def _samples(cells: dict, eol_soh: float = EOL_SOH, use_cycle: bool = False, censored: bool = False):
    """(X, y=남은 사이클, 셀 ID, 기준 사이클). censored=False면 수명 끝에 닿은 셀만,
    True면 닿지 않은 셀만 (수명 끝은 pseudo_eol로 외삽, 기준 사이클은 관측 끝까지)."""
    X, y, groups, ts = [], [], [], []
    for cid, c in cells.items():
        eol = eol_cycle(c, eol_soh)
        if (eol is None) != censored:
            continue
        end = eol
        if censored:
            eol, end = pseudo_eol(c, eol_soh), float(c["cycle"][-1])
        c0, r0 = _baseline(c["cap"]), _baseline(c["esr"])
        for t in np.arange(WINDOW, end, STRIDE):
            seen = c["cycle"] <= t
            if seen.sum() < MIN_POINTS:
                continue
            X.append(features(c["cycle"][seen], c["cap"][seen], c["esr"][seen], c0, r0, use_cycle))
            y.append(eol - t)
            groups.append(cid)
            ts.append(t)
    n = len(BASE_FEATURES) + int(use_cycle)
    return np.asarray(X).reshape(-1, n), np.asarray(y), np.asarray(groups), np.asarray(ts)


def fit_gpr(X: np.ndarray, y: np.ndarray, rng) -> dict:
    idx = np.arange(len(X))
    if idx.size > MAX_TRAIN:
        idx = rng.choice(idx, MAX_TRAIN, replace=False)
    scaler = StandardScaler().fit(X[idx])
    kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(X.shape[1])) + WhiteKernel(0.1)
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0)
    gpr.fit(scaler.transform(X[idx]), y[idx])
    return {"scaler": scaler, "gpr": gpr, "n_train": int(idx.size)}


def _predict(model: dict, X: np.ndarray):
    mean, std = model["gpr"].predict(model["scaler"].transform(X), return_std=True)
    return np.maximum(mean, 0.0), std


# ---- 평가 (셀 단위 교차검증과 기준선) ----

def baseline_population(train_eols: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """기준선 1: 학습 셀 중 t까지 살아 있던 셀들의 (EOL - t) 중앙값. 측정값을 안 보는 '평균적인 셀' 예측."""
    out = []
    for t in ts:
        alive = train_eols[train_eols > t]
        out.append(float(np.median(alive - t)) if alive.size else 0.0)
    return np.asarray(out)


def baseline_linear(X: np.ndarray, eol_soh: float) -> np.ndarray:
    """기준선 2: 최근 SOH 기울기를 그대로 늘려 기준에 닿는 사이클."""
    soh, slope = X[:, 0], X[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rul = np.where(slope < 0, (soh - eol_soh) / (-slope) * 1000.0, RUL_CAP)
    return np.clip(np.nan_to_num(rul, nan=RUL_CAP), 0, RUL_CAP)


def _errors(pred, y, std=None) -> dict:
    err = np.abs(pred - y)
    out = {"mae_cycles": round(float(err.mean()), 1), "median_abs_err_cycles": round(float(np.median(err)), 1)}
    bins = [(0, 1000), (1000, 3000), (3000, 1e9)]
    out["mae_by_true_rul"] = {f"{int(a)}-{'' if b > 1e8 else int(b)}": round(float(err[(y >= a) & (y < b)].mean()), 1)
                              for a, b in bins if ((y >= a) & (y < b)).any()}
    if std is not None:
        out["coverage_95"] = round(float(np.mean(err <= 1.96 * std)), 3)
        out["mean_interval_width"] = round(float(np.mean(2 * 1.96 * std)), 1)
    return out


def evaluate_cv(cells: dict, eol_soh: float = EOL_SOH, use_cycle: bool = False, folds: int = 5,
                group_of=None, seed: int = 0, include_censored: bool = False) -> dict:
    """셀 단위 k겹 교차검증 (group_of를 주면 그 묶음 단위, 예: 배치). GPR과 기준선 두 개를 같은 표본으로 비교한다.
    오차는 수명 끝에 닿은 검증 셀로만 잰다 (정답이 있는 셀).
    수명 끝에 닿지 않은 검증 셀은 '관측 끝보다 이르게 수명 끝이라고 잘못 예측한 비율'로 따로 본다.
    include_censored면 닿지 않은 학습 셀도 외삽한 수명 끝(pseudo_eol)으로 학습에 넣는다."""
    rng = np.random.default_rng(seed)
    ids = sorted(cells)
    if group_of is None:
        order = list(ids)
        rng.shuffle(order)
        fold_of = {cid: k % folds for k, cid in enumerate(order)}
    else:
        names = sorted({group_of(c) for c in ids})
        fold_of = {cid: names.index(group_of(cid)) for cid in ids}
        folds = len(names)
    X, y, groups, ts = _samples(cells, eol_soh, use_cycle)
    Xc, yc, gc, _ = _samples(cells, eol_soh, use_cycle, censored=True) if include_censored else (
        np.zeros((0, X.shape[1])), np.zeros(0), np.zeros(0, dtype=object), None)
    eols = {cid: eol_cycle(cells[cid], eol_soh) for cid in ids}
    preds, stds, base_pop, base_lin, ys, per_fold = [], [], [], [], [], []
    early_false, censored_n, shortfalls = 0, 0, []
    for k in range(folds):
        test_cells = {cid for cid in ids if fold_of[cid] == k}
        tr = ~np.isin(groups, list(test_cells))
        te = ~tr
        if tr.sum() < 10 or te.sum() == 0:
            continue
        trc = ~np.isin(gc, list(test_cells))
        model = fit_gpr(np.concatenate([X[tr], Xc[trc]]), np.concatenate([y[tr], yc[trc]]), rng)
        m, s = _predict(model, X[te])
        train_eols = np.array([e for cid, e in eols.items() if e is not None and cid not in test_cells])
        preds.append(m); stds.append(s); ys.append(y[te])
        base_pop.append(baseline_population(train_eols, ts[te]))
        base_lin.append(baseline_linear(X[te], eol_soh))
        per_fold.append({"fold": k, "test_cells": len(test_cells), "samples": int(te.sum()),
                         "mae_cycles": round(float(np.abs(m - y[te]).mean()), 1)})
        # 끝까지 기준에 닿지 않은 검증 셀: 마지막 관측 사이클보다 이르게 수명 끝을 예측하면 오판
        for cid in test_cells:
            if eols[cid] is not None:
                continue
            c = cells[cid]
            c0, r0 = _baseline(c["cap"]), _baseline(c["esr"])
            last = c["cycle"][-1]
            for t in np.arange(WINDOW, last - STRIDE, 2 * STRIDE):
                seen = c["cycle"] <= t
                f = features(c["cycle"][seen], c["cap"][seen], c["esr"][seen], c0, r0, use_cycle)
                mm, _ = _predict(model, f[None, :])
                censored_n += 1
                if t + mm[0] < last:
                    early_false += 1
                    shortfalls.append(float(last - (t + mm[0])))   # 적어도 이만큼 이르게 예측했다
    m, s, yy = np.concatenate(preds), np.concatenate(stds), np.concatenate(ys)
    return {"eol_soh": eol_soh, "use_cycle": use_cycle, "include_censored": include_censored, "folds": folds,
            "group": "cell" if group_of is None else "group",
            "cells_reached_eol": int(sum(e is not None for e in eols.values())), "cells_total": len(ids),
            "samples": int(len(yy)),
            "gpr": _errors(m, yy, s),
            "baseline_population": _errors(np.concatenate(base_pop), yy),
            "baseline_linear": _errors(np.concatenate(base_lin), yy),
            "censored_early_eol_rate": round(early_false / censored_n, 3) if censored_n else None,
            "censored_early_shortfall_median": round(float(np.median(shortfalls)), 1) if shortfalls else None,
            "censored_points": censored_n, "per_fold": per_fold}


# ---- 학습 (서버 /train/rul과 오프라인 공통) ----

def train(params: dict) -> dict:
    dataset = params.get("dataset") or "ren"
    eol_soh = float(params.get("eol_soh") or EOL_SOH)
    use_cycle = bool(params.get("use_cycle", DEFAULT_USE_CYCLE))
    include_censored = bool(params.get("include_censored", DEFAULT_INCLUDE_CENSORED))
    cells = synthetic(eol_soh=eol_soh) if dataset == "synthetic" else load_ren(params.get("cycles_csv"))
    rng = np.random.default_rng(0)
    ids = sorted(cells)
    rng.shuffle(ids)
    val_ids = set(ids[:max(1, len(ids) // 5)])   # 셀의 20%는 검증용으로 떼어둔다

    X, y, groups, _ = _samples(cells, eol_soh, use_cycle)
    is_val = np.isin(groups, list(val_ids))
    if is_val.sum() == 0 or (~is_val).sum() == 0:
        raise ValueError(f"수명 끝(SOH {eol_soh:.0%})까지 간 셀이 학습·검증에 모두 충분하지 않음")
    Xtr, ytr = X[~is_val], y[~is_val]
    n_censored = 0
    if include_censored:          # 닿지 않은 학습 셀도 외삽한 수명 끝으로 넣는다 (검증은 정답 있는 셀로만)
        Xc, yc, gc, _ = _samples(cells, eol_soh, use_cycle, censored=True)
        keep = ~np.isin(gc, list(val_ids))
        Xtr, ytr = np.concatenate([Xtr, Xc[keep]]), np.concatenate([ytr, yc[keep]])
        n_censored = int(len(set(gc[keep].tolist())))
    model = fit_gpr(Xtr, ytr, rng)
    mean, std = _predict(model, X[is_val])
    err = np.abs(mean - y[is_val])
    feats = BASE_FEATURES + (["cycle_k"] if use_cycle else [])
    return {
        "model": {"type": "rul_gpr", "features": feats, "use_cycle": use_cycle, "include_censored": include_censored,
                  "n_censored_train_cells": n_censored, "eol_soh": eol_soh,
                  "window_cycles": WINDOW, "baseline_n": BASELINE_N, "artifact": "model.pkl",
                  "kernel": str(model["gpr"].kernel_)},
        "metrics": {"val_mae_cycles": round(float(err.mean()), 1),
                    "val_coverage_95": round(float(np.mean(err <= 1.96 * std)), 3),
                    "n_train_samples": model["n_train"], "n_val_samples": int(is_val.sum()),
                    "n_train_cells": len(cells) - len(val_ids), "n_val_cells": len(val_ids)},
        "input_spec": {"history": ["cycle", "capacitance_f", "esr_ohm"], "min_points": MIN_POINTS},
        "data_range": {"dataset": dataset, "n_cells": len(cells),
                       "n_cells_reached_eol": int(len(set(groups.tolist()))), "eol_soh": eol_soh},
        "extra_files": {"model.pkl": pickle.dumps({"scaler": model["scaler"], "gpr": model["gpr"],
                                                   "use_cycle": use_cycle})},
    }


def predict(model_bytes: bytes, cycle, capacitance_f, esr_ohm) -> dict:
    """한 셀의 이력(오름차순)으로 남은 사이클 수와 95% 신뢰구간을 낸다."""
    model = pickle.loads(model_bytes)
    cycle, cap, esr = (np.asarray(v, dtype=float) for v in (cycle, capacitance_f, esr_ohm))
    x = features(cycle, cap, esr, _baseline(cap), _baseline(esr), bool(model.get("use_cycle", False)))
    mean, std = _predict(model, x[None, :])
    m, s = float(mean[0]), float(std[0])
    return {"rul_cycles": round(m), "interval_95": [max(0, round(m - 1.96 * s)), round(m + 1.96 * s)],
            "soh_pct": round(100 * float(x[0]), 2), "esr_ratio": round(float(x[2]), 3),
            "current_cycle": float(cycle[-1])}
