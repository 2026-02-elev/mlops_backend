"""⑤ 잔여 수명: 정전용량·내부저항 추세로 수명 끝(EOL)까지 남은 사이클 수를 예측한다.

학습 데이터: Ren SCs (슈퍼커패시터 113개, 1만 사이클). 원본 Excel을 사이클별 표로 바꾼 파일을 쓴다.
    {DATA_DIR}/ren/cycles.csv    열: cell_id, cycle, capacitance_f, esr_ohm
원본 → 이 표로 바꾸는 변환기는 데이터를 받은 뒤 실제 파일 구조를 보고 만든다.
데이터가 아직 없으면 학습 작업이 '데이터 없음'으로 실패한다. dataset="synthetic"은 코드 확인용 가짜 곡선이다.

수명 끝: 정전용량이 초기값의 EOL_SOH(기본 80%) 아래로 처음 떨어진 사이클. 끝까지 안 떨어진 셀은 학습에서 뺀다.
    (Ren 셀이 실제로 80%까지 떨어지는지는 데이터를 보고 확인해서 기준을 정한다)
특징 (현재 사이클 기준, 최근 WINDOW 사이클):
    soh        현재 정전용량 / 초기 정전용량
    soh_slope  최근 기울기 (1000사이클당)
    esr_ratio  현재 내부저항 / 초기 내부저항
    esr_slope  최근 기울기 (1000사이클당)
모델: 가우시안 프로세스 회귀. 예측값과 함께 표준편차가 나와서 신뢰구간을 줄 수 있다.
학습은 셀 단위로 나눈다 (같은 셀이 학습과 검증에 섞이지 않게).

서버에서만 쓰는 모델이라 OTA로 내려가지 않는다. 모델은 pickle로 저장하고, 우리 저장소에서 만든 파일만 읽는다.
"""
import csv
import pickle

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from app.config import data_dir

FEATURES = ["soh", "soh_slope", "esr_ratio", "esr_slope"]
EOL_SOH = 0.8
WINDOW = 200        # 특징을 계산할 최근 구간 (사이클)
STRIDE = 250        # 학습용 기준점 간격 (사이클)
BASELINE_N = 10     # 초기값으로 쓸 첫 측정 개수
MAX_TRAIN = 600     # 가우시안 프로세스는 표본이 많으면 급격히 느려져서 상한을 둔다
MIN_POINTS = BASELINE_N + 3


def load_ren() -> dict:
    path = data_dir() / "ren" / "cycles.csv"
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


def synthetic(n_cells: int = 30, seed: int = 0) -> dict:
    """코드 확인용 가짜 열화 곡선. 셀마다 열화 속도와 모양이 다르다. 분석에는 쓰지 않는다."""
    rng = np.random.default_rng(seed)
    cycles = np.arange(0, 10001, 10, dtype=float)
    cells = {}
    for i in range(n_cells):
        eol = rng.uniform(3000, 9000)            # 이 사이클에서 SOH가 80%가 되도록
        shape = rng.uniform(0.6, 1.4)
        soh = 1 - (1 - EOL_SOH) * (cycles / eol) ** shape
        cap = rng.uniform(0.95, 1.05) * soh * (1 + rng.normal(0, 0.003, cycles.size))
        esr = rng.uniform(0.04, 0.06) * (1 + 3 * (1 - soh)) * (1 + rng.normal(0, 0.01, cycles.size))
        cells[f"syn{i:02d}"] = {"cycle": cycles, "cap": cap, "esr": esr}
    return cells


def _baseline(x: np.ndarray) -> float:
    return float(np.median(x[:BASELINE_N]))


def _smooth(x: np.ndarray, k: int = 9) -> np.ndarray:
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def features(cycle: np.ndarray, cap: np.ndarray, esr: np.ndarray, c0: float, r0: float) -> np.ndarray:
    """지금까지의 이력으로 마지막 사이클 기준 특징 4개를 만든다."""
    recent = cycle >= cycle[-1] - WINDOW
    soh, esr_ratio = cap / c0, esr / r0
    t = cycle[recent] / 1000.0
    enough = recent.sum() >= 3 and np.ptp(t) > 0
    soh_slope = float(np.polyfit(t, soh[recent], 1)[0]) if enough else 0.0
    esr_slope = float(np.polyfit(t, esr_ratio[recent], 1)[0]) if enough else 0.0
    return np.array([np.median(soh[recent][-BASELINE_N:]), soh_slope,
                     np.median(esr_ratio[recent][-BASELINE_N:]), esr_slope])


def _samples(cells: dict):
    X, y, groups = [], [], []
    for cid, c in cells.items():
        c0, r0 = _baseline(c["cap"]), _baseline(c["esr"])
        below = np.nonzero(_smooth(c["cap"] / c0) < EOL_SOH)[0]
        if below.size == 0:
            continue
        eol = c["cycle"][below[0]]
        for t in np.arange(WINDOW, eol, STRIDE):
            seen = c["cycle"] <= t
            if seen.sum() < MIN_POINTS:
                continue
            X.append(features(c["cycle"][seen], c["cap"][seen], c["esr"][seen], c0, r0))
            y.append(eol - t)
            groups.append(cid)
    return np.asarray(X), np.asarray(y), np.asarray(groups)


def _predict(model: dict, X: np.ndarray):
    mean, std = model["gpr"].predict(model["scaler"].transform(X), return_std=True)
    return np.maximum(mean, 0.0), std


def train(params: dict) -> dict:
    dataset = params.get("dataset") or "ren"
    cells = synthetic() if dataset == "synthetic" else load_ren()
    rng = np.random.default_rng(0)
    ids = sorted(cells)
    rng.shuffle(ids)
    val_ids = set(ids[:max(1, len(ids) // 5)])   # 셀의 20%는 검증용으로 떼어둔다

    X, y, groups = _samples(cells)
    is_val = np.isin(groups, list(val_ids))
    if is_val.sum() == 0 or (~is_val).sum() == 0:
        raise ValueError(f"수명 끝(SOH {EOL_SOH:.0%})까지 간 셀이 학습·검증에 모두 충분하지 않음")
    train_idx = np.nonzero(~is_val)[0]
    if train_idx.size > MAX_TRAIN:
        train_idx = rng.choice(train_idx, MAX_TRAIN, replace=False)

    scaler = StandardScaler().fit(X[train_idx])
    kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(len(FEATURES))) + WhiteKernel(0.1)
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0)
    gpr.fit(scaler.transform(X[train_idx]), y[train_idx])
    model = {"scaler": scaler, "gpr": gpr}

    mean, std = _predict(model, X[is_val])
    err = np.abs(mean - y[is_val])
    return {
        "model": {"type": "rul_gpr", "features": FEATURES, "eol_soh": EOL_SOH, "window_cycles": WINDOW,
                  "baseline_n": BASELINE_N, "artifact": "model.pkl", "kernel": str(gpr.kernel_)},
        "metrics": {"val_mae_cycles": round(float(err.mean()), 1),
                    "val_coverage_95": round(float(np.mean(err <= 1.96 * std)), 3),
                    "n_train_samples": int(train_idx.size), "n_val_samples": int(is_val.sum()),
                    "n_train_cells": len(cells) - len(val_ids), "n_val_cells": len(val_ids)},
        "input_spec": {"history": ["cycle", "capacitance_f", "esr_ohm"], "min_points": MIN_POINTS},
        "data_range": {"dataset": dataset, "n_cells": len(cells),
                       "n_cells_reached_eol": int(len(set(groups.tolist())))},
        "extra_files": {"model.pkl": pickle.dumps(model)},
    }


def predict(model_bytes: bytes, cycle, capacitance_f, esr_ohm) -> dict:
    """한 셀의 이력(오름차순)으로 남은 사이클 수와 95% 신뢰구간을 낸다."""
    model = pickle.loads(model_bytes)
    cycle, cap, esr = (np.asarray(v, dtype=float) for v in (cycle, capacitance_f, esr_ohm))
    x = features(cycle, cap, esr, _baseline(cap), _baseline(esr))
    mean, std = _predict(model, x[None, :])
    m, s = float(mean[0]), float(std[0])
    return {"rul_cycles": round(m), "interval_95": [max(0, round(m - 1.96 * s)), round(m + 1.96 * s)],
            "soh_pct": round(100 * float(x[0]), 2), "esr_ratio": round(float(x[2]), 3),
            "current_cycle": float(cycle[-1])}
