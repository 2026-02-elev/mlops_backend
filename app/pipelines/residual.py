"""② 잔차 모델 학습: 셀별 등가회로 회귀.

    ΔV_k = a·I_k + b·ΔI_k + c·V_(k-1) + d·bal_k·V_(k-1) + e

a ≈ -dt/정전용량, b ≈ -내부저항, c ≈ 누설, d ≈ 밸런싱 방전. 정상 데이터로만 학습한다(라벨 불필요).
검증 잔차의 표준편차는 엣지에서 EWMA 이상 점수를 정규화하는 데 쓴다.
학습이 끝나면 엣지 기준 구현으로 test_vectors를 만들어 OTA 패키지에 같이 넣는다.
"""
import numpy as np

from app.core import data_client
from app.edge_ref.residual import ResidualScorer

FEATURES = ["I", "dI", "V_prev", "bal_V_prev", "bias"]
EWMA_LAMBDA = 0.02
THRESHOLD = 4.0          # 정상일 때 표준편차의 4배. 자리만 잡아둔 값이라 리그 데이터로 정한다
N_TEST_VECTORS = 50


def design(d: dict):
    """(입력 X, 정답 ΔV). X는 (시점-1, 셀, 특징 5개)."""
    V, I, bal = d["cell_v"], d["current"], d["bal"]
    n_cells = V.shape[1]
    dV = np.diff(V, axis=0)
    i_now = np.repeat(I[1:, None], n_cells, axis=1)
    d_i = np.repeat(np.diff(I)[:, None], n_cells, axis=1)
    X = np.stack([i_now, d_i, V[:-1], bal[1:] * V[:-1], np.ones_like(dV)], axis=-1)
    return X, dV


def _test_vectors(model: dict, d: dict, start: int) -> dict:
    scorer = ResidualScorer(model)
    steps = []
    for k in range(start, min(start + N_TEST_VECTORS, len(d["current"]))):
        dv_hat, score, alarm = scorer.update(d["cell_v"][k], d["current"][k], d["bal"][k])
        steps.append({
            "input": {"cell_v": d["cell_v"][k].tolist(), "current": float(d["current"][k]),
                      "bal": d["bal"][k].astype(int).tolist()},
            "expected": {"dv_hat": dv_hat.tolist(), "score": score.tolist(), "alarm": alarm.astype(int).tolist()},
        })
    return {"description": "엣지 OTA 적용 후 자체 확인용. 처음부터 순서대로 update()에 넣고 expected와 비교한다",
            "reference": "app/edge_ref/residual.py", "tolerance": 1e-6, "steps": steps}


def train(params: dict) -> dict:
    pack_id = params.get("pack_id", "pack-01")
    d = data_client.load_telemetry(pack_id, params.get("start"), params.get("end"))
    X, y = design(d)
    split = int(len(y) * 0.8)   # 앞 80% 학습, 뒤 20% 검증. 시간 순서를 섞지 않는다
    coef, rmse_mv = [], []
    for c in range(y.shape[1]):
        beta, *_ = np.linalg.lstsq(X[:split, c], y[:split, c], rcond=None)
        resid = y[split:, c] - X[split:, c] @ beta
        coef.append([float(b) for b in beta])
        rmse_mv.append(round(float(np.sqrt(np.mean(resid ** 2)) * 1000), 4))

    model = {"type": "residual_ecm", "features": FEATURES, "coef": coef, "residual_std_mv": rmse_mv,
             "ewma_lambda": EWMA_LAMBDA, "threshold": THRESHOLD}
    return {
        "model": model,
        "metrics": {"val_rmse_mv": rmse_mv, "val_rmse_mv_max": max(rmse_mv),
                    "n_train": split, "n_val": len(y) - split},
        "input_spec": {"cells": y.shape[1], "sample_rate_hz": round(1 / d["dt"]),
                       "channels": ["cell_v", "current", "bal"], "features": FEATURES},
        "data_range": {"pack_id": pack_id, "source": d.get("source", ""), "n_samples": int(len(d["current"])),
                       "start": float(d["ts"][0]), "end": float(d["ts"][-1])},
        "extra_files": {"test_vectors.json": _test_vectors(model, d, start=split)},
    }
