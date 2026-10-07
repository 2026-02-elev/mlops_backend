"""운영 모니터링. 운영 중인 ② 모델이 최근 데이터에서도 잘 맞는지 본다.

- 잔차 비율: 최근 잔차 표준편차 ÷ 학습 때 잔차 표준편차. 크게 늘면 데이터가 달라졌다는 뜻(드리프트)
- 이상 판정률: 정상 운전 중에 이상 판정이 나온 비율. 높으면 오경보가 많다는 뜻

엣지와 같은 계산을 하도록 엣지 기준 구현(app.edge_ref)을 그대로 쓴다.
"""
from datetime import datetime, timezone

import numpy as np

from app.core import data_client, registry, store
from app.edge_ref.residual import ResidualScorer

DRIFT_RATIO = 1.5   # 잔차가 학습 때보다 1.5배 넘게 커지면 드리프트로 본다


def residual_health(pack_id: str, start=None, end=None) -> dict:
    production = registry.production("residual")
    if production is None:
        return {"status": "no_production_model", "drift": False}
    model = registry.load_model("residual", production["version"])
    d = data_client.load_telemetry(pack_id, start, end)

    scorer = ResidualScorer(model)
    residuals, alarms = [], []
    for k in range(len(d["current"])):
        dv_hat, _, alarm = scorer.update(d["cell_v"][k], d["current"][k], d["bal"][k])
        if k > 0:
            residuals.append((d["cell_v"][k] - d["cell_v"][k - 1]) - dv_hat)
            alarms.append(alarm)
    std_now = np.asarray(residuals).std(axis=0) * 1000
    ratio = std_now / np.asarray(model["residual_std_mv"])
    result = {
        "status": "ok",
        "pack_id": pack_id,
        "model_version": production["version"],
        "n_samples": len(residuals),
        "residual_std_mv": np.round(std_now, 4).tolist(),
        "trained_std_mv": model["residual_std_mv"],
        "ratio": np.round(ratio, 3).tolist(),
        "alarm_rate": np.round(np.asarray(alarms).mean(axis=0), 5).tolist(),
        "drift": bool((ratio > DRIFT_RATIO).any()),
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    store.append("monitoring", result)
    return result
