"""운영 모니터링. 운영 중인 ② 모델이 최근 데이터에서도 잘 맞는지 본다.

- 잔차 비율: 최근 z(정규화 잔차)의 표준편차. 학습 때는 1 근처라서, 크게 늘면 데이터가 달라졌다는 뜻(드리프트)
- 이상 판정률: 이상 판정이 나온 시점 비율. 정상 운전에서 높으면 오경보가 많다는 뜻

엣지와 같은 계산을 하도록 엣지 기준 구현(app.edge_ref)을 그대로 쓴다.
라벨이 있는 데이터(합성)에서는 고장 run을 빼고 본다. 실측 운영 데이터에는 라벨이 없으니 전부 본다.
"""
from datetime import datetime, timezone

import numpy as np

from app.core import data_client, registry, store
from app.edge_ref.residual import score_run

DRIFT_RATIO = 1.5   # z의 표준편차가 1.5를 넘으면(잔차가 학습 때보다 1.5배 넘게 커지면) 드리프트로 본다


def residual_health(pack_id: str, start=None, end=None) -> dict:
    production = registry.production("residual")
    if production is None:
        return {"status": "no_production_model", "drift": False}
    model = registry.load_model("residual", production["version"])
    runs = [r for r in data_client.load_runs(pack_id, start, end) if r["label"] is None or not r["label"].any()]
    zs, alarms = [], []
    for run in runs:
        s = score_run(model, run)
        zs.append(s["z"][s["valid"]])
        alarms.append(s["alarm"][s["valid"]])
    z = np.concatenate(zs) if zs else np.zeros((0, 4))
    if not len(z):
        return {"status": "no_data", "drift": False}
    ratio = z.std(axis=0)
    result = {
        "status": "ok",
        "pack_id": pack_id,
        "model_version": production["version"],
        "n_samples": int(len(z)),
        "ratio": np.round(ratio, 3).tolist(),
        "alarm_rate": np.round(np.concatenate(alarms).mean(axis=0), 5).tolist(),
        "drift": bool((ratio > DRIFT_RATIO).any()),
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    store.append("monitoring", result)
    return result
