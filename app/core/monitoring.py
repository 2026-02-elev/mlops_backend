"""운영 모니터링 (명세 8장: 오경보율과 잔차 분포 변화). 운영 중인 ② 모델이 최근 데이터에서도 잘 맞는지 본다.

잔차 분포 변화 (텔레메트리로 다시 계산)
- 잔차 비율: 최근 z(정규화 잔차)의 표준편차. 학습 때는 1 근처라서, 크게 늘면 데이터가 달라졌다는 뜻(드리프트)
- alarm_rate: 운영 ② 모델로 다시 계산했을 때 이상 판정이 나온 시점 비율 (셀별)
  엣지와 같은 계산을 하도록 엣지 기준 구현(app.edge_ref)을 그대로 쓴다.
  고장 주입 라벨(fault_requested)이 있는 run은 빼고 정상 운전만 본다.

엣지 오경보율 (DATA_SOURCE=gateway일 때, Gateway의 실제 엣지 판정 ai_predictions로 계산)
- 탐지(detection) = is_anomaly가 참이고 event가 cleared가 아닌 판정
- 엣지가 판정마다 붙이는 match로 나눈다
    injected  주입한 고장과 맞음 → 맞는 탐지
    balance   균형 방전 중 → 리그 동작으로 설명되는 탐지 (오경보로 세지 않고 따로 셈)
    none      설명할 고장·동작이 없음 = 정상 운전 중 탐지 → 오경보
    (없음)     match를 안 보내는 예전 엣지 → unknown (비율 계산에서 뺌)
- false_alarm_rate = 오경보 / (match가 있는 탐지), false_alarms_per_h = 오경보 / 정상 운전 시간(텔레메트리 행 수 / 3600)
- 모델(게이트웨이 이름 residual / fault_classifier / load_classifier)별로도 낸다

기간을 안 주면 DATA_SOURCE=gateway에서는 최근 MONITOR_WINDOW_HOURS(기본 3시간)만 본다 (메모리 400MB 보호).
Gateway에 못 닿거나 데이터가 없으면 예외 대신 status(gateway_error / no_data)로 돌려준다 (자동 재학습이 오판하지 않게 drift=false).
"""
from datetime import datetime, timedelta, timezone

import numpy as np

from app import config
from app.core import data_client, gateway_client, registry, store
from app.edge_ref.residual import score_run

DRIFT_RATIO = 1.5   # z의 표준편차가 1.5를 넘으면(잔차가 학습 때보다 1.5배 넘게 커지면) 드리프트로 본다
SAMPLE_PERIOD_S = 1.0


def _window(start, end):
    if start is not None or config.data_source() != "gateway":
        return start, end
    end = end or datetime.now(timezone.utc)
    return end - timedelta(hours=config.monitor_window_hours()), end


def _field(p: dict, key: str):
    v = p.get(key)
    return v if v is not None else (p.get("payload") or {}).get(key)


def _truthy(v) -> bool:
    return v is True or str(v).lower() == "true"


def edge_alarm_stats(predictions: list[dict], normal_hours: float | None) -> dict:
    """엣지 판정 목록 → 탐지 수, 오경보 수, 오경보율 (모델별·전체). 정의는 파일 맨 위."""
    def blank():
        return {"detections": 0, "injected": 0, "balance": 0, "false_alarms": 0, "unknown": 0}

    total, by_model = blank(), {}
    for p in predictions:
        if not _truthy(_field(p, "is_anomaly")) or _field(p, "event") == "cleared":
            continue
        match = _field(p, "match")
        bucket = {"injected": "injected", "balance": "balance", "none": "false_alarms"}.get(match, "unknown")
        for agg in (total, by_model.setdefault(_field(p, "model_name") or "unknown", blank())):
            agg["detections"] += 1
            agg[bucket] += 1

    def rates(agg):
        known = agg["detections"] - agg["unknown"]
        agg["false_alarm_rate"] = round(agg["false_alarms"] / known, 4) if known else None
        agg["false_alarms_per_h"] = (round(agg["false_alarms"] / normal_hours, 4)
                                     if normal_hours else None)
        return agg

    return {"status": "ok", "n_predictions": len(predictions), "normal_hours": normal_hours,
            **rates(total), "by_model": {k: rates(v) for k, v in sorted(by_model.items())}}


def residual_health(pack_id: str = "pack-01", start=None, end=None, device_id: str | None = None) -> dict:
    start, end = _window(start, end)
    gateway_mode = config.data_source() == "gateway"
    result = {"pack_id": pack_id, "source": config.data_source(), "drift": False,
              "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    production = registry.production("residual")
    if production is None and not gateway_mode:
        return {**result, "status": "no_production_model"}
    if start is not None:
        result["window"] = {"start": gateway_client._iso(start), "end": gateway_client._iso(end)}
    try:
        runs = data_client.load_runs(pack_id, start, end, device_id=device_id)
    except FileNotFoundError as e:
        return {**result, "status": "no_data", "reason": str(e)}
    except gateway_client.GatewayError as e:
        return {**result, "status": "gateway_error", "reason": str(e)}
    normal = [r for r in runs if r["label"] is None or not r["label"].any()]
    normal_hours = round(sum(len(r["t"]) for r in normal) * SAMPLE_PERIOD_S / 3600, 3)

    if production is None:
        result["status"] = "no_production_model"
    else:
        model = registry.load_model("residual", production["version"])
        zs, alarms = [], []
        for run in normal:
            s = score_run(model, run)
            zs.append(s["z"][s["valid"]])
            alarms.append(s["alarm"][s["valid"]])
        z = np.concatenate(zs) if zs else np.zeros((0, 4))
        if not len(z):
            result["status"] = "no_data"
        else:
            ratio = z.std(axis=0)
            result.update(status="ok", model_version=production["version"], n_samples=int(len(z)),
                          ratio=np.round(ratio, 3).tolist(),
                          alarm_rate=np.round(np.concatenate(alarms).mean(axis=0), 5).tolist(),
                          drift=bool((ratio > DRIFT_RATIO).any()))

    if gateway_mode:
        devices = sorted({device_id} if device_id else {r.get("device_id") for r in runs if r.get("device_id")}
                         or ({config.device_id()} if config.device_id() else set()))
        try:
            preds = [p for d in devices for p in gateway_client.device_predictions(d, start, end)]
            result["edge_predictions"] = {"devices": devices, **edge_alarm_stats(preds, normal_hours)}
        except gateway_client.GatewayError as e:
            result["edge_predictions"] = {"status": "gateway_error", "devices": devices, "reason": str(e)}
    store.append("monitoring", result)
    return result
