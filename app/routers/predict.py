"""서버 AI. 엣지가 못 하는 장기 분석을 맡는다. 결과는 기록해두고 웹 대시보드가 읽는다.

GATEWAY_URL이 있으면 결과를 Gateway의 POST /api/v1/ai/results(ai_result_v1)에도 저장한다.
응답의 "gateway" 칸에 저장 여부가 나온다. Gateway 저장이 실패해도 분석 응답은 그대로 돌려준다.
"""
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app import config
from app.core import data_client, gateway_client, registry, store
from app.pipelines import anomaly as anomaly_pipeline
from app.pipelines import degradation as degradation_pipeline
from app.pipelines import rul as rul_pipeline
from app.schemas import CellQuery, PackQuery, RulRequest

router = APIRouter(prefix="/predict", tags=["서버 AI"])
MAX_POINTS = 200          # Gateway에 함께 보낼 ④ 추이 점 개수 (최근 것부터)
MAX_SEGMENTS = 100        # Gateway에 함께 보낼 ⑥ 의심 구간 개수


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _device(requested: str | None, runs: list[dict] | None = None) -> str | None:
    """요청 → 데이터의 장비 ID(하나일 때) → DEVICE_ID 설정 순으로 고른다."""
    if requested:
        return requested
    ids = {r.get("device_id") for r in runs or [] if r.get("device_id")}
    if len(ids) == 1:
        return ids.pop()
    return config.device_id() or None


def _load(req) -> list[dict]:
    """분석할 데이터. 데이터가 없으면 404, Gateway에서 못 받으면 502 (500으로 새지 않게)."""
    try:
        return data_client.load_runs(req.pack_id, req.start, req.end, device_id=req.device_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except gateway_client.GatewayError as e:
        raise HTTPException(502, f"Gateway에서 데이터를 받지 못함: {e}")


_DATA_ERRORS = {404: {"description": "기간·장비에 해당하는 데이터가 없음"},
                502: {"description": "DATA_SOURCE=gateway인데 Gateway에서 데이터를 받지 못함"}}


def _session(runs: list[dict]) -> str | None:
    """분석한 데이터가 실험 세션 하나에서 왔으면 그 run_id (Gateway의 run_id)."""
    ids = {(r.get("params") or {}).get("session_id") for r in runs}
    return ids.pop() if len(ids) == 1 and None not in ids else None


@router.post("/degradation", responses=_DATA_ERRORS)
def degradation(req: CellQuery):
    """④ 열화 추세: 충전·방전 구간별 정전용량·내부저항 추정. 팩 전류가 없으면 팩 평균 대비 상대값."""
    runs = _load(req)
    result = degradation_pipeline.trend(degradation_pipeline.estimate_runs(runs), req.cell)
    record = {"pack_id": req.pack_id, "source": sorted({r["source"] for r in runs}), "estimated_at": _now(), **result}
    store.append("degradation", {k: v for k, v in record.items() if k != "points"})
    summary = {k: v for k, v in record.items() if k != "points"}
    record["gateway"] = gateway_client.publish_result(
        "degradation", {**summary, "n_points": len(result["points"]), "points": result["points"][-MAX_POINTS:]},
        _device(req.device_id, runs), f"degradation-estimator-{config.VERSION}", _session(runs))
    return record


@router.post("/rul", responses={409: {"description": "운영 중인 ⑤ 모델이 없음"}})
def rul(req: RulRequest):
    """⑤ 잔여 수명: 한 셀의 열화 이력으로 남은 사이클 수와 95% 신뢰구간을 낸다."""
    production = registry.production("rul")
    if production is None:
        raise HTTPException(409, "운영 중인 ⑤ 잔여 수명 모델이 없음. /train/rul로 학습하고 승격해야 함")
    if not (len(req.cycle) == len(req.capacitance_f) == len(req.esr_ohm)):
        raise HTTPException(422, "cycle, capacitance_f, esr_ohm의 길이가 같아야 함")
    if len(req.cycle) < rul_pipeline.MIN_POINTS:
        raise HTTPException(422, f"이력이 최소 {rul_pipeline.MIN_POINTS}개 필요함")
    result = rul_pipeline.predict(registry.read_file("rul", production["version"], "model.pkl"),
                                  req.cycle, req.capacitance_f, req.esr_ohm)
    target = {"pack_id": req.pack_id, "cell": req.cell}
    record = {**target, **result, "model_version": production["version"], "predicted_at": _now()}
    store.append("rul", record)
    record["gateway"] = gateway_client.publish_result(
        "rul", {**target, **result, "unit": "cycles", "eol_soh": rul_pipeline.EOL_SOH},
        _device(req.device_id), f"rul-{production['version']}")
    return record


@router.post("/anomaly", responses={409: {"description": "운영 중인 ⑥ 모델이 없음"}, **_DATA_ERRORS})
def anomaly(req: PackQuery):
    """⑥ 오토인코더: 정상 패턴으로 복원되지 않는 구간을 검토용 의심 구간으로 낸다 (시작·끝·최대 오차·의심 셀)."""
    production = registry.production("anomaly")
    if production is None:
        raise HTTPException(409, "운영 중인 ⑥ 오토인코더가 없음. /train/anomaly로 학습하고 승격해야 함")
    version = production["version"]
    det = anomaly_pipeline.Detector(registry.load_model("anomaly", version),
                                    registry.read_file("anomaly", version, "model.pt"))
    runs = _load(req)
    segments = [s for run in runs for s in det.segments(run)]
    record = {"pack_id": req.pack_id, "model_version": version, "threshold": det.cfg["threshold"],
              "runs": len(runs), "segments": segments, "predicted_at": _now()}
    store.append("anomaly", {k: v for k, v in record.items() if k != "segments"} | {"n_segments": len(segments)})
    record["gateway"] = gateway_client.publish_result(
        "anomaly", {"pack_id": req.pack_id, "threshold": det.cfg["threshold"], "runs": len(runs),
                    "n_segments": len(segments), "truncated": len(segments) > MAX_SEGMENTS,
                    "segments": strongest(segments, MAX_SEGMENTS)},
        _device(req.device_id, runs), f"anomaly-{version}", _session(runs))
    return record


def strongest(segments: list[dict], n: int) -> list[dict]:
    """최대 오차가 큰 n개를 원래(시간) 순서대로. 앞에서부터 자르면 뒤쪽의 강한 구간이 빠진다."""
    keep = sorted(sorted(range(len(segments)), key=lambda k: -segments[k]["max_error"])[:n])
    return [segments[k] for k in keep]
