"""서버 AI. 엣지가 못 하는 장기 분석을 맡는다. 결과는 기록해두고 웹 대시보드가 읽는다."""
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app.core import data_client, registry, store
from app.pipelines import anomaly as anomaly_pipeline
from app.pipelines import degradation as degradation_pipeline
from app.pipelines import rul as rul_pipeline
from app.schemas import CellQuery, PackQuery, RulRequest

router = APIRouter(prefix="/predict", tags=["서버 AI"])


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@router.post("/degradation")
def degradation(req: CellQuery):
    """④ 열화 추세: 충전·방전 구간별 정전용량·내부저항 추정. 팩 전류가 없으면 팩 평균 대비 상대값."""
    runs = data_client.load_runs(req.pack_id, req.start, req.end)
    result = degradation_pipeline.trend(degradation_pipeline.estimate_runs(runs), req.cell)
    record = {"pack_id": req.pack_id, "source": sorted({r["source"] for r in runs}), "estimated_at": _now(), **result}
    store.append("degradation", {k: v for k, v in record.items() if k != "points"})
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
    record = {**result, "model_version": production["version"], "predicted_at": _now()}
    store.append("rul", record)
    return record


@router.post("/anomaly", responses={409: {"description": "운영 중인 ⑥ 모델이 없음"}})
def anomaly(req: PackQuery):
    """⑥ 오토인코더: 정상 패턴으로 복원되지 않는 구간을 검토용 의심 구간으로 낸다 (시작·끝·최대 오차·의심 셀)."""
    production = registry.production("anomaly")
    if production is None:
        raise HTTPException(409, "운영 중인 ⑥ 오토인코더가 없음. /train/anomaly로 학습하고 승격해야 함")
    version = production["version"]
    det = anomaly_pipeline.Detector(registry.load_model("anomaly", version),
                                    registry.read_file("anomaly", version, "model.pt"))
    runs = data_client.load_runs(req.pack_id, req.start, req.end)
    segments = [s for run in runs for s in det.segments(run)]
    record = {"pack_id": req.pack_id, "model_version": version, "threshold": det.cfg["threshold"],
              "runs": len(runs), "segments": segments, "predicted_at": _now()}
    store.append("anomaly", {k: v for k, v in record.items() if k != "segments"} | {"n_segments": len(segments)})
    return record
