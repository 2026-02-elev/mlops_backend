"""서버 AI. 엣지가 못 하는 장기 분석을 맡는다. 결과는 기록해두고 웹 대시보드가 읽는다."""
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app.core import data_client, registry, store
from app.pipelines import degradation as degradation_pipeline
from app.pipelines import rul as rul_pipeline
from app.schemas import CellQuery, RulRequest

router = APIRouter(prefix="/predict", tags=["서버 AI"])


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@router.post("/degradation")
def degradation(req: CellQuery, window_s: float = 120.0):
    """④ 열화 추세: 구간별 정전용량·내부저항 추정값과 첫 구간 대비 변화율(%)."""
    d = data_client.load_telemetry(req.pack_id, req.start, req.end)
    if req.cell >= d["cell_v"].shape[1]:
        raise HTTPException(422, f"셀 번호 {req.cell}이 범위를 벗어남")
    result = degradation_pipeline.trend(degradation_pipeline.estimate(d, window_s), req.cell)
    record = {"pack_id": req.pack_id, "cell": req.cell, "window_s": window_s, "source": d.get("source", ""),
              "estimated_at": _now(), **result}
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


@router.post("/anomaly", responses={501: {"description": "미구현"}})
def anomaly(req: CellQuery):
    """⑥ 오토인코더: 재구성 오차와 검토용 의심 구간 목록."""
    raise HTTPException(501, "⑥ 오토인코더는 아직 구현되지 않음 (리그 정상 데이터 필요)")
