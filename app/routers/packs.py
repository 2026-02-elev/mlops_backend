"""팩 보정. 리그(팩)마다 다른 셀 정전용량 비율을 정상 충·방전 데이터로 구해 두고, 엣지가 받아 ②에 넣는다.

구한 보정값은 MLOps 저장소(DATA_DIR/calibration.jsonl)에 먼저 저장하고, GATEWAY_URL이 있으면
Gateway `PUT /api/v1/packs/{pack_id}/calibration`에도 저장한다 (엣지는 Gateway의 같은 경로 GET으로 받는다, ADR-004).
Gateway 저장이 실패해도 보정은 유지하고 결과를 응답·기록의 gateway 칸에 남긴다.
"""
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query

from app.core import data_client, gateway_client, store
from app.pipelines import calibration

router = APIRouter(prefix="/packs", tags=["팩 보정"])


@router.post("/{pack_id}/calibrate",
             responses={404: {"description": "기간·장비에 해당하는 데이터가 없음"},
                        422: {"description": "보정에 쓸 정상 충·방전 구간이 부족함"},
                        502: {"description": "DATA_SOURCE=gateway인데 Gateway에서 데이터를 받지 못함"}})
def calibrate(pack_id: str,
              start: datetime | None = Query(None, description="보정에 쓸 기간 시작 (셀이 건강할 때). 비우면 데이터 소스 기본값"),
              end: datetime | None = Query(None, description="기간 끝. 비우면 지금"),
              device_id: str | None = Query(None, description="데이터를 받을 장비. 비우면 전부")):
    """이 팩의 정상 운전 데이터로 셀 이득(보정값)을 구해 저장하고 Gateway에도 올린다. 셀이 건강할 때(리그 설치 직후) 실행한다."""
    try:
        runs = [r for r in data_client.load_runs(pack_id, start, end, device_id=device_id)
                if r["label"] is None or not r["label"].any()]
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except gateway_client.GatewayError as e:
        raise HTTPException(502, f"Gateway에서 데이터를 받지 못함: {e}")
    cal = calibration.estimate(runs)
    if cal is None:
        raise HTTPException(422, f"보정에 쓸 정상 충·방전 구간이 {calibration.MIN_SEGMENTS}개보다 적음")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {"pack_id": pack_id, **cal, "runs": len(runs), "created_at": now, "computed_at": now}
    record["gateway"] = gateway_client.put_calibration(pack_id, record)
    store.append("calibration", record)
    return record


@router.get("/{pack_id}/calibration", responses={404: {"description": "보정값이 아직 없음"}})
def get_calibration(pack_id: str):
    """이 팩의 최신 보정값 (MLOps 저장본). 엣지는 Gateway의 같은 경로에서 받는다. gateway 칸은 Gateway 저장 결과."""
    found = [r for r in store.read_all("calibration") if r.get("pack_id") == pack_id]
    if not found:
        raise HTTPException(404, f"{pack_id}의 보정값이 없음. POST /packs/{pack_id}/calibrate 먼저")
    return found[-1]
