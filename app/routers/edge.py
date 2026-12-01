"""엣지 모델 배포 이력. 대시보드의 '어느 엣지가 어떤 버전인지'에 쓴다.

GET /edge/versions (GATEWAY_URL이 있을 때)
  엣지는 OTA 결과를 Gateway `POST /api/v1/ota/deployments`(ota_deployment_v1)로 보고한다.
  MLOps는 그 이력을 Gateway `GET /api/v1/ota/deployments`로 읽어 MLOps 이름으로 바꿔 돌려준다.
    model_name   residual / fault_classifier / load_classifier → model: residual / classifier / load_esr
    model_version  "fault_classifier-v3" → version: "v3" (gateway_version은 원래 값 그대로 둔다)
    status       success → applied, failed → failed, rolled_back → rolled_back
  지금 버전(current)은 장비·모델별 마지막 applied의 version, 또는 마지막 rolled_back의 previous_version
  (엣지는 되돌릴 때 시도했던 버전을 model_version에, 되돌아간 버전을 previous_version에 적는다).
  Gateway에 못 닿으면 MLOps 로컬 기록으로 대신 답하고 gateway_error에 이유를 적는다.

POST /edge/versions (사용 중단 예정)
  예전 OTA 에이전트(app.edge_ref) 호환용. 로컬 파일 저장소에만 쌓는다. 실제 엣지는 Gateway로 보고한다.
  로컬 기록의 상태: applied 적용 성공 / failed 검증 실패로 적용 안 함 / rolled_back 되돌림 (version은 되돌린 뒤의 버전)
"""
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Query

from app.core import gateway_client, store
from app.schemas import EdgeVersionReport

log = logging.getLogger(__name__)
router = APIRouter(prefix="/edge", tags=["엣지 버전"])
ACTIVE_STATUSES = ("applied", "rolled_back")
MLOPS_NAMES = {g: m for m, g in gateway_client.GATEWAY_MODEL_NAMES.items()}
STATUS_MAP = {"success": "applied", "failed": "failed", "rolled_back": "rolled_back"}


def _strip(gname: str, version: str | None) -> str | None:
    if version and version.startswith(f"{gname}-"):
        return version[len(gname) + 1:]
    return version


def from_gateway(item: dict) -> dict:
    """ota_deployment_v1 행 → MLOps 형식."""
    gname = item.get("model_name") or ""
    return {"device_id": item.get("device_id"), "model": MLOPS_NAMES.get(gname, gname), "model_name": gname,
            "version": _strip(gname, item.get("model_version")),
            "previous_version": _strip(gname, item.get("previous_version")),
            "gateway_version": item.get("model_version"),
            "status": STATUS_MAP.get(item.get("status"), item.get("status")),
            "deployed_at": item.get("deployed_at"), "detail": item.get("error_message") or "",
            "deployment_id": item.get("deployment_id"), "received_at": item.get("received_at")}


def current_versions(history: list[dict]) -> list[dict]:
    """장비·모델별 지금 버전. history는 시간순."""
    current = {}
    for r in history:
        if r["status"] == "applied":
            version = r["version"]
        elif r["status"] == "rolled_back":
            version = r.get("previous_version")
        else:
            continue
        if version:
            current[(r["device_id"], r["model"])] = {**r, "current_version": version}
    return list(current.values())


def _local(model: str | None, limit: int) -> dict:
    history = [r for r in store.read_all("edge_versions") if model is None or r.get("model") == model][-limit:]
    current = {}
    for r in history:
        if r["status"] in ACTIVE_STATUSES:
            current[(r["pack_id"], r["model"])] = r
    return {"source": "local", "current": list(current.values()), "history": history}


@router.post("/versions", status_code=201, deprecated=True)
def report_version(report: EdgeVersionReport):
    """예전 OTA 에이전트의 적용 결과 보고. 로컬에만 저장한다. 엣지는 Gateway `POST /ota/deployments`로 보고한다."""
    log.warning("POST /edge/versions는 사용 중단 예정: 엣지는 Gateway POST /api/v1/ota/deployments로 보고해야 함 "
                "(pack_id=%s model=%s)", report.pack_id, report.model)
    record = {**report.model_dump(), "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "deprecated": True}
    return store.append("edge_versions", record)


@router.get("/versions")
def list_versions(device_id: str | None = Query(None, description="이 장비의 이력만 (Gateway 이력일 때)"),
                  model: str | None = Query(None, description="MLOps 모델 이름 (residual / classifier / load_esr)"),
                  limit: int = Query(1000, ge=1, le=5000, description="최대 이력 행 수")):
    """장비·모델별 지금 버전과 배포 이력. GATEWAY_URL이 있으면 Gateway OTA 적용 이력(source=gateway), 아니면 로컬 기록.
    Gateway에 못 닿으면 MLOps 로컬 기록(source=local)으로 답하고 gateway_error에 이유를 적는다."""
    if not gateway_client.enabled():
        return _local(model, limit)
    gname = gateway_client.GATEWAY_MODEL_NAMES.get(model, model) if model else None
    try:
        items = gateway_client.list_deployments(device_id=device_id, model_name=gname, max_rows=limit)
    except gateway_client.GatewayError as e:
        log.warning("Gateway 배포 이력을 못 받아 로컬 기록으로 답함: %s", e)
        return {**_local(model, limit), "gateway_error": str(e)}
    history = sorted((from_gateway(i) for i in items), key=lambda r: (r["deployed_at"] or "", r["received_at"] or ""))
    return {"source": "gateway", "current": current_versions(history), "history": history}
