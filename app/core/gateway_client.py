"""API Gateway와 주고받기 (api-gateway develop PR #5·#8, /api/v1). 표준 라이브러리만 쓴다.

MLOps가 부르는 Gateway API (모두 `Authorization: Bearer <MLOps 토큰>`을 붙인다)
    GET  /api/v1/datasets/export            재학습·분석용 원본 (텔레메트리, 고장 이벤트, diagnostics). 한 번에 최대 10000행이라 나눠 받는다
    POST /api/v1/ai/results                 서버 AI 결과 저장 (ai_result_v1: ④ 열화, ⑤ 잔여 수명, ⑥ 의심 구간)
    POST /api/v1/models                     엣지 모델 패키지 등록 (multipart: model, model_name, model_version, metadata)
    PUT  /api/v1/ota/targets/{model_name}   모델 종류별 배포 버전 지정 (롤백도 같은 요청)
    PUT  /api/v1/packs/{pack_id}/calibration  팩 보정값 저장 (엣지가 같은 경로 GET으로 받아 간다)
    GET  /api/v1/ota/deployments            엣지가 보고한 OTA 적용 이력 (ota_deployment_v1). GET /edge/versions가 읽는다
    GET  /api/v1/devices/{id}/ai-predictions  엣지 AI 판정 이력 (ai_prediction_v1). 오경보율 모니터링이 읽는다

실패 처리: 연결 실패·5xx는 짧게 다시 시도하고 GatewayError를 낸다. 401/403은 토큰 문제라는 설명을 붙인다.
부르는 쪽(API 응답, 스케줄러)은 GatewayError를 잡아 502나 기록으로 바꾸고 서비스는 계속 돈다.

나눠 받기: Gateway에 다음 페이지 표시가 없어서, 마지막 행의 시각을 다음 요청의 start로 다시 주고
(run_id, sample_at)으로 중복을 거른다. Gateway가 sample_at, run_id 순으로 정렬하고 start를 포함(>=)하므로 빠지는 행이 없다.
같은 시각의 행이 한 페이지보다 많으면 더 나아갈 수 없어서 오류를 낸다 (실제로는 run 수만큼만 겹친다).
diagnostics는 페이지마다 그 페이지 run들의 기록이 다시 오므로 diagnostic_hash로 중복을 거른다.

토큰: Gateway는 `Authorization: Bearer <MLOPS_API_TOKEN>`을 받는다. GATEWAY_TOKEN에 그 값을 넣는다.

모델 이름: MLOps(residual, classifier, load_esr)와 Gateway(residual, fault_classifier, load_classifier)가 다르다.
Gateway의 model_version은 모든 종류에서 유일해야 해서 `{Gateway 이름}-{MLOps 버전}`(예: fault_classifier-v2)으로 올린다.
올리는 파일은 MLOps OTA 패키지 zip 그대로다 (manifest, 파일별 체크섬, 테스트 벡터). Gateway 허용 확장자에 맞춰 .bin으로 보낸다.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

from app import config

API = "/api/v1"
RETRIES = 3
TIMEOUT_S = 60


class GatewayError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


GATEWAY_MODEL_NAMES = {"residual": "residual", "classifier": "fault_classifier", "load_esr": "load_classifier"}


def enabled() -> bool:
    return bool(config.gateway_url())


def _hint(status: int | None) -> str:
    if status in (401, 403):
        return " (GATEWAY_TOKEN이 Gateway의 MLOPS_API_TOKEN과 같은지 확인)"
    if status == 503:
        return " (Gateway의 DB 등 의존 서비스가 응답하지 않음)"
    return ""


def _fail(path: str, status: int, body: dict) -> "GatewayError":
    err = body.get("error", body)
    if isinstance(err, dict):
        err = err.get("message") or err
    return GatewayError(f"{path} {status}: {err}{_hint(status)}", status)


def _headers(content_type: str | None) -> dict:
    h = {"Accept": "application/json"}
    if content_type:
        h["Content-Type"] = content_type
    token = config.gateway_token()
    if token:
        name = config.gateway_token_header()
        if name.lower() == "authorization" and not token.lower().startswith("bearer "):
            token = f"Bearer {token}"
        h[name] = token
    return h


def _request(method: str, path: str, params: dict | None = None, body: dict | None = None,
             raw: bytes | None = None, content_type: str | None = None) -> tuple[int, dict]:
    """(상태 코드, JSON 본문). 연결 실패와 5xx는 짧게 쉬었다가 다시 시도하고, 4xx는 바로 돌려준다.
    body는 JSON으로, raw는 content_type과 함께 그대로 보낸다 (모델 업로드 multipart)."""
    base = config.gateway_url().rstrip("/")
    if not base:
        raise GatewayError("GATEWAY_URL이 비어 있음")
    url = base + API + path
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    if body is not None:
        raw, content_type = json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json"
    data = raw
    last = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(url, data=data, method=method, headers=_headers(content_type))
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            payload = _json_or_text(e.read())
            if e.code < 500:
                return e.code, payload
            last = GatewayError(f"Gateway {e.code}: {payload}", e.code)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = GatewayError(f"Gateway 연결 실패: {e}")
        time.sleep(0.5 * (2 ** attempt))
    raise last


def _json_or_text(raw: bytes) -> dict:
    try:
        return json.loads(raw or b"{}")
    except ValueError:
        return {"text": raw.decode("utf-8", "replace")[:500]}


def _iso(t) -> str:
    if isinstance(t, str):
        return t
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def default_range(start=None, end=None) -> tuple[str, str]:
    """(start, end) ISO 8601. 비어 있으면 end = 지금, start = end - GATEWAY_LOOKBACK_DAYS."""
    now = datetime.now(timezone.utc)
    if start is not None:
        return _iso(start), _iso(end if end is not None else now)
    base = end if isinstance(end, datetime) else now
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)
    return _iso(base - timedelta(days=config.gateway_lookback_days())), _iso(end if end is not None else now)


def export_dataset(start=None, end=None, device_id: str | None = None, run_id: str | None = None,
                   page_limit: int | None = None, max_samples: int | None = None) -> dict:
    """{"samples": [{run_id, sample_at, record_status, payload}], "runs", "fault_events", "diagnostics", "pages",
    "truncated"}. 기간을 끝까지 나눠 받아 합친다. 텔레메트리가 max_samples(기본 GATEWAY_MAX_SAMPLES)행을 넘으면
    거기서 멈추고 truncated=true (메모리 보호, 앞쪽 = 오래된 행까지만)."""
    start, end = default_range(start, end)
    limit = page_limit or config.gateway_page_limit()
    cap = config.gateway_max_samples() if max_samples is None else max_samples
    truncated = False
    seen, samples, runs, events, ev_ids = set(), [], {}, [], set()
    diags, diag_ids = [], set()
    cur, pages = start, 0
    while True:
        status, body = _request("GET", "/datasets/export",
                                {"start": cur, "end": end, "device_id": device_id, "run_id": run_id, "limit": limit})
        if status != 200:
            raise _fail("/datasets/export", status, body)
        pages += 1
        data = body.get("data") or {}
        page = data.get("samples") or []
        new = 0
        for s in page:
            key = (s.get("run_id"), s.get("sample_at"))
            if key in seen:
                continue
            seen.add(key)
            samples.append(s)
            new += 1
        for r in data.get("runs") or []:
            runs[r["run_id"]] = r
        for e in data.get("fault_events") or []:
            if e.get("event_id") not in ev_ids:
                ev_ids.add(e.get("event_id"))
                events.append(e)
        for d in data.get("diagnostics") or []:
            key = d.get("diagnostic_hash") or json.dumps(d.get("payload"), sort_keys=True)
            if key not in diag_ids:
                diag_ids.add(key)
                diags.append(d)
        if len(page) < limit:
            break
        if cap and len(samples) >= cap:
            truncated = True
            break
        if new == 0:
            raise GatewayError(f"같은 시각({cur})의 행이 한 페이지({limit}행)보다 많아 더 받을 수 없음")
        cur = page[-1]["sample_at"]
    return {"samples": samples, "runs": list(runs.values()), "fault_events": events, "diagnostics": diags,
            "pages": pages, "truncated": truncated}


def make_ai_result(kind: str, results: dict, device_id: str, model_version: str, run_id: str | None = None,
                   analyzed_at: str | None = None) -> dict:
    """ai_result_v1 문서. results 아래에 kind(degradation / rul / anomaly) 이름으로 결과를 담고,
    조회하는 쪽이 종류로 거를 수 있게 results.kind에도 같은 값을 적는다 (형식은 docs/AI_RESULTS.md).
    Gateway 스키마가 최상위와 results 안의 추가 키를 막으므로(additionalProperties: false) 여기 있는 키만 쓴다."""
    return {
        "schema_version": "ai_result_v1",
        "result_id": f"mlops-{kind}-{uuid.uuid4().hex[:20]}",
        "run_id": run_id,
        "device_id": device_id,
        "model_version": model_version[:128],
        "analyzed_at": analyzed_at or _iso(datetime.now(timezone.utc)),
        "results": {"kind": kind, kind: results},
    }


def publish_result(kind: str, results: dict, device_id: str | None, model_version: str,
                   run_id: str | None = None) -> dict:
    """서버 AI 결과를 Gateway에 저장한다. 실패해도 예외를 내지 않고 이유를 돌려준다 (분석 응답은 그대로 나가야 하므로).
    GATEWAY_URL이 없으면 보내지 않는다."""
    if not enabled():
        return {"published": False, "reason": "GATEWAY_URL이 비어 있어 보내지 않음"}
    if not device_id:
        return {"published": False, "reason": "device_id 없음 (요청의 device_id 또는 DEVICE_ID 설정 필요)"}
    doc = make_ai_result(kind, results, device_id, model_version, run_id)
    try:
        return {"published": True, **post_ai_result(doc)}
    except GatewayError as e:
        return {"published": False, "status": e.status, "reason": str(e), "result_id": doc["result_id"]}


def post_ai_result(doc: dict) -> dict:
    """{"status", "created", "result_id"}. 이미 저장된 결과(200)는 created=false. 4xx는 GatewayError."""
    status, body = _request("POST", "/ai/results", body=doc)
    if status not in (200, 201):
        raise GatewayError(f"/ai/results {status}: {body.get('error', body)} {body.get('details', '')}".strip()
                           + _hint(status), status)
    return {"status": status, "created": bool(body.get("created", status == 201)),
            "result_id": body.get("result_id", doc["result_id"])}


# ---- 엣지 모델 배포 (Gateway OTA) ----

def gateway_version(name: str, version: str) -> str:
    return f"{GATEWAY_MODEL_NAMES[name]}-{version}"


def _multipart(fields: dict, file_field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    boundary = f"----cellguard{uuid.uuid4().hex}"
    out = []
    for k, v in fields.items():
        out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
               f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8"))
    out.append(data)
    out.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


def register_model(name: str, version: str, package: bytes, metadata: dict) -> dict:
    """POST /models. 이미 같은 버전이 있으면(409) 새로 올리지 않고 already=true. 그 밖의 4xx는 GatewayError."""
    gv = gateway_version(name, version)
    body, ctype = _multipart({"model_name": GATEWAY_MODEL_NAMES[name], "model_version": gv,
                              "metadata": json.dumps(metadata, ensure_ascii=False)},
                             "model", f"{gv}.bin", package)
    status, resp = _request("POST", "/models", raw=body, content_type=ctype)
    if status == 201:
        return {"model_version": gv, "registered": True, "already": False}
    if status == 409:
        return {"model_version": gv, "registered": False, "already": True}
    raise _fail("/models", status, resp)


def set_target(name: str, version: str) -> dict:
    """PUT /ota/targets/{model_name}: 엣지가 받을 버전을 이 버전으로 (롤백도 같은 요청)."""
    gname, gv = GATEWAY_MODEL_NAMES[name], gateway_version(name, version)
    status, resp = _request("PUT", f"/ota/targets/{gname}", body={"model_version": gv})
    if status != 200:
        raise _fail(f"/ota/targets/{gname}", status, resp)
    return {"model_name": gname, "model_version": gv, "updated_at": resp.get("updated_at")}


def sync_promoted(name: str, version: str) -> dict:
    """운영으로 올린 엣지 모델을 Gateway에 등록하고 배포 버전으로 지정한다. 예외를 내지 않고 결과를 돌려준다.
    ④⑤⑥은 서버 전용이라 엣지 배포 대상이 아니다."""
    if not enabled():
        return {"synced": False, "reason": "GATEWAY_URL이 비어 있어 보내지 않음"}
    if name not in GATEWAY_MODEL_NAMES:
        return {"synced": False, "reason": f"{name}은 서버 전용 모델이라 엣지 배포 대상이 아님"}
    from app.core import packaging, registry    # registry → gateway_client 순환을 피한다
    m = registry.get(name, version)
    built = packaging.build(name, version)
    if m is None or built is None:
        return {"synced": False, "reason": f"{name} {version} 모델이 없음"}
    data, sha = built
    metadata = {"mlops_name": name, "mlops_version": version, "package": "cellguard_ota_zip", "package_sha256": sha,
                "metrics": {k: v for k, v in (m.get("metrics") or {}).items() if isinstance(v, (int, float, str))},
                "gate_passed": (m.get("gate") or {}).get("passed"), "data_sources": (m.get("data_range") or {}).get("sources")}
    try:
        reg = register_model(name, version, data, metadata)
        target = set_target(name, version)
    except GatewayError as e:
        return {"synced": False, "status": e.status, "reason": str(e), "at": _iso(datetime.now(timezone.utc))}
    if reg["already"]:   # 롤백 등으로 이미 등록된 버전: Gateway에 있는 파일은 처음 올린 것이므로 그 체크섬을 남긴다
        sha = (m.get("gateway") or {}).get("package_sha256") or sha
    return {"synced": True, **reg, "target": target, "package_sha256": sha, "at": _iso(datetime.now(timezone.utc))}


# ---- 팩 보정, 배포 이력, 엣지 AI 판정 ----

def put_calibration(pack_id: str, calibration: dict) -> dict:
    """PUT /packs/{pack_id}/calibration. 본문은 MLOps가 구한 보정 JSON 그대로. 예외를 내지 않고 결과를 돌려준다
    (보정값은 MLOps에 먼저 저장했으므로 Gateway 저장 실패는 치명적이지 않다)."""
    at = _iso(datetime.now(timezone.utc))
    if not enabled():
        return {"saved": False, "reason": "GATEWAY_URL이 비어 있어 보내지 않음", "at": at}
    path = f"/packs/{urllib.parse.quote(pack_id, safe='')}/calibration"
    try:
        status, resp = _request("PUT", path, body=calibration)
    except GatewayError as e:
        return {"saved": False, "status": e.status, "reason": str(e), "at": at}
    if status not in (200, 201):
        return {"saved": False, "status": status, "reason": str(_fail(path, status, resp)), "at": at}
    return {"saved": True, "status": status, "at": at}


def _paged(path: str, params: dict, max_rows: int, page: int = 1000) -> list[dict]:
    """{total, has_more, items} 형식의 목록 API를 offset으로 끝까지(최대 max_rows행) 받는다."""
    items, offset = [], 0
    while len(items) < max_rows:
        status, body = _request("GET", path, {**params, "offset": offset, "limit": min(page, max_rows - len(items))})
        if status != 200:
            raise _fail(path, status, body)
        got = body.get("items") or []
        items += got
        if not body.get("has_more") or not got:
            break
        offset += len(got)
    return items


def list_deployments(device_id: str | None = None, model_name: str | None = None, start=None, end=None,
                     max_rows: int = 1000) -> list[dict]:
    """GET /ota/deployments: 엣지가 보고한 적용 이력 (deployment_id, device_id, model_name, model_version,
    previous_version, status, deployed_at, error_message, received_at)."""
    params = {"device_id": device_id, "model_name": model_name,
              "from": _iso(start) if start else None, "to": _iso(end) if end else None}
    return _paged("/ota/deployments", params, max_rows)


def device_predictions(device_id: str, start=None, end=None, max_rows: int = 5000) -> list[dict]:
    """GET /devices/{id}/ai-predictions: 엣지 AI 판정 (ai_prediction_v1 행 + 원본 payload).
    장비가 Gateway에 없으면(404) 빈 목록."""
    params = {"from": _iso(start) if start else None, "to": _iso(end) if end else None, "include_payload": "true"}
    try:
        return _paged(f"/devices/{urllib.parse.quote(device_id, safe='')}/ai-predictions", params, max_rows)
    except GatewayError as e:
        if e.status == 404:
            return []
        raise
