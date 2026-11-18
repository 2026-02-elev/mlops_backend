"""API Gateway와 주고받기 (api-gateway develop PR #5, /api/v1). 표준 라이브러리만 쓴다.

MLOps가 부르는 Gateway API
    GET  /api/v1/datasets/export   재학습용 원본 데이터 (PostgreSQL). 한 번에 최대 10000행이라 나눠 받는다
    POST /api/v1/ai/results        서버 AI 결과 저장 (ai_result_v1: ④ 열화, ⑤ 잔여 수명, ⑥ 의심 구간)

나눠 받기: Gateway에 다음 페이지 표시가 없어서, 마지막 행의 시각을 다음 요청의 start로 다시 주고
(run_id, sample_at)으로 중복을 거른다. Gateway가 sample_at, run_id 순으로 정렬하고 start를 포함(>=)하므로 빠지는 행이 없다.
같은 시각의 행이 한 페이지보다 많으면 더 나아갈 수 없어서 오류를 낸다 (실제로는 run 수만큼만 겹친다).

토큰: Gateway 쓰기 API에 인증이 붙으면 GATEWAY_TOKEN을 GATEWAY_TOKEN_HEADER 헤더로 보낸다 (헤더 이름은 Gateway 담당과 정하는 중).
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


def enabled() -> bool:
    return bool(config.gateway_url())


def _headers(write: bool) -> dict:
    h = {"Accept": "application/json"}
    if write:
        h["Content-Type"] = "application/json"
    if config.gateway_token():
        h[config.gateway_token_header()] = config.gateway_token()
    return h


def _request(method: str, path: str, params: dict | None = None, body: dict | None = None) -> tuple[int, dict]:
    """(상태 코드, JSON 본문). 연결 실패와 5xx는 짧게 쉬었다가 다시 시도하고, 4xx는 바로 돌려준다."""
    base = config.gateway_url().rstrip("/")
    if not base:
        raise GatewayError("GATEWAY_URL이 비어 있음")
    url = base + API + path
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    last = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(url, data=data, method=method, headers=_headers(body is not None))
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
                   page_limit: int | None = None) -> dict:
    """{"samples": [{run_id, sample_at, record_status, payload}], "runs": [...], "fault_events": [...], "pages": n}.
    기간을 끝까지 나눠 받아 합친다."""
    start, end = default_range(start, end)
    limit = page_limit or config.gateway_page_limit()
    seen, samples, runs, events, ev_ids = set(), [], {}, [], set()
    cur, pages = start, 0
    while True:
        status, body = _request("GET", "/datasets/export",
                                {"start": cur, "end": end, "device_id": device_id, "run_id": run_id, "limit": limit})
        if status != 200:
            raise GatewayError(f"/datasets/export {status}: {body.get('error', body)}", status)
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
        if len(page) < limit:
            break
        if new == 0:
            raise GatewayError(f"같은 시각({cur})의 행이 한 페이지({limit}행)보다 많아 더 받을 수 없음")
        cur = page[-1]["sample_at"]
    return {"samples": samples, "runs": list(runs.values()), "fault_events": events, "pages": pages}


def make_ai_result(kind: str, results: dict, device_id: str, model_version: str, run_id: str | None = None,
                   analyzed_at: str | None = None) -> dict:
    """ai_result_v1 문서. results 아래에 kind(degradation / rul / anomaly) 이름으로 결과를 담는다.
    스키마가 최상위 추가 필드를 막으므로(additionalProperties: false) 여기 있는 키만 쓴다."""
    return {
        "schema_version": "ai_result_v1",
        "result_id": f"mlops-{kind}-{uuid.uuid4().hex[:20]}",
        "run_id": run_id,
        "device_id": device_id,
        "model_version": model_version[:128],
        "analyzed_at": analyzed_at or _iso(datetime.now(timezone.utc)),
        "results": {kind: results, "source": "mlops"},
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
        raise GatewayError(f"/ai/results {status}: {body.get('error', body)} {body.get('details', '')}".strip(), status)
    return {"status": status, "created": bool(body.get("created", status == 201)),
            "result_id": body.get("result_id", doc["result_id"])}
