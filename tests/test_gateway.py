"""API Gateway 연동 확인. api-gateway PR #5와 같은 규칙으로 동작하는 가짜 Gateway를 띄워 실제 HTTP로 주고받는다.
실행: python -m pytest -q -p no:cacheprovider tests/test_gateway.py"""
import json
import re
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")
AI_RESULT_KEYS = {"schema_version", "result_id", "run_id", "device_id", "model_version", "analyzed_at", "results"}
T0 = datetime(2026, 11, 18, 0, 0, tzinfo=timezone.utc)


def _iso(t):
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _record(session, k, cycle, scen, phase, v, fr=None):
    return {"schema_version": "normalized_sample_v1", "run_id": session, "device_id": "pi-test", "pack_id": "pack-01",
            "sample_id": f"{session}:sample:{k}", "message_id": f"{session}:{k:06d}", "t_sim_s": float(k),
            "timestamp_utc": _iso(T0 + timedelta(seconds=k)), "cycle_id": cycle, "scenario_id": scen, "phase": phase,
            "source": "measured_normal", "cell_voltage_v": v, "voltage_quality": "VALID", "record_status": "OK",
            "cell_temperature_c": [23.0] * 4, "temperature_quality": ["VALID"] * 4, "pack_current_a": None,
            "current_quality": "INA219_UNAVAILABLE", "charge_commanded": False, "discharge_commanded": False,
            "trip_reason": "NONE", "controller_state": "READY",
            "fault_requested": fr or {"type": "NONE", "cell_id": None, "active": False}}


def _samples():
    """세션 2개가 같은 시각에 기록 (같은 sample_at이 두 run에 겹침). 세션마다 control 40줄 + leak 40줄."""
    rows = []
    for session in ("run-20261118T000000Z-aaaa", "run-20261118T000000Z-bbbb"):
        k = 0
        for cycle, scen in ((1, "control"), (2, "leak")):
            for j in range(40):
                fr = {"type": "LEAK", "cell_id": 3, "active": True} if scen == "leak" and 10 <= j < 20 else None
                v = [0.5, 0.5, 0.5 - (0.002 * max(0, j - 9) if fr else 0.0), 0.5]
                rec = _record(session, k, cycle, scen, "leak_injection" if fr else "baseline", v, fr)
                rows.append({"run_id": session, "sample_at": rec["timestamp_utc"], "record_status": "OK", "payload": rec})
                k += 1
    return rows


class FakeGateway(BaseHTTPRequestHandler):
    """PR #5의 /datasets/export와 /ai/results 규칙을 흉내 낸다 (정렬, start 포함·end 제외, LIMIT, 스키마, 중복, 장비 FK)."""
    samples, results, devices, token, seen_headers = [], {}, {"pi-test"}, None, []

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path != "/api/v1/datasets/export":
            return self._send(404, {"error": "not found"})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        limit = int(q.get("limit", 1000))
        if not (ISO.match(q.get("start", "")) and ISO.match(q.get("end", ""))) or not 1 <= limit <= 10000:
            return self._send(400, {"error": "start/end, device_id, run_id, limit(1~10000)을 확인하세요."})
        start, end = (datetime.fromisoformat(q[k].replace("Z", "+00:00")) for k in ("start", "end"))
        rows = [s for s in self.samples
                if start <= datetime.fromisoformat(s["sample_at"].replace("Z", "+00:00")) < end
                and (not q.get("run_id") or s["run_id"] == q["run_id"])]
        rows = sorted(rows, key=lambda s: (s["sample_at"], s["run_id"]))[:limit]
        runs = [{"run_id": r, "device_id": "pi-test", "pack_id": "pack-01"} for r in sorted({s["run_id"] for s in rows})]
        self._send(200, {"schema_version": "cellguard_dataset_export_v1", "label_included": False,
                         "counts": {"telemetry": len(rows)}, "data": {"samples": rows, "runs": runs, "fault_events": []}})

    def do_POST(self):
        FakeGateway.seen_headers.append(dict(self.headers))
        if urlparse(self.path).path != "/api/v1/ai/results":
            return self._send(404, {"error": "not found"})
        if FakeGateway.token and self.headers.get("X-Api-Token") != FakeGateway.token:
            return self._send(401, {"error": "토큰이 필요합니다."})
        doc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        bad = (set(doc) - AI_RESULT_KEYS or doc.get("schema_version") != "ai_result_v1"
               or not doc.get("results") or not ISO.match(doc.get("analyzed_at", "")))
        if bad:
            return self._send(400, {"error": "AI 결과 JSON 형식이 올바르지 않습니다."})
        if doc["device_id"] not in self.devices:
            return self._send(400, {"error": "등록되지 않은 device_id입니다."})
        if doc["result_id"] in self.results:
            return self._send(200, {"message": "이미 저장된 AI 결과입니다.", "result_id": doc["result_id"], "created": False})
        FakeGateway.results[doc["result_id"]] = doc
        self._send(201, {"message": "AI 결과 저장 성공", "result_id": doc["result_id"], "created": True})


@pytest.fixture()
def gateway(monkeypatch, tmp_path):
    FakeGateway.samples, FakeGateway.results, FakeGateway.token, FakeGateway.seen_headers = _samples(), {}, None, []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    monkeypatch.setenv("GATEWAY_URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("GATEWAY_LOOKBACK_DAYS", "3650")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    yield FakeGateway
    srv.shutdown()


def test_export_pages_through_ties_without_loss(gateway):
    from app.core import gateway_client
    out = gateway_client.export_dataset(T0 - timedelta(hours=1), T0 + timedelta(hours=1), page_limit=7)
    keys = [(s["run_id"], s["sample_at"]) for s in out["samples"]]
    assert len(keys) == len(set(keys)) == 160          # 두 세션 × 80줄, 같은 시각이 겹쳐도 빠지거나 중복되지 않음
    assert out["pages"] > 20 and len(out["runs"]) == 2


def test_data_source_gateway_builds_labeled_cycle_runs(gateway, monkeypatch):
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    from app.core import data_client
    runs = data_client.load_runs("pack-01", T0 - timedelta(hours=1), T0 + timedelta(hours=1))
    assert len(runs) == 4                              # 세션 2 × cycle 2
    leak = [r for r in runs if r["label"].any()]
    assert len(leak) == 2 and all((r["label"][10:20, 2] == 2).all() for r in leak)
    assert {r["device_id"] for r in runs} == {"pi-test"} and {r["split"] for r in runs} <= {"train", "val", "test"}
    with pytest.raises(FileNotFoundError):                                  # 다른 팩은 걸러져 데이터가 없음
        data_client.load_runs("pack-99", T0 - timedelta(hours=1), T0 + timedelta(hours=1))


def test_publish_result_dedup_token_and_unknown_device(gateway, monkeypatch):
    from app.core import gateway_client
    doc = gateway_client.make_ai_result("rul", {"rul_cycles": 1200}, "pi-test", "rul-v1")
    assert set(doc) == {"schema_version", "result_id", "run_id", "device_id", "model_version", "analyzed_at", "results"}
    assert gateway_client.post_ai_result(doc)["created"] is True
    assert gateway_client.post_ai_result(doc)["created"] is False           # 같은 결과는 한 번만 저장
    assert gateway_client.publish_result("rul", {"x": 1}, "pi-unknown", "rul-v1")["published"] is False
    assert gateway_client.publish_result("rul", {"x": 1}, None, "rul-v1")["published"] is False

    gateway.token = "secret"
    assert gateway_client.publish_result("rul", {"x": 1}, "pi-test", "rul-v1")["status"] == 401
    monkeypatch.setenv("GATEWAY_TOKEN", "secret")
    assert gateway_client.publish_result("rul", {"x": 1}, "pi-test", "rul-v1")["published"] is True
    assert gateway.seen_headers[-1].get("X-Api-Token") == "secret"

    monkeypatch.setenv("GATEWAY_URL", "")
    assert gateway_client.publish_result("rul", {"x": 1}, "pi-test", "rul-v1")["published"] is False


def test_predict_errors_are_404_and_502_not_500(gateway, monkeypatch):
    """실제 Gateway로 확인하다 찾은 문제: 데이터가 없는 장비를 요청하면 500이 났다."""
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    from fastapi.testclient import TestClient

    from app.core import gateway_client
    from app.main import app
    q = {"cell": 1, "start": _iso(T0 - timedelta(hours=1)), "end": _iso(T0 + timedelta(hours=1))}
    with TestClient(app) as c:
        assert c.post("/predict/degradation", json={**q, "pack_id": "pack-99"}).status_code == 404
        monkeypatch.setattr(gateway_client, "RETRIES", 1)
        monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")          # 열려 있지 않은 포트
        assert c.post("/predict/degradation", json=q).status_code == 502


def test_predict_degradation_saves_result_to_gateway(gateway, monkeypatch):
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    monkeypatch.setenv("RETRAIN_INTERVAL_MIN", "0")
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        body = c.post("/predict/degradation", json={"cell": 3, "start": _iso(T0 - timedelta(hours=1)),
                                                    "end": _iso(T0 + timedelta(hours=1))}).json()
    assert body["gateway"]["published"] is True, body["gateway"]
    saved = gateway.results[body["gateway"]["result_id"]]
    assert saved["device_id"] == "pi-test" and saved["model_version"].startswith("degradation-estimator-")
    assert saved["results"]["degradation"]["cell"] == 3 and saved["results"]["source"] == "mlops"
