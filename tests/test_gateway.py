"""API Gateway 연동 확인. api-gateway develop PR #5·#8과 같은 규칙으로 동작하는 가짜 Gateway를 띄워 실제 HTTP로 주고받는다.
실행: python -m pytest -q -p no:cacheprovider tests/test_gateway.py"""
import email.parser
import email.policy
import hashlib
import io
import json
import re
import threading
import zipfile
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")
AI_RESULT_KEYS = {"schema_version", "result_id", "run_id", "device_id", "model_version", "analyzed_at", "results"}
GW_NAMES = {"residual", "fault_classifier", "load_classifier"}
T0 = datetime(2026, 11, 18, 0, 0, tzinfo=timezone.utc)
SESSIONS = ("run-20261118T000000Z-aaaa", "run-20261118T000000Z-bbbb")
TOKEN = "test-mlops-token"


def _iso(t):
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _record(session, k, cycle, scen, phase, v, fr=None):
    return {"schema_version": "normalized_sample_v1", "run_id": session, "device_id": "pi-test", "pack_id": "pack-01",
            "sample_id": f"{session}:sample:{k}", "message_id": f"{session}:{k:06d}", "t_sim_s": float(k),
            "timestamp_utc": _iso(T0 + timedelta(seconds=k)), "cycle_id": cycle, "scenario_id": scen, "phase": phase,
            "experiment_context": {"phase_index": 100 * cycle + (1 if phase == "leak_injection" else 0)},
            "nano_millis": 1000 * k, "source": "measured_normal", "cell_voltage_v": v, "voltage_quality": "VALID",
            "record_status": "OK", "cell_temperature_c": [23.0] * 4, "temperature_quality": ["VALID"] * 4,
            "pack_current_a": None, "current_quality": "INA219_UNAVAILABLE", "charge_commanded": False,
            "discharge_commanded": False, "trip_reason": "NONE", "controller_state": "READY",
            "fault_requested": fr or {"type": "NONE", "cell_id": None, "active": False}}


def _samples():
    """세션 2개가 같은 시각에 기록 (같은 sample_at이 두 run에 겹침). 세션마다 control 40줄 + leak 40줄."""
    rows = []
    for session in SESSIONS:
        k = 0
        for cycle, scen in ((1, "control"), (2, "leak")):
            for j in range(40):
                fr = {"type": "LEAK", "cell_id": 3, "active": True} if scen == "leak" and 10 <= j < 20 else None
                v = [0.5, 0.5, round(0.5 - (0.002 * max(0, j - 9) if fr else 0.0), 3), 0.5]
                rec = _record(session, k, cycle, scen, "leak_injection" if fr else "baseline", v, fr)
                rows.append({"run_id": session, "sample_at": rec["timestamp_utc"], "record_status": "OK", "payload": rec})
                k += 1
    return rows


def _diag(session, k, kind, payload_extra, details):
    p = {"schema_version": "diagnostic_record_v1", "device_id": "pi-test", "pack_id": "pack-01", "run_id": session,
         "occurred_at": _iso(T0 + timedelta(seconds=k, milliseconds=400)), "kind": kind, "details": details,
         **payload_extra}
    return {"diagnostic_hash": hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest(),
            "device_id": "pi-test", "run_id": session, "occurred_at": p["occurred_at"], "kind": kind, "payload": p}


def _loaded_v3(session, k, esr_mask, extra_mv=60, direction="DISCHARGE", invalid=False):
    """엣지 v3 형식 LOADED_SAMPLE: 직전 휴지 전압(셀당 0.5 V)에서 50 mV 강하, ESR 셀은 extra_mv 더."""
    mv = [450 - (extra_mv if esr_mask >> c & 1 else 0) for c in range(4)]
    if invalid:
        mv[1] = -32768
    return _diag(session, k, "LOADED_SAMPLE", {}, {"phase": "esr_injection" if esr_mask else "control_load",
                                                   "cycle_id": None, "nano_send_ms": 1000 * k + 420,
                                                   "nano_ms": 1000 * k + 400, "direction": direction,
                                                   "esr_mask": esr_mask, "cells_mv": mv})


def _diagnostics():
    rows = []
    for s in SESSIONS:
        for i, k in enumerate(range(2, 38)):                 # control cycle 구간 (셀 전압 0.5 V)
            rows.append(_loaded_v3(s, k, 0))                  # 정상 부하
            rows.append(_loaded_v3(s, k, 1 << (i % 4)))       # 셀 하나 ESR
        rows.append(_loaded_v3(s, 3, 0b0011))                 # ESR 두 셀 (복합) → 라벨 -1
        rows.append(_loaded_v3(s, 4, 0, invalid=True))        # 측정 실패 셀 → 제외
        rows.append(_loaded_v3(s, 5, 0, direction="CHARGE"))  # 충전 부하 → 제외
        # 수집기 1.3.3 형식: 요청 셀이 experiment_context에, phase가 최상위에
        rows.append(_diag(s, 6, "LOADED_SAMPLE",
                          {"phase": "esr_injection", "cycle_id": 1,
                           "experiment_context": {"requested": {"esr_cell": 4}, "nano_boot_epoch": 0, "phase_index": 100}},
                          {"nano_ms": 6400, "direction": 2, "esr_mask": 8, "cells_mv": [450, 450, 450, 390]}))
    # 세션 aaaa의 누설 주입 phase(phase_index 201)는 중단됨 → 그 구간 학습 제외
    rows.append(_diag(SESSIONS[0], 50, "experiment_phase", {}, {"phase_index": 201, "state": "STARTED"}))
    rows.append(_diag(SESSIONS[0], 59, "experiment_phase", {}, {"phase_index": 201, "state": "ABORTED"}))
    return rows


def ai_result_errors(doc):
    """api-gateway develop(PR #11)의 ai_result_v1 스키마와 값 검사 중 MLOps 결과에 걸릴 수 있는 규칙."""
    res, errors = doc["results"], []
    kind = res.get("kind")
    if kind not in ("degradation", "rul", "anomaly") or set(res) != {"kind", kind}:
        return [f"results 키는 kind와 {kind}만 허용: {sorted(res)}"]
    r = res[kind]
    if kind == "degradation":
        points = r.get("points") or []
        if not 1 <= len(points) <= 200 or not r.get("latest") or r.get("n_points", 0) < len(points):
            errors.append("points 1~200개, latest, n_points")
        for p in points + [r.get("latest") or {}]:
            if not (isinstance(p.get("start_at"), str) and isinstance(p.get("end_at"), str)
                    and isinstance(p.get("esr_jump_mv"), (int, float)) and p.get("cell", r["cell"]) == r["cell"]):
                errors.append(f"점 형식: {p}")
    elif kind == "rul":
        lo, hi = r.get("interval_95") or [None, None]
        if not (r.get("pack_id") and r.get("cell") in (1, 2, 3, 4) and isinstance(r.get("rul_cycles"), int)
                and isinstance(lo, int) and isinstance(hi, int) and lo <= hi and r.get("unit") == "cycles"):
            errors.append(f"rul 형식: {r}")
    else:
        segs = r.get("segments", [])
        if not doc.get("run_id"):
            errors.append("anomaly 결과에는 Gateway run_id가 필요합니다.")
        if len(segs) > 100 or r["n_segments"] < len(segs) or (not r["truncated"] and r["n_segments"] != len(segs)):
            errors.append("segments 개수")
        for s in segs:
            if not (isinstance(s.get("start_at"), str) and isinstance(s.get("end_at"), str)
                    and s.get("suspect_cell") in (1, 2, 3, 4) and len(s.get("cell_share", [])) == 4):
                errors.append(f"구간 형식: {s}")
    return errors


class FakeGateway(BaseHTTPRequestHandler):
    """PR #5·#8 규칙: export(정렬, start 포함·end 제외, LIMIT, diagnostics), /ai/results(스키마, 중복, 장비 FK),
    /models(multipart, 종류, 확장자, 같은 버전 409), /ota/targets(종류별 배포 버전), 쓰기 API Bearer 토큰."""
    samples, diagnostics, results, models, targets = [], [], {}, {}, {}
    deployments, predictions, calibrations = [], [], {}
    devices, token, seen_headers = {"pi-test"}, None, []

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        FakeGateway.seen_headers.append(dict(self.headers))
        if FakeGateway.token is None:
            return True
        if self.headers.get("Authorization") != f"Bearer {FakeGateway.token}":
            self._send(401, {"error": "Bearer 토큰이 필요합니다."})
            return False
        return True

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def _list(self, items, q):
        """목록 API 공통 형식 {total, has_more, items} (offset·limit 1~1000)."""
        offset, limit = int(q.get("offset", 0)), int(q.get("limit", 100))
        if not 1 <= limit <= 1000:
            return self._send(400, {"error": "limit은 1~1000"})
        page = items[offset:offset + limit]
        return self._send(200, {"total": len(items), "has_more": offset + len(page) < len(items), "items": page})

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if not self._authorized():
            return
        if u.path == "/api/v1/ota/deployments":
            rows = [d for d in self.deployments if all(not q.get(k) or d[k] == q[k] for k in ("device_id", "model_name"))]
            return self._list(sorted(rows, key=lambda d: d["deployed_at"], reverse=True), q)
        m = re.match(r"^/api/v1/devices/([^/]+)/ai-predictions$", u.path)
        if m:
            if m.group(1) not in self.devices:
                return self._send(404, {"error": {"code": "NOT_FOUND", "message": "장비가 없습니다."}})
            rows = [p if q.get("include_payload") == "true" else {k: v for k, v in p.items() if k != "payload"}
                    for p in self.predictions if p["device_id"] == m.group(1)]
            return self._list(rows, q)
        if u.path != "/api/v1/datasets/export":
            return self._send(404, {"error": "not found"})
        limit = int(q.get("limit", 1000))
        if not (ISO.match(q.get("start", "")) and ISO.match(q.get("end", ""))) or not 1 <= limit <= 10000:
            return self._send(400, {"error": "start/end, device_id, run_id, limit(1~10000)을 확인하세요."})
        start, end = (datetime.fromisoformat(q[k].replace("Z", "+00:00")) for k in ("start", "end"))

        def inside(t):
            return start <= datetime.fromisoformat(t.replace("Z", "+00:00")) < end
        rows = [s for s in self.samples if inside(s["sample_at"]) and (not q.get("run_id") or s["run_id"] == q["run_id"])]
        rows = sorted(rows, key=lambda s: (s["sample_at"], s["run_id"]))[:limit]
        run_ids = {s["run_id"] for s in rows}
        diags = [d for d in self.diagnostics if d["run_id"] in run_ids and inside(d["occurred_at"])]
        runs = [{"run_id": r, "device_id": "pi-test", "pack_id": "pack-01"} for r in sorted(run_ids)]
        self._send(200, {"schema_version": "cellguard_dataset_export_v1", "label_included": False,
                         "counts": {"telemetry": len(rows), "diagnostics": len(diags)},
                         "data": {"samples": rows, "runs": runs, "fault_events": [], "diagnostics": diags}})

    def do_POST(self):
        path = urlparse(self.path).path
        if not self._authorized():
            return
        if path == "/api/v1/ai/results":
            doc = json.loads(self._body())
            bad = (set(doc) - AI_RESULT_KEYS or doc.get("schema_version") != "ai_result_v1"
                   or not doc.get("results") or not ISO.match(doc.get("analyzed_at", "")))
            if bad:
                return self._send(400, {"error": "AI 결과 JSON 형식이 올바르지 않습니다."})
            errors = ai_result_errors(doc)
            if errors:
                return self._send(400, {"error": "AI 분석 결과 값이 올바르지 않습니다.", "details": errors})
            if doc["device_id"] not in self.devices:
                return self._send(400, {"error": "등록되지 않은 device_id입니다."})
            if doc["result_id"] in self.results:
                return self._send(200, {"result_id": doc["result_id"], "created": False})
            FakeGateway.results[doc["result_id"]] = doc
            return self._send(201, {"result_id": doc["result_id"], "created": True})
        if path == "/api/v1/models":
            raw = self._body()
            msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + raw)
            fields, file = {}, None
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if part.get_filename():
                    file = (part.get_filename(), part.get_payload(decode=True))
                else:
                    fields[name] = part.get_content().strip()
            if fields.get("model_name") not in GW_NAMES:
                return self._send(400, {"error": "model_name이 올바르지 않습니다."})
            if not file or not file[0].endswith(".bin"):
                return self._send(400, {"error": "지원하지 않는 모델 파일 확장자입니다."})
            if fields["model_version"] in self.models:
                return self._send(409, {"error": "이미 등록된 모델 버전입니다."})
            FakeGateway.models[fields["model_version"]] = {"name": fields["model_name"], "data": file[1],
                                                           "metadata": json.loads(fields.get("metadata", "{}"))}
            return self._send(201, {"message": "모델 등록 성공"})
        self._send(404, {"error": "not found"})

    def do_PUT(self):
        cal = re.match(r"^/api/v1/packs/([^/]+)/calibration$", urlparse(self.path).path)
        if cal:
            if not self._authorized():
                return
            body = json.loads(self._body())
            if not isinstance(body.get("cell_gain"), list):
                return self._send(400, {"error": "cell_gain이 필요합니다."})
            FakeGateway.calibrations[cal.group(1)] = body
            return self._send(200, {"pack_id": cal.group(1), "updated_at": _iso(T0)})
        m = re.match(r"^/api/v1/ota/targets/([a-z_]+)$", urlparse(self.path).path)
        if not m:
            return self._send(404, {"error": "not found"})
        if not self._authorized():
            return
        version = json.loads(self._body()).get("model_version")
        if m.group(1) not in GW_NAMES:
            return self._send(400, {"error": "model_name이 올바르지 않습니다."})
        model = self.models.get(version)
        if model is None or model["name"] != m.group(1):
            return self._send(404, {"error": "해당 종류와 버전의 등록된 모델이 없습니다."})
        FakeGateway.targets[m.group(1)] = version
        self._send(200, {"model_name": m.group(1), "model_version": version, "updated_at": _iso(T0)})


@pytest.fixture()
def gateway(monkeypatch, tmp_path):
    FakeGateway.samples, FakeGateway.diagnostics = _samples(), _diagnostics()
    FakeGateway.results, FakeGateway.models, FakeGateway.targets = {}, {}, {}
    FakeGateway.deployments, FakeGateway.predictions, FakeGateway.calibrations = [], [], {}
    FakeGateway.token, FakeGateway.seen_headers = None, []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("GATEWAY_URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("GATEWAY_LOOKBACK_DAYS", "3650")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RETRAIN_INTERVAL_MIN", "0")
    monkeypatch.setenv("PREDICT_INTERVAL_MIN", "0")
    for k in ("GATEWAY_TOKEN", "GATEWAY_TOKEN_HEADER", "DATA_SOURCE", "DEVICE_ID"):
        monkeypatch.delenv(k, raising=False)
    yield FakeGateway
    srv.shutdown()


RANGE = (T0 - timedelta(hours=1), T0 + timedelta(hours=1))


def test_export_pages_through_ties_without_loss(gateway):
    from app.core import gateway_client
    out = gateway_client.export_dataset(*RANGE, page_limit=7)
    keys = [(s["run_id"], s["sample_at"]) for s in out["samples"]]
    assert len(keys) == len(set(keys)) == 160          # 두 세션 × 80줄, 같은 시각이 겹쳐도 빠지거나 중복되지 않음
    assert out["pages"] > 20 and len(out["runs"]) == 2
    assert len(out["diagnostics"]) == len(gateway.diagnostics)   # 페이지마다 다시 온 diagnostics도 한 번씩


def test_data_source_gateway_builds_labeled_cycle_runs(gateway, monkeypatch):
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    from app.core import data_client
    runs = data_client.load_runs("pack-01", *RANGE)
    assert len(runs) == 4                              # 세션 2 × cycle 2
    leak = {r["params"]["session_id"]: r for r in runs if r["label"].any()}
    assert len(leak) == 1 and (leak[SESSIONS[1]]["label"][10:20, 2] == 2).all()
    aborted = next(r for r in runs if r["run_id"] == f"{SESSIONS[0]}#c2")
    assert aborted["exclude"][10:20].all() and not aborted["label"].any()   # 중단된 phase는 학습·이벤트에서 뺀다
    assert {r["device_id"] for r in runs} == {"pi-test"} and {r["split"] for r in runs} <= {"train", "val", "test"}
    with pytest.raises(FileNotFoundError):                                  # 다른 팩은 걸러져 데이터가 없음
        data_client.load_runs("pack-99", *RANGE)


def test_load_tests_from_gateway_diagnostics(gateway, monkeypatch):
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    from app.core import data_client
    from app.pipelines import load_esr
    tests = data_client.load_tests("pack-01", *RANGE)
    labels = [t["label"] for t in tests]
    # 세션당 정상 36 + ESR 36 + 복합 1 + 번들 형식 1. 측정 실패·충전 부하는 빠진다
    assert len(tests) == 2 * (36 + 36 + 1 + 1)
    assert labels.count(-1) == 2 and set(labels) == {-1, 0, 1, 2, 3, 4}
    assert all(t["rest_gap_ms"] == 400 for t in tests)
    bundle = [t for t in tests if t["phase"] == "esr_injection" and t["cycle_id"] == 1]
    assert {t["label"] for t in bundle} == {4}                              # 수집기 1.3.3 형식의 요청 셀
    res = load_esr.train_on(tests)
    ev = load_esr.evaluate(res["model"], tests)    # 세션이 둘뿐이라 둘 다 train으로 나뉜다
    assert ev["event_recall"] == 1.0 and ev["false_alarm_rate"] == 0.0 and ev["cell_identification"] == 1.0
    with pytest.raises(ValueError):
        monkeypatch.setenv("DATA_SOURCE", "demo")
        data_client.load_tests("pack-01", *RANGE)


RUL = {"pack_id": "pack-01", "cell": 2, "rul_cycles": 1200, "interval_95": [900, 1500], "soh_pct": 92.1,
       "esr_ratio": 1.05, "current_cycle": 500.0, "unit": "cycles", "eol_soh": 0.85}


def test_publish_result_dedup_bearer_token_and_unknown_device(gateway, monkeypatch):
    from app.core import gateway_client
    doc = gateway_client.make_ai_result("rul", RUL, "pi-test", "rul-v1")
    assert set(doc) == AI_RESULT_KEYS and set(doc["results"]) == {"kind", "rul"}
    assert gateway_client.post_ai_result(doc)["created"] is True
    assert gateway_client.post_ai_result(doc)["created"] is False           # 같은 결과는 한 번만 저장
    assert gateway_client.publish_result("rul", RUL, "pi-unknown", "rul-v1")["published"] is False
    assert gateway_client.publish_result("rul", RUL, None, "rul-v1")["published"] is False
    bad = gateway_client.publish_result("rul", {**RUL, "cell": None}, "pi-test", "rul-v1")   # Gateway 형식 검사
    assert bad["published"] is False and bad["status"] == 400

    gateway.token = TOKEN
    assert gateway_client.publish_result("rul", RUL, "pi-test", "rul-v1")["status"] == 401
    monkeypatch.setenv("GATEWAY_TOKEN", TOKEN)
    assert gateway_client.publish_result("rul", RUL, "pi-test", "rul-v1")["published"] is True
    assert gateway.seen_headers[-1].get("Authorization") == f"Bearer {TOKEN}"

    monkeypatch.setenv("GATEWAY_URL", "")
    assert gateway_client.publish_result("rul", RUL, "pi-test", "rul-v1")["published"] is False


def test_promotion_registers_edge_model_and_sets_target_with_rollback(gateway, monkeypatch):
    """운영 승격 → Gateway에 패키지 등록 + 종류별 배포 버전 지정. 예전 버전 재승격은 롤백(이미 등록된 버전은 다시 안 올림)."""
    monkeypatch.setenv("DATA_SOURCE", "demo")
    monkeypatch.setenv("GATEWAY_TOKEN", TOKEN)
    gateway.token = TOKEN
    from fastapi.testclient import TestClient

    from app.core import gateway_client
    from app.main import app

    def train(model):
        job = c.post(f"/train/{model}", json={"auto_promote": True}).json()
        job = c.get(f"/train/jobs/{job['job_id']}").json()
        assert job["status"] == "succeeded" and job["promoted"], job
        return job["version"]

    with TestClient(app) as c:
        v1 = train("residual")
        m1 = c.get(f"/models/residual/{v1}").json()
        assert m1["gateway"]["synced"] is True and gateway.targets["residual"] == f"residual-{v1}"
        stored = gateway.models[f"residual-{v1}"]
        assert hashlib.sha256(stored["data"]).hexdigest() == m1["gateway"]["package_sha256"]
        assert stored["metadata"]["mlops_name"] == "residual" and stored["metadata"]["package"] == "cellguard_ota_zip"

        v2 = train("residual")
        assert gateway.targets["residual"] == f"residual-{v2}"
        back = c.post(f"/models/residual/{v1}/promote", params={"force": True}).json()
        assert back["gateway"]["synced"] is True and back["gateway"]["already"] is True
        assert gateway.targets["residual"] == f"residual-{v1}"                       # 롤백
        assert back["gateway"]["package_sha256"] == m1["gateway"]["package_sha256"]  # Gateway에 있는 파일의 체크섬
        pkg = c.get(f"/models/residual/{v1}/package")
        assert "gateway" not in json.loads(zipfile.ZipFile(io.BytesIO(pkg.content)).read("manifest.json"))

        assert c.post(f"/models/residual/{v2}/gateway-sync").status_code == 409       # 운영 버전이 아님
        monkeypatch.setattr(gateway_client, "RETRIES", 1)
        url = gateway_client.config.gateway_url()
        monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")
        down = c.post(f"/models/residual/{v2}/promote", params={"force": True}).json()
        assert down["stage"] == "production" and down["gateway"]["synced"] is False   # Gateway가 꺼져도 승격은 유지
        monkeypatch.setenv("GATEWAY_URL", url)
        again = c.post(f"/models/residual/{v2}/gateway-sync").json()
        assert again["gateway"]["synced"] is True and gateway.targets["residual"] == f"residual-{v2}"

    assert gateway_client.sync_promoted("anomaly", "v1")["synced"] is False          # 서버 전용 모델


def test_predict_errors_are_404_and_502_not_500(gateway, monkeypatch):
    """실제 Gateway로 확인하다 찾은 문제: 데이터가 없는 장비를 요청하면 500이 났다."""
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    from fastapi.testclient import TestClient

    from app.core import gateway_client
    from app.main import app
    q = {"cell": 1, "start": _iso(RANGE[0]), "end": _iso(RANGE[1])}
    with TestClient(app) as c:
        assert c.post("/predict/degradation", json={**q, "pack_id": "pack-99"}).status_code == 404
        monkeypatch.setattr(gateway_client, "RETRIES", 1)
        monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")          # 열려 있지 않은 포트
        assert c.post("/predict/degradation", json=q).status_code == 502


def _charge_records(session, n=40):
    """5초 휴지 뒤 충전하는 cycle 하나 (셀 3만 정전용량이 커서 덜 오름). ④ 점이 생기는 데이터."""
    recs = []
    for k in range(n):
        v = [round(0.5 + s * max(0, k - 5), 4) for s in (0.005, 0.005, 0.004, 0.005)]
        rec = _record(session, k, 1, "control", "charge", v)
        rec["charge_commanded"] = k >= 5
        recs.append(rec)
    return recs


def test_predict_degradation_saves_result_to_gateway(gateway, monkeypatch):
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    from fastapi.testclient import TestClient

    from app.main import app
    q = {"cell": 3, "start": _iso(RANGE[0]), "end": _iso(RANGE[1])}
    with TestClient(app) as c:
        empty = c.post("/predict/degradation", json=q).json()        # 충·방전 구간이 없으면 보낼 점이 없다
        gateway.samples += [{"run_id": r["run_id"], "sample_at": r["timestamp_utc"], "record_status": "OK", "payload": r}
                            for r in _charge_records("run-20261118T000000Z-cccc")]
        body = c.post("/predict/degradation", json=q).json()
    assert empty["gateway"]["published"] is False and "보낼 점이 없음" in empty["gateway"]["reason"]
    assert body["gateway"]["published"] is True, body["gateway"]
    saved = gateway.results[body["gateway"]["result_id"]]
    assert saved["device_id"] == "pi-test" and saved["model_version"].startswith("degradation-estimator-")
    assert set(saved["results"]) == {"kind", "degradation"} and saved["results"]["kind"] == "degradation"
    deg = saved["results"]["degradation"]
    assert deg["cell"] == 3 and deg["n_points"] == len(deg["points"]) == 1 and deg["latest"] == deg["points"][-1]


def test_degradation_payload_keeps_only_points_gateway_accepts():
    from app.routers.predict import degradation_payload
    ok = {"start_at": "2026-11-18T00:00:05.000Z", "end_at": "2026-11-18T00:00:29.000Z", "esr_jump_mv": 5.0, "cell": 1}
    record = {"pack_id": "pack-01", "cell": 1, "basis": "relative_to_pack_mean", "latest": {**ok, "esr_jump_mv": None},
              "points": [ok, {**ok, "esr_jump_mv": None}, {**ok, "start_at": None}]}
    p = degradation_payload(record)
    assert p["points"] == [ok] and p["latest"] == ok and p["n_points"] == 1 and p["pack_id"] == "pack-01"
    assert degradation_payload({**record, "points": record["points"][1:]}) is None


def test_anomaly_payloads_split_by_gateway_run():
    """⑥은 Gateway 실험(run)마다 따로 보낸다. Gateway run_id가 없는 구간은 못 보낸다."""
    from app.routers.predict import anomaly_payloads
    runs = [{"run_id": "s1#c1", "params": {"session_id": "s1"}}, {"run_id": "s1#c2", "params": {"session_id": "s1"}},
            {"run_id": "s2#c1", "params": {"session_id": "s2"}}, {"run_id": "demo-normal-0", "params": {}}]
    seg = {"start_at": "2026-11-18T00:00:00.000Z", "end_at": "2026-11-18T00:00:20.000Z", "max_error": 1.0,
           "suspect_cell": 1, "cell_share": [0.7, 0.1, 0.1, 0.1]}
    segments = [{**seg, "run_id": "s1#c1"}, {**seg, "run_id": "s1#c2"}, {**seg, "run_id": "demo-normal-0"},
                {**seg, "run_id": "s1#c2", "start_at": None}]
    payloads, skipped = anomaly_payloads(runs, segments, 0.66, "pack-01")
    assert skipped == 1 and [s for s, _ in payloads] == ["s1", "s2"]
    s1, s2 = (p for _, p in payloads)
    assert (s1["runs"], s1["n_segments"], s1["truncated"]) == (2, 2, False) and len(s1["segments"]) == 2
    assert (s2["runs"], s2["n_segments"], s2["segments"]) == (1, 0, [])


def test_degradation_points_carry_measured_time():
    """④ 점에 실제 측정 시각(start_at, end_at)이 붙는다. 충전 구간 하나 (5초부터 29초까지)."""
    from app.core import telemetry
    from app.pipelines import degradation
    points = degradation.estimate(telemetry.from_records(_charge_records(SESSIONS[0], n=30)))
    assert len(points) == 4 and all(ISO.match(p["start_at"]) for p in points)
    assert {p["start_at"] for p in points} == {_iso(T0 + timedelta(seconds=5))}
    assert {p["end_at"] for p in points} == {_iso(T0 + timedelta(seconds=29))}


def test_ai_result_kind_time_and_strongest_segments():
    """대시보드가 종류로 거르고 실제 시각으로 그리는 데 쓰는 값 (docs/AI_RESULTS.md)."""
    from app.core import gateway_client, telemetry
    from app.routers.predict import strongest
    doc = gateway_client.make_ai_result("anomaly", {"n_segments": 0}, "pi-test", "anomaly-v2")
    assert doc["results"]["kind"] == "anomaly" and doc["result_id"].startswith("mlops-anomaly-")
    segs = [{"max_error": e} for e in (4.0, 1.0, 5.0, 2.0)]
    assert [s["max_error"] for s in strongest(segs, 2)] == [4.0, 5.0]      # 큰 것만, 시간 순서는 그대로
    run = {"ts": np.array([telemetry.epoch_s("2026-11-18T03:00:00Z"), telemetry.epoch_s(None)])}
    assert telemetry.iso_at(run, 0) == "2026-11-18T03:00:00.000Z"
    assert telemetry.iso_at(run, 1) is None and telemetry.iso_at({}, 0) is None


def test_train_load_esr_on_server_from_gateway(gateway, monkeypatch):
    monkeypatch.setenv("DATA_SOURCE", "gateway")
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        job = c.post("/train/load_esr", json={"start": _iso(RANGE[0]), "end": _iso(RANGE[1])}).json()
        job = c.get(f"/train/jobs/{job['job_id']}").json()
        assert job["status"] == "succeeded", job
        m = c.get(f"/models/load_esr/{job['version']}").json()
    from app.core import registry
    model = registry.load_model("load_esr", job["version"])
    assert m["metrics"]["n_tests"]["train"] == 2 * (36 + 36 + 1 + 1)
    assert model["type"] == "load_esr_check" and np.isfinite(model["threshold"]) and model["threshold"] >= 4.0


# ---- 명세 맞춤 (feat/spec-alignment): 기본 데이터 소스, 서버 AI 주기 실행, 보정·배포 이력·오경보율, 엣지 모델 시딩 ----

def _add_charge_session(gateway, session="run-20261118T000000Z-cccc"):
    gateway.samples += [{"run_id": r["run_id"], "sample_at": r["timestamp_utc"], "record_status": "OK", "payload": r}
                        for r in _charge_records(session)]


def test_default_data_source_is_gateway_and_failures_are_reported_not_raised(gateway, monkeypatch):
    """기본은 gateway. Gateway가 없거나(빈 URL·닫힌 포트) 토큰이 틀려도(401) 예외 대신 상태로 남고 서비스는 돈다."""
    from fastapi.testclient import TestClient

    from app import config
    from app.core import gateway_client, server_ai
    from app.main import app
    assert config.data_source() == "gateway"
    assert gateway_client._hint(401).startswith(" (GATEWAY_TOKEN") and "의존 서비스" in gateway_client._hint(503)

    gateway.token = TOKEN                                         # 토큰이 없으면 401
    bad = server_ai.run_once(end=RANGE[1])
    assert bad["status"] == "gateway_error" and "401" in bad["reason"] and "GATEWAY_TOKEN" in bad["reason"]
    assert server_ai.status()["last_error"] == bad["reason"]

    monkeypatch.setattr(gateway_client, "RETRIES", 1)
    monkeypatch.setenv("GATEWAY_URL", "")
    with TestClient(app) as c:
        assert c.get("/health").json()["data_source"] == "gateway"
        assert c.get("/health").json()["gateway_configured"] is False
        assert c.post("/predict/degradation", json={"cell": 1}).status_code == 502
        assert c.post("/packs/pack-01/calibrate").status_code == 502
        mon = c.get("/monitoring/residual").json()
        assert mon["status"] == "gateway_error" and mon["drift"] is False
        assert c.post("/scheduler/predict").json()["status"] == "gateway_error"
        assert c.get("/scheduler").json()["server_ai"]["ticks"] >= 1


def test_server_ai_run_publishes_degradation_once_and_reports_skips(gateway, monkeypatch):
    """주기 실행 한 번: ④는 셀마다 Gateway에 저장, ⑤⑥은 운영 모델이 없어서 건너뛴 이유를 남긴다. 같은 결과는 다시 안 보낸다."""
    from fastapi.testclient import TestClient

    from app.core import server_ai
    from app.main import app
    _add_charge_session(gateway)
    first = server_ai.run_once(end=RANGE[1], window_hours=2)
    assert first["status"] == "ok" and first["published"]["degradation"] == 4, first
    group = next(g for g in first["groups"] if g["degradation"][0]["published"])
    assert group["device_id"] == "pi-test" and group["pack_id"] == "pack-01"
    assert all("운영 중인 ⑤ 모델 없음" in r["reason"] for r in group["rul"])
    assert "운영 중인 ⑥ 모델 없음" in group["anomaly"][0]["reason"]
    saved = [d for d in gateway.results.values() if d["results"]["kind"] == "degradation"]
    assert len(saved) == 4 and {d["results"]["degradation"]["cell"] for d in saved} == {1, 2, 3, 4}

    second = server_ai.run_once(end=RANGE[1], window_hours=2)
    assert second["published"]["degradation"] == 0 and len(gateway.results) == 4
    assert any(r.get("unchanged") for g in second["groups"] for r in g["degradation"])

    with TestClient(app) as c:
        st = c.get("/scheduler").json()["server_ai"]
        assert st["interval_min"] == 0 and st["running"] is False and st["data_source"] == "gateway"
        assert st["last_summary"]["status"] == "ok" and st["max_samples"] == 30000


def test_server_ai_feeds_degradation_history_into_rul_and_runs_anomaly(gateway, monkeypatch):
    """④ 절대값 이력이 쌓이면 ⑤를 돌려 저장하고, 운영 ⑥ 모델이 있으면 실험(run)마다 의심 구간을 저장한다."""
    from fastapi.testclient import TestClient

    from app.core import server_ai, store
    from app.main import app
    from app.pipelines import rul
    monkeypatch.setenv("DATA_SOURCE", "demo")
    with TestClient(app) as c:
        for model, body in (("rul", {"dataset": "synthetic", "auto_promote": True}), ("anomaly", {"auto_promote": True})):
            job = c.post(f"/train/{model}", json=body).json()
            assert c.get(f"/train/jobs/{job['job_id']}").json()["promoted"] is True
    cells = rul.synthetic()["syn00"]
    seen = cells["cycle"] <= 1000
    for k, (cap, esr) in enumerate(zip(cells["cap"][seen][::4], cells["esr"][seen][::4])):
        store.append(server_ai.HISTORY, {"device_id": "pi-test", "pack_id": "pack-01", "cell": 2, "run_id": f"r{k}",
                                         "start_at": f"2026-11-{1 + k // 24:02d}T{k % 24:02d}:00:00.000Z",
                                         "regime": "charge", "capacitance_f": float(cap), "esr_ohm": float(esr)})
    assert len(server_ai.rul_history("pi-test", "pack-01", 2)["cycle"]) >= rul.MIN_POINTS

    monkeypatch.setenv("DATA_SOURCE", "gateway")
    out = server_ai.run_once(end=RANGE[1], window_hours=2)
    assert out["status"] == "ok", out
    group = out["groups"][0]
    cell2 = next(r for r in group["rul"] if r["cell"] == 2)
    assert cell2["published"] is True, cell2
    assert all("④ 절대값 이력" in r["reason"] for r in group["rul"] if r["cell"] != 2)   # INA219 전류 없으면 이력이 없다
    kinds = [d["results"]["kind"] for d in gateway.results.values()]
    assert kinds.count("rul") == 1 and kinds.count("anomaly") == len(SESSIONS), out
    rul_doc = next(d for d in gateway.results.values() if d["results"]["kind"] == "rul")
    assert rul_doc["model_version"].startswith("rul-v") and rul_doc["results"]["rul"]["cell"] == 2
    assert all(d["run_id"] in SESSIONS for d in gateway.results.values() if d["results"]["kind"] == "anomaly")


def test_server_ai_loop_starts_only_when_interval_set(gateway, monkeypatch):
    from app.core import server_ai
    monkeypatch.setenv("PREDICT_INTERVAL_MIN", "0")
    server_ai.start()
    assert server_ai.status()["running"] is False
    monkeypatch.setenv("PREDICT_INTERVAL_MIN", "60")
    monkeypatch.setenv("PREDICT_START_DELAY_S", "3600")          # 시험 중에는 실제로 돌지 않게
    server_ai.start()
    try:
        assert server_ai.status()["running"] is True and server_ai.status()["interval_min"] == 60
    finally:
        server_ai.stop()
    assert server_ai.status()["running"] is False


def test_calibration_is_saved_locally_and_put_to_gateway(gateway, monkeypatch):
    monkeypatch.setenv("DATA_SOURCE", "demo")
    monkeypatch.setenv("GATEWAY_TOKEN", TOKEN)
    gateway.token = TOKEN
    from fastapi.testclient import TestClient

    from app.core import gateway_client
    from app.main import app
    with TestClient(app) as c:
        cal = c.post("/packs/pack-01/calibrate").json()
        assert cal["gateway"]["saved"] is True and cal["gateway"]["status"] == 200
        assert gateway.calibrations["pack-01"]["cell_gain"] == cal["cell_gain"]
        assert gateway.seen_headers[-1].get("Authorization") == f"Bearer {TOKEN}"

        monkeypatch.setattr(gateway_client, "RETRIES", 1)
        monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")
        down = c.post("/packs/pack-01/calibrate")
        assert down.status_code == 200 and down.json()["gateway"]["saved"] is False   # Gateway 실패는 치명적이지 않다
        latest = c.get("/packs/pack-01/calibration").json()
        assert latest["gateway"]["saved"] is False and latest["cell_gain"] == cal["cell_gain"]

        monkeypatch.setenv("GATEWAY_URL", "")
        assert c.post("/packs/pack-01/calibrate").json()["gateway"]["reason"].startswith("GATEWAY_URL")


def _deployment(i, gname, version, status, previous=None, device="pi-test"):
    return {"deployment_id": f"dep-{i}", "device_id": device, "model_name": gname, "model_version": version,
            "previous_version": previous, "status": status, "deployed_at": _iso(T0 + timedelta(minutes=i)),
            "error_message": "test vector mismatch" if status != "success" else None,
            "received_at": _iso(T0 + timedelta(minutes=i, seconds=1))}


def test_edge_versions_come_from_gateway_ota_deployments(gateway, monkeypatch):
    from fastapi.testclient import TestClient

    from app.core import gateway_client
    from app.main import app
    gateway.deployments = [
        _deployment(1, "residual", "residual-v4", "success"),
        _deployment(2, "residual", "residual-v5", "success", "residual-v4"),
        _deployment(3, "fault_classifier", "fault_classifier-v1", "success"),
        _deployment(4, "fault_classifier", "fault_classifier-v3", "rolled_back", "fault_classifier-v1"),
        _deployment(5, "load_classifier", "load_classifier-v2", "failed", "load_classifier-v1"),
        _deployment(6, "residual", "residual-v5", "success", None, device="pi-other"),
    ]
    with TestClient(app) as c:
        body = c.get("/edge/versions").json()
        assert body["source"] == "gateway" and len(body["history"]) == 6
        assert [h["deployment_id"] for h in body["history"]] == [f"dep-{i}" for i in range(1, 7)]   # 시간순
        cur = {(r["device_id"], r["model"]): r["current_version"] for r in body["current"]}
        assert cur == {("pi-test", "residual"): "v5", ("pi-test", "classifier"): "v1", ("pi-other", "residual"): "v5"}
        rb = body["history"][3]
        assert (rb["status"], rb["version"], rb["previous_version"], rb["gateway_version"]) == \
            ("rolled_back", "v3", "v1", "fault_classifier-v3")
        assert body["history"][4]["status"] == "failed" and body["history"][4]["detail"] == "test vector mismatch"

        only = c.get("/edge/versions", params={"model": "classifier", "device_id": "pi-test"}).json()
        assert {h["model_name"] for h in only["history"]} == {"fault_classifier"} and len(only["history"]) == 2

        monkeypatch.setattr(gateway_client, "RETRIES", 1)
        monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")
        assert c.post("/edge/versions", json={"pack_id": "pack-01", "model": "residual", "version": "v1",
                                              "status": "applied", "ts": 1.0}).json()["deprecated"] is True
        down = c.get("/edge/versions").json()
        assert down["source"] == "local" and "gateway_error" in down and down["current"][0]["version"] == "v1"


def _prediction(i, model, is_anomaly=True, match=None, event="detected"):
    payload = {"event": event, "stage": "confirmed", "cell_id": 2}
    if match is not None:
        payload["match"] = match
    return {"prediction_id": f"p{i}", "device_id": "pi-test", "run_id": SESSIONS[0],
            "predicted_at": _iso(T0 + timedelta(seconds=i)), "model_name": model, "model_version": f"{model}-v1",
            "is_anomaly": is_anomaly, "anomaly_score": 0.9, "predicted_fault_type": "LEAK",
            "received_at": _iso(T0 + timedelta(seconds=i)), "payload": payload}


def test_monitoring_false_alarm_rate_from_edge_predictions(gateway, monkeypatch):
    from fastapi.testclient import TestClient

    from app.core import monitoring
    from app.main import app
    gateway.predictions = [
        _prediction(1, "residual", match="none"), _prediction(2, "residual", match="none"),
        _prediction(3, "fault_classifier", match="injected"), _prediction(4, "residual", match="balance"),
        _prediction(5, "residual"),                                   # match 없음 (예전 엣지) → unknown
        _prediction(6, "residual", match="none", event="cleared"),    # 해제는 탐지가 아님
        _prediction(7, "residual", is_anomaly=False, match="none"),
    ]
    with TestClient(app) as c:
        body = c.get("/monitoring/residual", params={"start": _iso(RANGE[0]), "end": _iso(RANGE[1])}).json()
    assert body["status"] == "no_production_model" and body["source"] == "gateway"
    edge = body["edge_predictions"]
    assert edge["devices"] == ["pi-test"] and edge["n_predictions"] == 7
    assert (edge["detections"], edge["false_alarms"], edge["injected"], edge["balance"], edge["unknown"]) == (5, 2, 1, 1, 1)
    assert edge["false_alarm_rate"] == 0.5                       # 2 / (5 - 1)
    assert edge["normal_hours"] > 0 and edge["false_alarms_per_h"] == round(2 / edge["normal_hours"], 4)
    assert edge["by_model"]["residual"]["false_alarms"] == 2 and edge["by_model"]["fault_classifier"]["injected"] == 1
    assert monitoring.edge_alarm_stats([], None)["false_alarm_rate"] is None


EDGE_PACKAGES = {"residual-v5.zip": ("residual", "v5", "residual-v5"),
                 "classifier-v3.zip": ("classifier", "v3", "fault_classifier-v3"),
                 "load_esr-v2.zip": ("load_esr", "v2", "load_classifier-v2")}


def test_edge_model_packages_import_with_same_version_and_reach_gateway(gateway, monkeypatch, tmp_path):
    """엣지에 깔린 모델(tests/fixtures/edge_models)을 같은 버전으로 들이고 승격하면 Gateway 버전 이름이 엣지와 같고,
    Gateway에 올라간 패키지를 엣지 검증 코드가 받아들인다. scripts/import_edge_models.py 흐름 그대로."""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from app.edge_ref.ota_agent import OtaAgent
    from app.main import app
    from scripts import import_edge_models as script
    monkeypatch.setenv("GATEWAY_TOKEN", TOKEN)
    gateway.token = TOKEN
    fixtures = Path(__file__).parent / "fixtures" / "edge_models"
    with TestClient(app) as c:
        def post(url, data=None, headers=None):
            r = c.post(url.removeprefix("http://mlops"), content=data or b"", headers=headers or {})
            return r.status_code, r.json()
        monkeypatch.setattr(script, "_post", post)
        for fname in EDGE_PACKAGES:
            assert script.import_one("http://mlops", fixtures / fname, promote=True)
        for fname, (name, version, gv) in EDGE_PACKAGES.items():
            m = c.get(f"/models/{name}/{version}").json()
            assert m["stage"] == "production" and m["gateway"]["synced"] is True, m
            assert gateway.targets[gv.rsplit("-", 1)[0]] == gv
            pkg = gateway.models[gv]["data"]
            ok, detail, _ = OtaAgent(None, "pack-01", tmp_path / "edge", model_name=name).verify(
                pkg, hashlib.sha256(pkg).hexdigest())
            assert ok, (name, detail)
            src = json.loads(zipfile.ZipFile(fixtures / fname).read("manifest.json"))
            assert m["sha256"] == src["sha256"] and m["data_range"]["imported_from"]["version"] == version

        again = c.post("/models/classifier/import", params={"keep_version": True},
                       content=(fixtures / "classifier-v3.zip").read_bytes())
        assert again.status_code == 201 and again.json()["stage"] == "production"   # 다시 실행해도 그대로
        assert c.get("/models", params={"name": "classifier"}).json()["models"][-1]["version"] == "v3"

        buf = io.BytesIO()                                  # 같은 버전인데 내용이 다른 패키지 → 409
        with zipfile.ZipFile(fixtures / "residual-v5.zip") as src, zipfile.ZipFile(buf, "w") as z:
            files = {n: src.read(n) for n in src.namelist()}
            model = json.loads(files["model.json"])
            model["changed_for_test"] = True
            files["model.json"] = json.dumps(model).encode()
            man = json.loads(files["manifest.json"])
            man["files"]["model.json"] = man["sha256"] = hashlib.sha256(files["model.json"]).hexdigest()
            files["manifest.json"] = json.dumps(man).encode()
            for n, d in files.items():
                z.writestr(n, d)
        assert c.post("/models/residual/import", params={"keep_version": True}, content=buf.getvalue()).status_code == 409
        new = c.post("/models/residual/import", content=buf.getvalue()).json()       # keep_version 없으면 새 번호
        assert new["version"] == "v6" and new["data_range"]["imported_from"]["version"] == "v5"
