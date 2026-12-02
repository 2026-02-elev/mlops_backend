import time
"""엔드포인트 동작 확인.  실행: docker compose exec mlops python -m pytest -q -p no:cacheprovider tests"""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))   # 실제 볼륨은 건드리지 않는다
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DATA_SOURCE", "demo")
    monkeypatch.setenv("RETRAIN_INTERVAL_MIN", "0")
    monkeypatch.setenv("PREDICT_INTERVAL_MIN", "0")             # 서버 AI 주기 실행은 끈다 (test_gateway에서 따로 확인)
    monkeypatch.setenv("FEEDBACK_RETRAIN_THRESHOLD", "3")
    monkeypatch.delenv("GATEWAY_URL", raising=False)
    from app.main import app
    with TestClient(app) as c:   # with를 써야 시작·종료 처리(lifespan)가 실행된다
        yield c


def _train(client, model="residual", auto_promote=False):
    r = client.post(f"/train/{model}", json={"auto_promote": auto_promote})
    assert r.status_code == 202, r.text
    job = client.get(f"/train/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "succeeded", job
    return job


def _register_fake(recall, false_alarms=0.0, std_mv=3.0):
    """게이트 시험용으로 성능을 마음대로 정한 ② 버전을 직접 등록한다."""
    from app.core import registry
    model = {"type": "residual_xcell", "use_current": False, "coef": np.zeros((4, 4, 3)).tolist(),
             "residual_std_mv": [[std_mv] * 4] * 4, "temp_std_c": None, "ewma_lambda": 0.02, "threshold": 4.0}
    metrics = {"val_event_recall": recall, "val_false_alarms_per_h": false_alarms}
    return registry.register("residual", model, metrics=metrics)["version"]


def _package(client, name, version):
    r = client.get(f"/models/{name}/{version}/package")
    assert r.status_code == 200
    assert hashlib.sha256(r.content).hexdigest() == r.headers["x-package-sha256"]
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        files = {n: z.read(n) for n in z.namelist()}
    for fname, sha in json.loads(files["manifest.json"])["files"].items():   # 엣지가 할 검증 1: 체크섬
        assert hashlib.sha256(files[fname]).hexdigest() == sha
    return r.content, files


# ---- 기본 ----

def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["service"] == "mlops"


def test_train_registers_new_version_with_metadata(client):
    assert client.get("/models").json() == {"models": []}
    assert _train(client)["version"] == "v1"
    assert _train(client)["version"] == "v2"
    m = client.get("/models/residual/v1").json()
    assert m["stage"] == "draft"
    assert len(m["metrics"]["val_rmse_mv"]) == 4
    assert m["metrics"]["val_event_recall"] is not None
    assert m["input_spec"]["sample_period_s"] == 1.0 and m["input_spec"]["record"] == "normalized_sample_v1"
    assert m["data_range"]["runs"] > 0
    assert set(m["files"]) == {"model.json", "test_vectors.json"}


def test_missing_model_is_404(client):
    assert client.get("/models/residual/v9").status_code == 404
    assert client.get("/models/residual/v9/package").status_code == 404
    assert client.get("/models/residual/production").status_code == 404


def test_jobs_are_listed_and_survive_restart(client):
    job = _train(client)
    assert client.get("/train/jobs").json()[0]["job_id"] == job["job_id"]
    from app.core import jobs
    stuck = jobs.create("residual", {})            # 재시작 순간 돌고 있던 작업을 흉내 낸다
    jobs.mark_interrupted()
    assert jobs.get(stuck["job_id"])["status"] == "failed"
    assert jobs.get(job["job_id"])["status"] == "succeeded"


# ---- 배포 게이트 ----

def test_first_model_passes_gate_and_production_is_single(client):
    _train(client)
    _train(client)
    assert client.post("/models/residual/v1/promote").status_code == 200
    assert client.post("/models/residual/v2/promote").status_code == 200   # 같은 성능이면 통과
    stages = {m["version"]: m["stage"] for m in client.get("/models").json()["models"]}
    assert stages == {"v1": "archived", "v2": "production"}
    assert client.get("/models/residual/production").json()["version"] == "v2"


def test_gate_blocks_worse_model_unless_forced(client):
    good = _register_fake(0.9)
    client.post(f"/models/residual/{good}/promote")
    worse = _register_fake(0.6)
    r = client.post(f"/models/residual/{worse}/promote")
    assert r.status_code == 409
    assert "낫지 않음" in r.json()["detail"]["gate"]["reasons"][0]
    assert client.get("/models/residual/production").json()["version"] == good
    forced = client.post(f"/models/residual/{worse}/promote?force=true").json()
    assert forced["stage"] == "production" and forced["gate"]["forced"] is True


def test_gate_blocks_model_over_absolute_limit_or_constraint(client):
    bad = _register_fake(0.1)
    decision = client.post(f"/models/residual/{bad}/evaluate").json()
    assert decision["passed"] is False and "절대 기준" in decision["reasons"][0]
    noisy = _register_fake(0.95, false_alarms=5.0)            # 탐지는 잘하지만 오경보가 많다
    decision = client.post(f"/models/residual/{noisy}/evaluate").json()
    assert decision["passed"] is False and "val_false_alarms_per_h" in decision["reasons"][0]


def test_auto_promote_after_training(client):
    job = _train(client, auto_promote=True)
    assert job["promoted"] is True and job["gate"]["passed"] is True
    assert client.get("/models/residual/production").json()["version"] == job["version"]


# ---- OTA 패키지와 엣지 검증 ----

def test_package_checksums_and_test_vectors_reproduce_on_edge_reference(client):
    _train(client)
    content, files = _package(client, "residual", "v1")
    from app.edge_ref.ota_agent import as_step
    from app.edge_ref.residual import ResidualScorer                     # 엣지가 할 검증 2: 테스트 벡터
    vectors = json.loads(files["test_vectors.json"])
    scorer = ResidualScorer(json.loads(files["model.json"]))
    for step in vectors["steps"]:
        out = scorer.update(as_step(step["input"]))
        assert np.allclose(out["score"], step["expected"]["score"], atol=vectors["tolerance"])
        assert out["alarm"].astype(int).tolist() == step["expected"]["alarm"]
    assert client.get("/models/residual/v1/package").content == content   # 같은 모델이면 같은 패키지


def test_import_package_from_another_registry(client):
    """GPU PC에서 학습해 등록한 모델을 패키지로 받아 새 버전으로 들인다."""
    _train(client)
    content, files = _package(client, "residual", "v1")
    r = client.post("/models/residual/import?promote=true", content=content,
                    headers={"Content-Type": "application/zip",
                             "X-Package-SHA256": hashlib.sha256(content).hexdigest()})
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["version"] == "v2" and m["stage"] == "production" and m["gate"]["passed"] is True
    assert m["data_range"]["imported_from"]["version"] == "v1"
    assert m["files"] == json.loads(files["manifest.json"])["files"]          # 파일이 바이트 그대로 들어왔다

    bad = client.post("/models/residual/import", content=content[:-1] + bytes([content[-1] ^ 0xFF]),
                      headers={"Content-Type": "application/zip",
                               "X-Package-SHA256": hashlib.sha256(content).hexdigest()})
    assert bad.status_code == 400 and "체크섬" in bad.json()["detail"]
    with zipfile.ZipFile(io.BytesIO(content)) as z:                           # 모델 파일을 바꿔치기한 패키지
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as out:
            for n in z.namelist():
                out.writestr(n, z.read(n) if n != "model.json" else b'{"coef": []}')
    tampered = client.post("/models/residual/import", content=buf.getvalue(),
                           headers={"Content-Type": "application/zip"})
    assert tampered.status_code == 400 and "model.json" in tampered.json()["detail"]
    assert client.post("/models/classifier/import", content=content,
                       headers={"Content-Type": "application/zip"}).status_code == 400   # 이름이 다름


# ---- 팩 보정 ----

def test_pack_calibration_flow(client, tmp_path):
    """리그 보정값 구하기 → 팩 보정 ② 학습 → 엣지가 보정값과 모델을 받아 테스트 벡터까지 통과."""
    assert client.get("/packs/pack-01/calibration").status_code == 404
    cal = client.post("/packs/pack-01/calibrate").json()
    assert len(cal["cell_gain"]) == 4 and cal["segments"] >= 2
    assert client.get("/packs/pack-01/calibration").json()["cell_gain"] == cal["cell_gain"]

    r = client.post("/train/residual", json={"pack_normalized": True, "auto_promote": True})
    job = client.get(f"/train/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "succeeded", job
    m = client.get(f"/models/residual/{job['version']}").json()
    assert m["metrics"]["pack_calibration"]["mode"] == "estimated"
    _, files = _package(client, "residual", job["version"])
    assert json.loads(files["model.json"])["pack_normalized"] is True

    from app.edge_ref.ota_agent import OtaAgent
    edge = OtaAgent(ClientHttp(client), "pack-01", tmp_path / "edge_cal")
    assert edge.update_calibration()["action"] == "saved"
    assert edge.check_and_apply()["action"] == "applied"           # 테스트 벡터 안의 보정값으로 검증 통과
    scorer = edge.load_scorer()
    assert scorer.gain is not None and np.allclose(scorer.gain, cal["cell_gain"])


# ---- 서버 AI ----

def test_degradation_recovers_demo_cell_capacitance(client):
    r = client.post("/predict/degradation", json={"pack_id": "pack-01", "cell": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["basis"] == "absolute"                            # 가짜 데이터에는 팩 전류가 있다
    points = [p for p in body["points"] if p["capacitance_f"]]
    assert points, "추정된 구간이 없음"
    assert 4.25 < np.median([p["capacitance_f"] for p in points]) < 5.75   # 가짜 데이터의 정전용량은 5F 근처
    assert 0.9 < np.median([p["rel_capacitance"] for p in points]) < 1.1
    assert points[0]["soh_pct"] == 100.0
    assert client.post("/predict/degradation", json={"cell": 0}).status_code == 422   # 셀 번호는 1~4


def test_anomaly_requires_production_model(client):
    assert client.post("/predict/anomaly", json={"pack_id": "pack-01"}).status_code == 409


# ---- ③ 고장 분류기, ⑥ 오토인코더 (PyTorch 필요) ----

def test_unknown_classifier_head_is_rejected(client):
    assert client.post("/train/classifier", json={"classifier_head": "both"}).status_code == 422


def test_classifier_trains_and_edge_reference_reproduces_test_vectors(client, tmp_path):
    pytest.importorskip("torch")
    job = _train(client, "classifier", auto_promote=True)
    m = client.get(f"/models/classifier/{job['version']}").json()
    assert m["metrics"]["val_macro_f1"] > 0.5
    assert m["input_spec"]["classes"] == ["normal", "esr", "leak", "heat"]
    _, files = _package(client, "classifier", job["version"])
    model_json = json.loads(files["model.json"])
    assert "classifier_type" not in model_json and "thresholds" not in model_json
    assert model_json["classes"] == ["normal", "esr", "leak", "heat"]
    vectors = json.loads(files["test_vectors.json"])
    assert any(s["expected"] for s in vectors["steps"])
    for step in vectors["steps"]:
        if step["expected"] is not None:
            assert set(step["expected"]) == {"probs"}
            assert len(step["expected"]["probs"]) == 4 and len(step["expected"]["probs"][0]) == 4
            assert abs(sum(step["expected"]["probs"][0]) - 1) < 1e-6
    from app.edge_ref.ota_agent import OtaAgent
    edge = OtaAgent(ClientHttp(client), "pack-01", tmp_path / "edge3", model_name="classifier")
    assert edge.check_and_apply()["action"] == "applied"            # 테스트 벡터 검증을 거쳐 적용


def test_anomaly_trains_and_returns_segments(client):
    pytest.importorskip("torch")
    job = _train(client, "anomaly", auto_promote=True)
    assert job["promoted"] is True, job
    m = client.get("/models/anomaly/production").json()
    assert set(m["files"]) == {"model.json", "model.pt"}
    body = client.post("/predict/anomaly", json={"pack_id": "pack-01"}).json()
    assert body["threshold"] > 0 and body["runs"] > 0
    for s in body["segments"]:
        assert s["t_end"] >= s["t_start"] and 1 <= s["suspect_cell"] <= 4
        assert "start_at" in s and "end_at" in s          # 가짜 데이터에는 시각이 없어서 null


# ---- ⑤ 잔여 수명 ----

def _rul_history(cells, cell_id, upto_cycle, cell=1):
    c = cells[cell_id]
    seen = c["cycle"] <= upto_cycle
    return {"cycle": c["cycle"][seen].tolist(), "capacitance_f": c["cap"][seen].tolist(),
            "esr_ohm": c["esr"][seen].tolist(), "cell": cell}


def test_rul_without_ren_data_fails_with_clear_reason(client):
    r = client.post("/train/rul", json={})
    job = client.get(f"/train/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "failed" and "Ren 데이터가 아직 없음" in job["error"]


def test_rul_requires_production_model(client):
    from app.pipelines import rul
    body = _rul_history(rul.synthetic(), "syn00", 2000)
    assert client.post("/predict/rul", json=body).status_code == 409


def test_rul_trains_on_synthetic_and_predicts_with_interval(client):
    r = client.post("/train/rul", json={"dataset": "synthetic", "auto_promote": True})
    job = client.get(f"/train/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "succeeded" and job["promoted"] is True, job
    m = client.get("/models/rul/production").json()
    assert set(m["files"]) == {"model.json", "model.pkl"}
    assert m["metrics"]["val_mae_cycles"] < 1500           # 가짜 곡선 기준의 느슨한 확인
    assert m["data_range"]["dataset"] == "synthetic"

    from app.pipelines import rul
    cells = rul.synthetic()
    early = client.post("/predict/rul", json=_rul_history(cells, "syn00", 1000)).json()
    late = client.post("/predict/rul", json={**_rul_history(cells, "syn00", 2500, cell=2), "pack_id": "pack-02"}).json()
    for res in (early, late):
        lo, hi = res["interval_95"]
        assert lo <= res["rul_cycles"] <= hi
    assert late["soh_pct"] < early["soh_pct"]                # 시간이 지날수록 건강 상태가 떨어진다
    assert (late["pack_id"], late["cell"]) == ("pack-02", 2)   # 팩·셀은 결과에 그대로
    assert (early["pack_id"], early["cell"]) == ("pack-01", 1)  # 팩을 비우면 pack-01
    for cell in (5, None):                                      # 셀 번호는 꼭 있어야 한다 (대시보드가 셀별로 보여 줌)
        body = {**_rul_history(cells, "syn00", 1000), "cell": cell}
        assert client.post("/predict/rul", json={k: v for k, v in body.items() if v is not None}).status_code == 422

    bad = {"cycle": [1.0, 2.0], "capacitance_f": [1.0], "esr_ohm": [0.05, 0.05], "cell": 1}
    assert client.post("/predict/rul", json=bad).status_code == 422


# ---- 피드백, 엣지 버전 ----

def test_feedback_and_edge_versions_roundtrip(client):
    fb = {"pack_id": "pack-01", "cell": 2, "ts": 1.0, "predicted": "leak", "corrected": "normal"}
    assert client.post("/feedback", json=fb).status_code == 201
    assert client.get("/feedback").json()[0]["corrected"] == "normal"
    assert client.post("/feedback", json={**fb, "cell": 0}).status_code == 422   # 셀 번호는 1~4

    base = {"pack_id": "pack-01", "model": "residual", "ts": 1.0}
    client.post("/edge/versions", json={**base, "version": "v1", "status": "applied"})
    client.post("/edge/versions", json={**base, "version": "v2", "status": "failed", "detail": "테스트 벡터 불일치"})
    body = client.get("/edge/versions").json()
    assert body["current"][0]["version"] == "v1"          # 검증에 실패한 v2는 적용되지 않았으니 v1 그대로
    assert len(body["history"]) == 2


# ---- 엣지 OTA 에이전트 (기준 구현) ----

class ClientHttp:
    """OTA 에이전트가 실제 HTTP 대신 테스트 클라이언트로 서버와 통신하게 한다."""

    def __init__(self, client):
        self.client = client

    def get(self, path):
        r = self.client.get(path)
        return r.status_code, dict(r.headers), r.content

    def post_json(self, path, body):
        return self.client.post(path, json=body).status_code


def test_ota_agent_applies_rejects_and_rolls_back(client, tmp_path):
    from app.edge_ref.ota_agent import OtaAgent
    from app.edge_ref.residual import ResidualScorer

    class BuggyScorer(ResidualScorer):
        def __init__(self, model):
            super().__init__(model)
            self.lam = 0.3    # 엣지 코드에 계수를 잘못 옮긴 상황
            self.norm = np.sqrt(self.lam / (2 - self.lam))

    http = ClientHttp(client)
    edge = OtaAgent(http, "pack-01", tmp_path / "edge")
    assert edge.check_and_apply()["action"] == "none"                 # 운영 버전이 아직 없음

    v1 = _train(client, auto_promote=True)["version"]
    assert edge.check_and_apply()["action"] == "applied" and edge.current_version == v1
    assert edge.check_and_apply()["action"] == "none"                 # 이미 최신
    step = {"t": 0.0, "v": [1.0] * 4, "i": float("nan"), "temp": [25.0] * 4, "charge": False, "discharge": False}
    assert edge.load_scorer().update(step)["score"].shape == (4,)

    v2 = _train(client, auto_promote=True)["version"]
    corrupted = edge.check_and_apply(simulate_corruption=True)
    assert corrupted["action"] == "failed" and "체크섬" in corrupted["detail"] and edge.current_version == v1

    buggy = OtaAgent(http, "pack-01", tmp_path / "edge", scorer_factory=BuggyScorer)
    rejected = buggy.check_and_apply()
    assert rejected["action"] == "failed" and "테스트 벡터" in rejected["detail"] and edge.current_version == v1

    assert edge.check_and_apply()["action"] == "applied" and edge.current_version == v2
    assert edge.rollback()["action"] == "rolled_back" and edge.current_version == v1

    body = client.get("/edge/versions").json()
    assert body["current"][0]["version"] == v1
    assert [r["status"] for r in body["history"]] == ["applied", "failed", "failed", "applied", "rolled_back"]


def _load_tests(rng, splits=("train", "val", "test"), cycles=20):
    """부하 측정 쌍 예시: 정상 부하는 네 셀이 같이 50 mV 떨어지고, 내부저항 주입 셀은 60 mV 더 떨어진다."""
    out = []
    for split in splits:
        for c in range(cycles):
            for label in (0, c % 4 + 1):
                v_rest = 0.5 + rng.normal(0, 0.003, 4)
                drop = 0.05 + rng.normal(0, 0.002, 4)
                if label:
                    drop[label - 1] += 0.06
                out.append({"session_id": split, "split": split, "cycle_id": c, "phase": "x", "label": label,
                            "v_rest": v_rest.tolist(), "v_load": (v_rest - drop).tolist()})
    return out


def test_load_esr_package_passes_gate_and_edge_verification(client, tmp_path):
    from app.core import registry
    from app.edge_ref.ota_agent import OtaAgent
    from app.pipelines import load_esr

    res = load_esr.train_on(_load_tests(np.random.default_rng(0)))
    v = registry.register("load_esr", res["model"], res["metrics"], res["input_spec"], res["data_range"],
                          res["extra_files"])["version"]
    r = client.post(f"/models/load_esr/{v}/promote")
    assert r.status_code == 200, r.text
    edge = OtaAgent(ClientHttp(client), "pack-01", tmp_path / "edge", model_name="load_esr")
    out = edge.check_and_apply()
    assert out["action"] == "applied", out
    chk = edge.load_scorer()
    o = chk.check([0.5] * 4, [0.45, 0.45, 0.39, 0.45])                # 셀 3만 60 mV 더 떨어짐
    assert o["valid"] and o["cell"] == 3


def test_gate_compares_only_with_same_data_kind(client):
    """합성으로 학습한 운영 버전과 실측으로 학습한 후보는 지표를 직접 비교하지 않는다 (절대 기준만)."""
    from app.core import gate, registry

    def reg(f1, sources):
        return registry.register("classifier", {"type": "mlp_classifier"}, metrics={"val_macro_f1": f1},
                                 data_range={"sources": sources})["version"]

    v1 = reg(0.83, ["synthetic"])
    registry.promote("classifier", v1)
    v2 = reg(0.64, ["measured_fault_injection", "measured_normal"])
    d = gate.evaluate("classifier", v2)
    assert d["passed"] and d["note"] and "measured" in d["note"]
    registry.promote("classifier", v2)
    v3 = reg(0.60, ["measured_normal"])                                # 같은 실측끼리는 비교한다
    assert not gate.evaluate("classifier", v3)["passed"]
    v4 = reg(0.40, ["synthetic"])                                      # 종류가 달라도 절대 기준(0.5)은 지킨다
    assert not gate.evaluate("classifier", v4)["passed"]


# ---- 모니터링과 자동 재학습 ----

def test_monitoring_reports_no_drift_on_training_like_data(client):
    _train(client, auto_promote=True)
    health = client.get("/monitoring/residual").json()
    assert health["status"] == "ok" and health["drift"] is False
    assert max(health["ratio"]) < 1.5


def test_monitoring_detects_drift_when_residuals_grow(client):
    tiny = _register_fake(0.9, std_mv=0.01)   # 학습 때 잔차가 아주 작았던 척한다 → 지금 잔차가 상대적으로 큼
    client.post(f"/models/residual/{tiny}/promote")
    assert client.get("/monitoring/residual").json()["drift"] is True


def test_scheduler_trains_when_needed_and_idles_otherwise(client):
    first = client.post("/scheduler/tick").json()
    assert first["decision"]["retrain"] is True               # 운영 모델이 없으니 학습
    assert first["job"]["promoted"] is True and first["job"]["trigger"] == "scheduler"

    second = client.post("/scheduler/tick").json()
    assert second["decision"]["retrain"] is False and second["job"] is None

    fb = {"pack_id": "pack-01", "cell": 1, "ts": 1.0, "predicted": "esr", "corrected": "normal"}
    for _ in range(3):                                        # 정정이 기준(3건)만큼 쌓이면 재학습
        client.post("/feedback", json=fb)
    third = client.post("/scheduler/tick").json()
    assert third["decision"]["retrain"] is True and "라벨 정정" in third["decision"]["reasons"][0]


def test_monitoring_is_cached_for_gateway_default_window(client, monkeypatch):
    """DATA_SOURCE=gateway + 기간 비움이면 무거운 계산을 MONITOR_CACHE_S 동안 재사용한다."""
    from app import config
    from app.core import monitoring
    from app.routers import ops
    calls = []
    monkeypatch.setattr(config, "data_source", lambda: "gateway")
    monkeypatch.setattr(monitoring, "residual_health", lambda *a, **k: calls.append(a) or {"status": "ok", "drift": False})
    monkeypatch.setattr(ops, "_cache", {})
    monkeypatch.setenv("MONITOR_CACHE_S", "600")
    first = client.get("/monitoring/residual").json()          # 결과가 없으면 뒤에서 계산하고 바로 computing
    assert first["status"] == "computing"
    for _ in range(50):
        if ops._cache:
            break
        time.sleep(0.02)
    second = client.get("/monitoring/residual").json()
    third = client.get("/monitoring/residual").json()
    assert len(calls) == 1 and second["status"] == "ok" and "cached_age_s" in third
    client.get("/monitoring/residual", params={"start": "2026-12-01T00:00:00Z"})
    assert len(calls) == 2                                   # 기간을 주면 캐시하지 않는다
