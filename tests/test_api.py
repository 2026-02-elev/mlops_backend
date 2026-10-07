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
    monkeypatch.setenv("FEEDBACK_RETRAIN_THRESHOLD", "3")
    from app.main import app
    with TestClient(app) as c:   # with를 써야 시작·종료 처리(lifespan)가 실행된다
        yield c


def _train(client, auto_promote=False):
    r = client.post("/train/residual", json={"auto_promote": auto_promote})
    assert r.status_code == 202, r.text
    job = client.get(f"/train/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "succeeded", job
    return job


def _register_fake(metrics_max, std_mv=3.0):
    """게이트 시험용으로 성능을 마음대로 정한 버전을 직접 등록한다."""
    from app.core import registry
    model = {"type": "residual_ecm", "coef": [[0.0] * 5] * 4, "residual_std_mv": [std_mv] * 4,
             "ewma_lambda": 0.02, "threshold": 4.0}
    return registry.register("residual", model, metrics={"val_rmse_mv_max": metrics_max})["version"]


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
    assert m["input_spec"]["sample_rate_hz"] == 10
    assert m["data_range"]["pack_id"] == "pack-01" and m["data_range"]["n_samples"] > 0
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
    good = _register_fake(2.0)
    client.post(f"/models/residual/{good}/promote")
    worse = _register_fake(5.0)
    r = client.post(f"/models/residual/{worse}/promote")
    assert r.status_code == 409
    assert "낫지 않음" in r.json()["detail"]["gate"]["reasons"][0]
    assert client.get("/models/residual/production").json()["version"] == good
    forced = client.post(f"/models/residual/{worse}/promote?force=true").json()
    assert forced["stage"] == "production" and forced["gate"]["forced"] is True


def test_gate_blocks_model_over_absolute_limit(client):
    bad = _register_fake(99.0)
    decision = client.post(f"/models/residual/{bad}/evaluate").json()
    assert decision["passed"] is False and "절대 기준" in decision["reasons"][0]


def test_auto_promote_after_training(client):
    job = _train(client, auto_promote=True)
    assert job["promoted"] is True and job["gate"]["passed"] is True
    assert client.get("/models/residual/production").json()["version"] == job["version"]


# ---- OTA 패키지와 엣지 검증 ----

def test_package_checksums_and_test_vectors_reproduce_on_edge_reference(client):
    _train(client)
    r = client.get("/models/residual/v1/package")
    assert r.status_code == 200
    assert hashlib.sha256(r.content).hexdigest() == r.headers["x-package-sha256"]
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        files = {name: z.read(name) for name in z.namelist()}
    manifest = json.loads(files["manifest.json"])
    for fname, sha in manifest["files"].items():                        # 엣지가 할 검증 1: 체크섬
        assert hashlib.sha256(files[fname]).hexdigest() == sha

    from app.edge_ref.residual import ResidualScorer                     # 엣지가 할 검증 2: 테스트 벡터
    model = json.loads(files["model.json"])
    vectors = json.loads(files["test_vectors.json"])
    scorer = ResidualScorer(model)
    for step in vectors["steps"]:
        dv_hat, score, alarm = scorer.update(**step["input"])
        assert np.allclose(dv_hat, step["expected"]["dv_hat"], atol=vectors["tolerance"])
        assert np.allclose(score, step["expected"]["score"], atol=vectors["tolerance"])
        assert alarm.astype(int).tolist() == step["expected"]["alarm"]
    assert client.get("/models/residual/v1/package").content == r.content   # 같은 모델이면 같은 패키지


# ---- 서버 AI ----

def test_degradation_recovers_demo_cell_parameters(client):
    r = client.post("/predict/degradation", json={"pack_id": "pack-01", "cell": 0})
    assert r.status_code == 200
    points = [p for p in r.json()["points"] if p["capacitance_f"]]
    assert points, "추정된 구간이 없음"
    cap = np.median([p["capacitance_f"] for p in points])
    esr = np.median([p["esr_ohm"] for p in points])
    assert 4.25 < cap < 5.75        # 가짜 데이터의 정전용량은 5F 근처
    assert 0.02 < esr < 0.08        # 가짜 데이터의 내부저항은 0.05Ω 근처
    assert points[0]["soh_pct"] == 100.0


def test_unimplemented_parts_return_501(client):
    assert client.post("/train/classifier", json={}).status_code == 501
    assert client.post("/train/anomaly", json={}).status_code == 501
    assert client.post("/predict/anomaly", json={"pack_id": "pack-01", "cell": 0}).status_code == 501


# ---- ⑤ 잔여 수명 ----

def _rul_history(cells, cell_id, upto_cycle):
    c = cells[cell_id]
    seen = c["cycle"] <= upto_cycle
    return {"cycle": c["cycle"][seen].tolist(), "capacitance_f": c["cap"][seen].tolist(),
            "esr_ohm": c["esr"][seen].tolist()}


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
    late = client.post("/predict/rul", json=_rul_history(cells, "syn00", 2500)).json()
    for res in (early, late):
        lo, hi = res["interval_95"]
        assert lo <= res["rul_cycles"] <= hi
    assert late["soh_pct"] < early["soh_pct"]                # 시간이 지날수록 건강 상태가 떨어진다

    bad = {"cycle": [1.0, 2.0], "capacitance_f": [1.0], "esr_ohm": [0.05, 0.05]}
    assert client.post("/predict/rul", json=bad).status_code == 422


# ---- 피드백, 엣지 버전 ----

def test_feedback_and_edge_versions_roundtrip(client):
    fb = {"pack_id": "pack-01", "cell": 2, "ts": 1.0, "predicted": "leak", "corrected": "normal"}
    assert client.post("/feedback", json=fb).status_code == 201
    assert client.get("/feedback").json()[0]["corrected"] == "normal"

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
            self.lam = 0.05   # 엣지 코드에 계수를 잘못 옮긴 상황

    http = ClientHttp(client)
    edge = OtaAgent(http, "pack-01", tmp_path / "edge")
    assert edge.check_and_apply()["action"] == "none"                 # 운영 버전이 아직 없음

    v1 = _train(client, auto_promote=True)["version"]
    assert edge.check_and_apply()["action"] == "applied" and edge.current_version == v1
    assert edge.check_and_apply()["action"] == "none"                 # 이미 최신
    assert edge.load_scorer().update([2.0] * 4, 0.1, [0] * 4)[0].shape == (4,)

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


# ---- 모니터링과 자동 재학습 ----

def test_monitoring_reports_no_drift_on_training_like_data(client):
    _train(client, auto_promote=True)
    health = client.get("/monitoring/residual").json()
    assert health["status"] == "ok" and health["drift"] is False
    assert max(health["ratio"]) < 1.5


def test_monitoring_detects_drift_when_residuals_grow(client):
    tiny = _register_fake(1.0, std_mv=0.01)   # 학습 때 잔차가 아주 작았던 척한다 → 지금 잔차가 상대적으로 큼
    client.post(f"/models/residual/{tiny}/promote")
    assert client.get("/monitoring/residual").json()["drift"] is True


def test_scheduler_trains_when_needed_and_idles_otherwise(client):
    first = client.post("/scheduler/tick").json()
    assert first["decision"]["retrain"] is True               # 운영 모델이 없으니 학습
    assert first["job"]["promoted"] is True and first["job"]["trigger"] == "scheduler"

    second = client.post("/scheduler/tick").json()
    assert second["decision"]["retrain"] is False and second["job"] is None

    fb = {"pack_id": "pack-01", "cell": 0, "ts": 1.0, "predicted": "r_up", "corrected": "normal"}
    for _ in range(3):                                        # 정정이 기준(3건)만큼 쌓이면 재학습
        client.post("/feedback", json=fb)
    third = client.post("/scheduler/tick").json()
    assert third["decision"]["retrain"] is True and "라벨 정정" in third["decision"]["reasons"][0]
