"""모델 코드 단위 확인 (서버 없이).  실행: python -m pytest -q -p no:cacheprovider tests/test_models.py"""
import numpy as np
import pytest

from app.core import demo_data, telemetry
from app.edge_ref.residual import ResidualScorer, step_from_record
from app.pipelines import degradation, events, residual


@pytest.fixture(scope="module")
def runs():
    return demo_data.runs(seed=3)


def test_loader_keeps_nulls_as_nan_and_maps_labels():
    obs, truth = demo_data.simulate(5, "leak", duration=300, current_sensor=False)
    obs[10]["cell_voltage_v"] = [1.0, None, 1.0, 1.0]
    obs[11]["voltage_quality"] = "TAP_INVERSION"
    run = telemetry.from_records(obs, truth, run_id="x", split="train")
    assert np.isnan(run["v"][10, 1]) and not np.isnan(run["v"][10, 0])
    assert np.isnan(run["v"][11]).all()                       # 품질이 나쁘면 그 줄 전압은 쓰지 않는다
    assert np.isnan(run["i"]).all()                           # INA219 없음 → 0이 아니라 NaN
    assert set(np.unique(run["label"])) <= {0, 2} and (run["label"] == 2).any()


def test_split_is_deterministic_by_run_id():
    assert telemetry.split_of("abc") == telemetry.split_of("abc")
    splits = {telemetry.split_of(f"run-{k}") for k in range(200)}
    assert splits == {"train", "val", "test"}


def test_training_design_matches_edge_scorer(runs):
    """학습에 쓰는 표본 구성(design)과 엣지 ResidualScorer가 같은 예측을 하는지 (학습-서빙 불일치 방지)."""
    model = residual.fit([r for r in runs if r["split"] == "train" and not r["label"].any()], [], False)
    run = runs[0]
    rows = residual.design(run, False)
    sc = ResidualScorer(model)
    preds = []
    for k in range(len(run["t"])):
        o = sc.update({"t": run["t"][k], "v": run["v"][k], "i": run["i"][k], "temp": run["temp"][k],
                       "charge": run["charge"][k], "discharge": run["discharge"][k]})
        if o["valid"]:
            preds.append(o["dv_hat"])
    coef = np.asarray(model["coef"])
    expect = [np.einsum("cf,cf->c", x, coef[r]) for r, x, _ in rows]
    assert len(preds) == len(expect)
    assert np.allclose(preds, expect, atol=1e-10)


def test_scorer_resets_on_gap_and_missing_values():
    model = {"coef": np.zeros((4, 4, 3)).tolist(), "residual_std_mv": [[1.0] * 4] * 4, "ewma_lambda": 0.1,
             "threshold": 4.0}
    sc = ResidualScorer(model)
    base = {"i": np.nan, "temp": [np.nan] * 4, "charge": False, "discharge": False}
    assert not sc.update({**base, "t": 0.0, "v": np.ones(4)})["valid"]
    assert sc.update({**base, "t": 1.0, "v": np.ones(4)})["valid"]
    assert not sc.update({**base, "t": 2.0, "v": np.array([1, np.nan, 1, 1.0])})["valid"]
    assert not sc.update({**base, "t": 3.0, "v": np.ones(4)})["valid"]     # 결측 다음 줄은 다시 시작
    assert not sc.update({**base, "t": 9.0, "v": np.ones(4)})["valid"]     # 2.5초 넘게 끊김


def test_step_from_record_handles_quality_flags():
    rec = {"t_sim_s": 3.0, "cell_voltage_v": [1, 1, 1, 1], "voltage_quality": "VALID", "pack_current_a": None,
           "current_quality": "INA219_UNAVAILABLE", "cell_temperature_c": [25, None, 25, 25],
           "temperature_quality": ["VALID", "MISSING", "SATURATED_OR_OPEN", "VALID"],
           "charge_commanded": True, "discharge_commanded": False}
    s = step_from_record(rec)
    assert np.isnan(s["i"]) and np.isnan(s["temp"][1]) and np.isnan(s["temp"][2]) and s["temp"][0] == 25


def test_residual_detects_demo_faults_without_false_alarms(runs):
    res = residual.train_on(runs)
    m = res["metrics"]
    assert m["val_false_alarms_per_h"] <= 1.0
    assert m["test"]["residual"]["all"]["recall"] >= 0.5


def test_event_extraction():
    lab = np.zeros((10, 4), int)
    lab[3:6, 1] = 2
    lab[7:9, 1] = 2
    run = {"run_id": "r", "label": lab, "t": np.arange(10.0)}
    evs = events.fault_events(run)
    assert [(e["cell"], e["cls"], e["start"], e["end"]) for e in evs] == [(1, 2, 3, 5), (1, 2, 7, 8)]
    alarm = np.zeros((10, 4), bool)
    alarm[4, 1] = True
    assert events.detect(run, alarm, evs[0]) == 1.0 and events.detect(run, alarm, evs[1]) is None


def test_pack_gain_math_and_estimate():
    from app.pipelines import calibration
    g = calibration.gains_from_relcap([1.0, 1.0, 1.0, 1.0])
    assert g == [1.0, 1.0, 1.0, 1.0]
    g = calibration.gains_from_relcap([0.9, 1.0, 1.05, 1.05])
    assert g[0] > 1.0 > g[2]                                 # 정전용량이 작은 셀일수록 더 많이 변한다
    obs, truth = demo_data.simulate(21, "normal", duration=400, current_sensor=False)
    run = telemetry.from_records(obs, truth, run_id="cal")
    cal = calibration.estimate([run], min_segments=1)
    assert cal and len(cal["cell_gain"]) == 4 and all(0.8 < x < 1.2 for x in cal["cell_gain"])


def test_pack_normalized_scorer_matches_training_design(runs):
    """팩 보정 모델도 학습 표본 구성과 엣지 추론이 같은 예측을 한다."""
    from app.pipelines import calibration
    calibration.attach(runs, "estimated")
    model = residual.fit([r for r in runs if r["split"] == "train" and not r["label"].any()], [], False,
                         pack_normalized=True)
    run = next(r for r in runs if r.get("calibration"))
    rows = residual.design(run, False, pack_normalized=True)
    sc = ResidualScorer(model, run["calibration"])
    preds = []
    for k in range(len(run["t"])):
        o = sc.update({"t": run["t"][k], "v": run["v"][k], "i": run["i"][k], "temp": run["temp"][k],
                       "charge": run["charge"][k], "discharge": run["discharge"][k]})
        if o["valid"]:
            preds.append(o["dv_hat"])
    coef = np.asarray(model["coef"])
    assert np.allclose(preds, [np.einsum("cf,cf->c", x, coef[r]) for r, x, _ in rows], atol=1e-10)
    for r in runs:
        r.pop("calibration", None)


def test_relative_capacitance_needs_no_current():
    obs, truth = demo_data.simulate(11, "normal", duration=400, current_sensor=False)
    rows = degradation.estimate(telemetry.from_records(obs, truth, run_id="n"))
    assert rows and all(r["capacitance_f"] is None for r in rows)    # 전류가 없으면 절대값은 비운다
    assert all(0.85 < r["rel_capacitance"] < 1.15 for r in rows)
