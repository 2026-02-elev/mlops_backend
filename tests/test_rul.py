"""⑤ 잔여 수명: Ren 변환 계산, 수명 끝 찾기, 교차검증 (서버·xls 파일 없이).
실행: python -m pytest -q -p no:cacheprovider tests/test_rul.py"""
import pickle

import numpy as np
import pytest

from app.core import gate
from app.pipelines import rul
from scripts import ren_to_cycles as conv


def _step(cycle, step, status, sec, q, v_ini, v_end):
    return {"cycle": cycle, "step": step, "status": status, "seconds": sec, "q_mah": q, "v_ini": v_ini, "v_end": v_end}


def test_time_text_to_seconds():
    assert conv.seconds("0:01:33.100") == pytest.approx(93.1)
    assert conv.seconds("1:00:00.000") == 3600.0


def test_capacitance_and_esr_from_steps_constant_current():
    q = 0.020 * 85 / 3.6                                      # 20 mA로 85초 → mAh
    steps = [_step(1, 1, 1, 200, 1.1, 0.0, 2.7), _step(1, 2, 0, 85, q, 2.692, 1.0),     # 첫 사이클은 뺀다
             _step(2, 3, 1, 85, q, 1.0, 2.7), _step(2, 4, 0, 85, q, 2.692, 1.0)]
    (cyc, cap, esr), = conv.cycles_from_steps(steps)
    assert cyc == 2
    assert cap == pytest.approx(q * 3.6 / 1.692)                # C = Q / ΔV
    assert esr == pytest.approx(0.008 / 0.040)                  # 8 mV / (20 + 20 mA) = 0.2 Ω


def test_esr_uses_last_charge_substep_current():
    """batch2처럼 충전 전류를 단계적으로 낮추면 마지막 충전 단계(5 mA)와 방전(20 mA) 차이로 나눈다."""
    q5 = 0.005 * 60 / 3.6
    qd = 0.020 * 90 / 3.6
    steps = [_step(3, 11, 1, 0.1, 0.0005, 1.0, 1.0), _step(3, 12, 1, 50, 0.20, 1.0, 1.85),
             _step(3, 13, 1, 60, 0.17, 1.85, 2.36), _step(3, 14, 1, 60, q5, 2.36, 2.7),
             _step(3, 15, 0, 90, qd, 2.6955, 1.0)]
    (_, _, esr), = conv.cycles_from_steps(steps)
    assert esr == pytest.approx(0.0045 / 0.025)


def test_eol_cycle_and_censored_cell():
    cells = rul.synthetic(n_cells=3, seed=1)
    for c in cells.values():
        e = rul.eol_cycle(c, rul.EOL_SOH)
        assert e is not None and 2000 < e < 10000
    flat = {"cycle": np.arange(0, 5000, 10.0), "cap": np.ones(500), "esr": np.full(500, 0.1)}
    assert rul.eol_cycle(flat) is None                         # 기준에 닿지 않은 셀


def test_cross_validation_reports_gpr_and_baselines():
    cells = rul.synthetic(n_cells=15, seed=2)
    cv = rul.evaluate_cv(cells, use_cycle=False, folds=3)
    assert cv["cells_reached_eol"] == 15 and cv["samples"] > 0
    for k in ("gpr", "baseline_population", "baseline_linear"):
        assert np.isfinite(cv[k]["mae_cycles"])
    assert 0.0 <= cv["gpr"]["coverage_95"] <= 1.0


def test_use_cycle_model_predicts_with_matching_features():
    res = rul.train({"dataset": "synthetic", "use_cycle": True})
    assert res["model"]["features"][-1] == "cycle_k"
    c = rul.synthetic()["syn00"]
    seen = c["cycle"] <= 1500
    out = rul.predict(res["extra_files"]["model.pkl"], c["cycle"][seen], c["cap"][seen], c["esr"][seen])
    assert out["interval_95"][0] <= out["rul_cycles"] <= out["interval_95"][1]
    assert pickle.loads(res["extra_files"]["model.pkl"])["use_cycle"] is True


def test_pseudo_eol_extrapolates_log_linear_fade():
    cyc = np.arange(1, 10001, 1.0)
    soh = 0.875 - 0.041 * (np.log10(cyc) - 3)                    # Ren 중앙값처럼 1000에서 0.875, 10배마다 -0.041
    cell = {"cycle": cyc, "cap": np.where(cyc < 20, 1.0, soh), "esr": np.full(cyc.size, 0.15)}
    assert rul.eol_cycle(cell, 0.80) is None
    expect = 10 ** (3 + (0.875 - 0.80) / 0.041)                  # 약 67,000 → 상한 30,000
    assert rul.pseudo_eol(cell, 0.80) == pytest.approx(min(expect, rul.PSEUDO_EOL_CAP), rel=0.02)
    assert rul.pseudo_eol(cell, 0.83) == pytest.approx(10 ** (3 + 0.045 / 0.041), rel=0.05)


def test_gate_data_kind_separates_public_and_synthetic_rul():
    assert gate.data_kind({"data_range": {"dataset": "synthetic"}}) == "synthetic"
    assert gate.data_kind({"data_range": {"dataset": "ren"}}) == "ren"
    assert gate.data_kind({"data_range": {"sources": ["measured_normal"]}}) == "measured"
    assert gate.data_kind({"data_range": {}}) is None
