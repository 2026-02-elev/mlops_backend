"""복합 장애 디코딩과 기존 softmax 계약.

여기의 확률표는 테스트가 넣은 값이다. 실측 복합 장애를 맞혔다는 뜻이 아니다.
"""
import json

import numpy as np
import pytest

from app.core import demo_data, telemetry
from app.edge_ref.classifier import (
    CLASSIFIER_MULTI, CLASSIFIER_SINGLE, FAULT_CLASSES, FEATURES, REPRESENTATIVE_PRIORITY,
    ClassifierConfigError, FaultClassifier, decode_probs, mlp_forward, validate_classifier,
)
from app.pipelines import classifier as clf_pipe
from app.schemas import TrainRequest


def _residual():
    return {
        "coef": np.zeros((4, 4, 3)).tolist(),
        "residual_std_mv": [[1.0] * 4 for _ in range(4)],
        "ewma_lambda": 0.5,
        "threshold": 4.0,
    }


def _layers(in_dim, out_dim, bias):
    return [{"W": np.zeros((in_dim, out_dim)).tolist(), "b": list(bias)}]


def _single(**over):
    model = {
        "type": "mlp_classifier",
        "classes": ["normal", "esr", "leak", "heat"],
        "window_s": 3,
        "min_valid_frac": 0.5,
        "use_current": False,
        "norm_mean": [0.0] * len(FEATURES),
        "norm_std": [1.0] * len(FEATURES),
        "layers": _layers(len(FEATURES), 4, [0.0, 0.0, 0.0, 0.0]),
        "residual": _residual(),
    }
    model.update(over)
    return model


def _multi(bias=None, **over):
    model = {
        "type": "mlp_classifier",
        "classifier_type": "multilabel",
        "output_activation": "sigmoid",
        "classes": ["esr", "leak", "heat"],
        "thresholds": {"esr": 0.5, "leak": 0.5, "heat": 0.5},
        "representative_priority": list(REPRESENTATIVE_PRIORITY),
        "window_s": 3,
        "min_valid_frac": 0.5,
        "use_current": False,
        "norm_mean": [0.0] * len(FEATURES),
        "norm_std": [1.0] * len(FEATURES),
        "layers": _layers(len(FEATURES), 3, bias or [0.0, 0.0, 0.0]),
        "residual": _residual(),
    }
    model.update(over)
    return model


def _step(t, v=None):
    return {
        "t": float(t),
        "v": np.ones(4) if v is None else np.asarray(v, dtype=float),
        "i": np.nan,
        "temp": np.full(4, np.nan),
        "charge": False,
        "discharge": False,
    }


def _softmax_row(logits):
    z = np.asarray(logits, dtype=float)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def test_legacy_softmax_matches_hand_formula_and_keeps_one_label():
    model = {
        "norm_mean": [0.0, 0.0],
        "norm_std": [1.0, 1.0],
        "classes": ["normal", "esr", "leak", "heat"],
        "layers": [{"W": [[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], "b": [0.0, 0.0, 0.0, 0.0]}],
    }
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    probs = mlp_forward(model, x)
    assert np.allclose(probs[0], _softmax_row([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(probs[1], _softmax_row([0.0, 2.0, 0.0, 0.0]))
    assert np.allclose(probs.sum(axis=1), 1.0)

    tagged = {**model, "classifier_type": "single_label", "output_activation": "softmax"}
    alias = {**model, "classifier_type": "softmax"}
    assert np.allclose(probs, mlp_forward(tagged, x))
    assert np.allclose(probs, mlp_forward(alias, x))

    decoded = decode_probs(model, probs)
    assert decoded["classifier_type"] == CLASSIFIER_SINGLE
    assert decoded["probs_layout"] == "softmax_classes"
    assert "fault_probs" not in decoded
    assert decoded["label"] == ["normal", "esr"]
    assert decoded["labels"] == [[], ["esr"]]
    assert decoded["is_multi_fault"] == [False, False]
    assert decoded["probs"] is probs


def test_single_label_cells_can_differ_and_normal_is_not_a_fault_label():
    probs = np.array([
        [0.1, 0.7, 0.1, 0.1],
        [0.1, 0.1, 0.7, 0.1],
        [0.1, 0.1, 0.1, 0.7],
        [0.7, 0.1, 0.1, 0.1],
    ])
    out = decode_probs(_single(), probs)
    assert out["label"] == ["esr", "leak", "heat", "normal"]
    assert out["labels"] == [["esr"], ["leak"], ["heat"], []]
    assert out["probs"].shape == (4, 4)


def test_multilabel_decoder_cases_are_fixtures_not_measured_detection():
    """요청 예시와 같은 반환 구조. 클래스 문자열은 기존 API의 소문자다."""
    model = _multi()

    only_esr = decode_probs(model, np.array([
        [0.9, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
    ]))
    assert only_esr["labels"] == [["esr"], [], [], []]
    assert only_esr["label"] == ["esr", "normal", "normal", "normal"]
    assert only_esr["is_multi_fault"] == [False, False, False, False]

    esr_leak = decode_probs(model, np.array([[0.7, 0.9, 0.2]] + [[0.0, 0.0, 0.0]] * 3))
    assert esr_leak["labels"][0] == ["esr", "leak"]          # 클래스 순서. 확률 순서가 아니다
    assert esr_leak["label"][0] == "leak"                    # 대표는 더 높은 확률
    assert esr_leak["is_multi_fault"][0] is True

    esr_heat = decode_probs(model, np.array([[0.8, 0.1, 0.6]] + [[0.0, 0.0, 0.0]] * 3))
    assert esr_heat["labels"][0] == ["esr", "heat"]
    assert esr_heat["label"][0] == "esr"

    leak_heat = decode_probs(model, np.array([[0.1, 0.7, 0.7]] + [[0.0, 0.0, 0.0]] * 3))
    assert leak_heat["labels"][0] == ["leak", "heat"]
    assert leak_heat["label"][0] == "leak"                   # 동률이면 esr, leak, heat 중 앞쪽

    all_three = decode_probs(model, np.array([[0.9, 0.9, 0.9]] + [[0.0, 0.0, 0.0]] * 3))
    assert all_three["labels"][0] == ["esr", "leak", "heat"]
    assert all_three["label"][0] == "esr"
    assert NORMAL_NOT_MIXED(all_three["labels"][0])

    per_cell = decode_probs(model, np.array([
        [0.9, 0.1, 0.1],
        [0.1, 0.9, 0.1],
        [0.1, 0.1, 0.9],
        [0.1, 0.1, 0.1],
    ]))
    assert per_cell["labels"] == [["esr"], ["leak"], ["heat"], []]
    assert per_cell["label"] == ["esr", "leak", "heat", "normal"]

    mixed = decode_probs(model, np.array([
        [0.9, 0.8, 0.1],
        [0.1, 0.9, 0.85],
        [0.2, 0.2, 0.2],
        [0.0, 0.0, 0.0],
    ]))
    assert mixed["labels"] == [["esr", "leak"], ["leak", "heat"], [], []]
    assert mixed["is_multi_fault"] == [True, True, False, False]
    assert mixed["classifier_type"] == CLASSIFIER_MULTI
    assert mixed["probs_layout"] == "independent_faults"
    assert mixed["fault_probs"] is mixed["probs"]
    assert not np.allclose(mixed["probs"].sum(axis=1), 1.0)


def NORMAL_NOT_MIXED(labels):
    return "normal" not in labels


def test_threshold_boundary_includes_equal_and_tie_uses_fixed_priority():
    model = _multi()
    out = decode_probs(model, np.array([[0.5, 0.499, 0.5]] + [[0.1, 0.1, 0.1]] * 3))
    assert out["labels"][0] == ["esr", "heat"]
    assert out["label"][0] == "esr"
    tied = decode_probs(model, np.array([[0.8, 0.8, 0.2]] + [[0.0, 0.0, 0.0]] * 3))
    assert tied["label"][0] == "esr"
    assert list(REPRESENTATIVE_PRIORITY) == ["esr", "leak", "heat"]


def test_uppercase_metadata_returns_existing_lowercase_names():
    model = _multi(
        classes=["ESR", "LEAK", "HEAT"],
        thresholds={"HEAT": 0.5, "LEAK": 0.5, "ESR": 0.5},
    )
    out = decode_probs(model, np.array([[0.2, 0.9, 0.8]] + [[0.0, 0.0, 0.0]] * 3))
    assert out["labels"][0] == ["leak", "heat"]
    assert out["label"][0] == "leak"


@pytest.mark.parametrize("model", [
    {"classifier_type": "ensemble"},
    {"classifier_type": "multilabel"},
    {"classifier_type": "multilabel", "output_activation": "softmax", "classes": ["esr", "leak", "heat"],
     "thresholds": {"esr": 0.5, "leak": 0.5, "heat": 0.5}},
    {"classifier_type": "multilabel", "output_activation": "sigmoid", "classes": ["normal", "esr", "leak", "heat"],
     "thresholds": {"normal": 0.5, "esr": 0.5, "leak": 0.5, "heat": 0.5}},
    {"classifier_type": "multilabel", "output_activation": "sigmoid", "classes": ["esr", "leak", "heat"]},
    {"classifier_type": "multilabel", "output_activation": "sigmoid", "classes": ["esr", "leak", "heat"],
     "thresholds": {"esr": 0.5, "leak": 0.5, "heat": 0.5, "extra": 0.5}},
    {"classifier_type": "multilabel", "output_activation": "sigmoid", "classes": ["esr", "leak", "heat"],
     "thresholds": {"esr": 0.0, "leak": 0.5, "heat": 0.5}},
    {"classifier_type": "multilabel", "output_activation": "sigmoid", "classes": ["esr", "leak", "heat"],
     "thresholds": {"esr": True, "leak": 0.5, "heat": 0.5}},
    {"classifier_type": "multilabel", "output_activation": "sigmoid", "classes": ["ESR", "esr", "leak"],
     "thresholds": {"esr": 0.5, "leak": 0.5, "heat": 0.5}},
    {"classifier_type": "single_label", "output_activation": "sigmoid", "classes": ["normal", "esr", "leak", "heat"]},
    {"classes": ["normal", "esr", "leak", "heat"], "thresholds": {"esr": 0.5}},
    {"classifier_type": "multilabel", "output_activation": "sigmoid", "classes": ["esr", "leak", "heat"],
     "thresholds": {"esr": 0.5, "leak": 0.5, "heat": 0.5}, "representative_priority": ["heat", "leak", "esr"]},
])
def test_invalid_model_config_is_rejected(model):
    model = {
        "norm_mean": [0.0] * len(FEATURES),
        "norm_std": [1.0] * len(FEATURES),
        "layers": _layers(len(FEATURES), 4 if model.get("classifier_type") != "multilabel" else 3, [0, 0, 0, 0][:4 if model.get("classifier_type") != "multilabel" else 3]),
        "window_s": 3,
        "residual": _residual(),
        **model,
    }
    with pytest.raises(ClassifierConfigError):
        validate_classifier(model)


def test_output_width_must_match_classes():
    bad = _multi()
    bad["layers"] = _layers(len(FEATURES), 4, [0, 0, 0, 0])
    with pytest.raises(ClassifierConfigError, match="마지막 층"):
        FaultClassifier(bad)
    with pytest.raises(ClassifierConfigError, match="차원"):
        decode_probs(_multi(), np.zeros((4, 4)))
    with pytest.raises(ClassifierConfigError, match="유한하지 않은"):
        decode_probs(_multi(), np.full((4, 3), np.nan))


def test_large_logits_stay_finite_and_independent():
    model = _multi(bias=[1000.0, -1000.0, 0.0])
    probs = mlp_forward(model, np.zeros((1, len(FEATURES))))
    assert np.isfinite(probs).all()
    assert probs[0, 0] == pytest.approx(1.0)
    assert probs[0, 1] == pytest.approx(0.0)
    assert probs[0, 2] == pytest.approx(0.5)
    assert probs.sum() != pytest.approx(1.0)


def test_update_keeps_softmax_contract_and_json_model_roundtrip():
    raw = json.loads(json.dumps(_single(layers=_layers(len(FEATURES), 4, [0.0, 4.0, 0.0, 0.0]))))
    clf = FaultClassifier(raw)
    assert clf.update(_step(0)) is None
    assert clf.update(_step(1)) is None
    out = clf.update(_step(2))
    assert out is not None
    assert out["probs"].shape == (4, 4)
    assert np.allclose(out["probs"].sum(axis=1), 1.0)
    assert out["label"] == ["esr"] * 4
    assert out["labels"] == [["esr"]] * 4
    assert out["classifier_type"] == CLASSIFIER_SINGLE
    assert set(out) == {"probs", "label", "labels", "classifier_type", "probs_layout", "is_multi_fault"}


def test_missing_measurements_return_none_without_guessing_a_label():
    clf = FaultClassifier(_single())
    for t in range(3):
        assert clf.update(_step(t, v=[np.nan] * 4)) is None


def test_classifier_does_not_change_residual_threshold_or_emit_control_fields():
    clf = FaultClassifier(_single(window_s=2))
    threshold = clf.residual.threshold
    assert clf.update(_step(0)) is None
    out = clf.update(_step(1, v=[1.0, 1.0, 1.0, 1.2]))
    assert out is not None
    assert clf.residual.threshold == threshold
    assert set(out).isdisjoint({"alarm", "trip", "relay", "mosfet", "score", "threshold"})
    assert np.max(np.abs(clf.residual.ewma_v)) > 0


def test_ota_vectors_still_compare_probs_only(tmp_path):
    from app.edge_ref.ota_agent import OtaAgent
    model = _single(layers=_layers(len(FEATURES), 4, [0.0, 3.0, 0.0, 0.0]))
    clf = FaultClassifier(model)
    steps = []
    for t in range(4):
        step = {"t": float(t), "v": [1.0] * 4, "i": None, "temp": [None] * 4, "charge": False, "discharge": False}
        out = clf.update(_step(t))
        steps.append({"input": step, "expected": None if out is None else {"probs": out["probs"].round(10).tolist()}})
    ok, detail = OtaAgent(None, "pack-01", tmp_path, model_name="classifier")._run_test_vectors(
        model, {"tolerance": 1e-6, "steps": steps})
    assert ok, detail
    assert all(set(s["expected"]) == {"probs"} for s in steps if s["expected"] is not None)


def test_edge_inference_does_not_import_torch():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "app" / "edge_ref" / "classifier.py").read_text(encoding="utf-8")
    assert "import torch" not in source


def test_shipped_labels_cannot_store_two_faults_on_one_cell():
    obs, truth = demo_data.simulate(1, "esr", duration=300)
    for row in truth:
        masks = [row["target_esr_mask"], row["target_leak_mask"], row["target_heat_mask"]]
        assert sum(m != 0 for m in masks) <= 1
    run = telemetry.from_records(obs, truth, run_id="one-fault", split="train")
    assert run["label"].ndim == 2
    assert set(np.unique(run["label"])) <= {0, 1, 2, 3}
    hot = clf_pipe.integer_labels_to_multihot(run["label"].reshape(-1))
    assert hot.shape[1] == 3
    assert set(np.unique(hot.sum(axis=1))) <= {0.0, 1.0}
    info = clf_pipe.label_cooccurrence([run])
    assert info["can_represent_two_faults_on_one_cell"] is False
    from app.core.measured import sample_label
    got = sample_label({"cell_voltage_v": [1, 1, 1, 1]},
                       {"training_eligible": "true", "phase_result": "COMPLETED", "phase_censored": "false",
                        "injection_type": "LEAK", "injection_active": "true", "cell_id": "2"})
    assert got["cls"] == 2 and got["cell"] == 1


def test_train_request_defaults_to_the_legacy_head():
    assert TrainRequest().classifier_head is None
    assert TrainRequest(classifier_head="multilabel").classifier_head == "multilabel"
    with pytest.raises(Exception):
        TrainRequest(classifier_head="both")


def test_multilabel_training_separates_single_faults_only():
    """분리된 단일 장애 특징으로 학습 코드가 도는지 확인한다. 복합 장애 성능이 아니다."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)

    def blob(col, n, cls):
        center = np.zeros(len(FEATURES))
        if col is not None:
            center[col] = 4.0
        return center + rng.normal(0, 0.15, size=(n, len(FEATURES))), np.full(n, cls)

    parts = [blob(None, 40, 0), blob(0, 40, 1), blob(1, 40, 2), blob(2, 40, 3)]
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    order = rng.permutation(len(y))
    X, y = X[order], y[order]
    cut = int(len(y) * 0.75)
    weights = clf_pipe.fit_mlp_multilabel(X[:cut], y[:cut], X[cut:], y[cut:], seed=0, max_epochs=80, patience=25)
    assert weights["train_info"]["loss"] == "BCEWithLogitsLoss"
    assert len(weights["train_info"]["pos_weight"]) == 3
    assert min(weights["train_info"]["pos_weight"]) > 1
    model = clf_pipe.assemble_multilabel_model(weights, _residual(), use_current=False, window_s=3)
    assert validate_classifier(model) == CLASSIFIER_MULTI
    held = clf_pipe.multilabel_scores(
        clf_pipe.integer_labels_to_multihot(y[cut:]), mlp_forward(model, X[cut:]), model["thresholds"])
    assert held["multi_fault_measured"] is False
    assert held["macro_f1"] is not None and held["macro_f1"] >= 0.8
    clf = FaultClassifier(model)
    for t in range(2):
        assert clf.update(_step(t)) is None
    out = clf.update(_step(2))
    assert out["probs"].shape == (4, 3)
    assert out["fault_probs"] is out["probs"]
    assert set(out["label"]).issubset({"normal", "esr", "leak", "heat"})
