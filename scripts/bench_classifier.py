"""단일 레이블과 멀티레이블 머리의 파일 크기·추론 시간을 이 PC에서 비교한다.

라즈베리파이 Zero 2 WH에서 잰 값이 아니다. 가중치는 고정 시드의 임의 값이라 탐지 성능과 무관하다.
모양은 학습이 내보내는 것과 같다. 특징 17 → 은닉 32 → 출력 4(softmax) 또는 3(sigmoid).
엣지 경로는 numpy뿐이다.
"""
import json
import time
import tracemalloc

import numpy as np

from app.edge_ref.classifier import FEATURES, FaultClassifier, mlp_forward
from app.pipelines.classifier import HIDDEN

N_CELLS = 4
REPEATS = 400


def _layer(rng, rows, cols):
    return {
        "W": np.round(rng.normal(0, 0.1, size=(rows, cols)), 7).tolist(),
        "b": np.round(rng.normal(0, 0.1, size=cols), 7).tolist(),
    }


def _residual():
    return {
        "coef": np.zeros((4, 4, 3)).tolist(),
        "residual_std_mv": [[1.0] * 4 for _ in range(4)],
        "ewma_lambda": 0.1,
        "threshold": 4.0,
    }


def _model(kind: str, rng) -> dict:
    out = 4 if kind == "single_label" else 3
    model = {
        "type": "mlp_classifier",
        "classes": ["normal", "esr", "leak", "heat"] if out == 4 else ["esr", "leak", "heat"],
        "features": FEATURES,
        "window_s": 60,
        "min_valid_frac": 0.5,
        "use_current": False,
        "norm_mean": np.round(rng.normal(0, 1, size=len(FEATURES)), 7).tolist(),
        "norm_std": np.round(rng.uniform(0.5, 1.5, size=len(FEATURES)), 7).tolist(),
        "layers": [_layer(rng, len(FEATURES), HIDDEN), _layer(rng, HIDDEN, out)],
        "residual": _residual(),
    }
    if kind == "multilabel":
        model.update({
            "classifier_type": "multilabel",
            "output_activation": "sigmoid",
            "thresholds": {"esr": 0.5, "leak": 0.5, "heat": 0.5},
            "representative_priority": ["esr", "leak", "heat"],
            "loss": "BCEWithLogitsLoss",
        })
    return model


def _percentile(samples, q):
    return float(np.percentile(np.asarray(samples, dtype=float), q))


def _time_call(fn, repeats=REPEATS):
    for _ in range(30):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return {
        "median_ms": round(_percentile(samples, 50), 4),
        "p95_ms": round(_percentile(samples, 95), 4),
    }


def _forward_peak_bytes(model, x):
    tracemalloc.start()
    mlp_forward(model, x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(peak)


def measure() -> dict:
    rng = np.random.default_rng(0)
    models = {kind: _model(kind, rng) for kind in ("single_label", "multilabel")}
    x = np.random.default_rng(1).normal(size=(N_CELLS, len(FEATURES)))
    out = {}
    for kind, model in models.items():
        body = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        forward = _time_call(lambda m=model: mlp_forward(m, x))
        clf = FaultClassifier(model)
        step = {"t": 0.0, "v": np.ones(4), "i": np.nan, "temp": np.full(4, np.nan), "charge": False, "discharge": False}
        for t in range(model["window_s"]):
            step["t"] = float(t)
            clf.update(step)
        update = _time_call(lambda c=clf, s=dict(step): c.update({**s, "t": s["t"] + 1}))
        out[kind] = {
            "model_json_bytes": len(body),
            "mlp_forward": forward,
            "warm_update": update,
            "forward_tracemalloc_peak_bytes": _forward_peak_bytes(model, x),
            "probs_shape": list(mlp_forward(model, x).shape),
        }
    single, multi = out["single_label"], out["multilabel"]
    out["delta"] = {
        "model_json_bytes": multi["model_json_bytes"] - single["model_json_bytes"],
        "mlp_forward_p95_ms": round(multi["mlp_forward"]["p95_ms"] - single["mlp_forward"]["p95_ms"], 4),
        "warm_update_p95_ms": round(multi["warm_update"]["p95_ms"] - single["warm_update"]["p95_ms"], 4),
        "forward_tracemalloc_peak_bytes": (
            multi["forward_tracemalloc_peak_bytes"] - single["forward_tracemalloc_peak_bytes"]
        ),
    }
    out["note"] = (
        "이 PC의 CPython과 NumPy로 잰 값이다. 라즈베리파이 Zero 2 WH 실측이 아니고, "
        "임의 가중치라 정확도와 무관하다. tracemalloc은 파이썬 할당 정점이지 프로세스 RSS가 아니다."
    )
    return out


def main():
    print(json.dumps(measure(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
