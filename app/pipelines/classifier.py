"""③ 고장 분류기 학습. 라벨이 있는 run(합성 데이터, 리그 고장 주입 세션)이 필요하다.

순서
  1. ② 계수를 정상 train run으로 맞춘다 (분류기 패키지에 같이 넣어 엣지가 z를 직접 계산)
  2. run마다 60초 창을 STRIDE_S 간격으로 잘라 셀별 특징 17개를 만든다 (edge_ref/classifier.py와 같은 함수)
     라벨 = 창 끝 시점의 셀 라벨. 고장이 시작된 지 MIN_SINCE_ONSET_S가 안 된 창과 경계 근처 창은 뺀다
     창 길이·간격·최소 경과는 train_on 인자로 바꿀 수 있다 (실측은 주입이 8~60초라 20초 창을 쓴다).
     창 길이는 모델에 저장되어 엣지 FaultClassifier가 그대로 따른다
  3. 작은 MLP(특징 17 → 32 → 4)를 PyTorch로 학습한다. 클래스 불균형은 손실 가중치로 맞추고,
     val 매크로 F1이 가장 좋은 시점을 고른다 (조기 종료)
  4. 가중치를 JSON 배열로 내보낸다. 엣지는 numpy로 순전파만 한다 (ADR-011)
"""
import numpy as np

from app.core import data_client, telemetry
from app.edge_ref.classifier import FEATURES, FaultClassifier, mlp_forward, window_features
from app.edge_ref.residual import score_run
from app.pipelines import residual as residual_pipeline

WINDOW_S = 60
STRIDE_S = 5
MIN_SINCE_ONSET_S = 10
MIN_VALID_FRAC = 0.5
HIDDEN = 32
MAX_EPOCHS = 400
PATIENCE = 40
N_TEST_VECTOR_STEPS = 90


def windows(run: dict, residual_model: dict, stride: int = STRIDE_S, use_current: bool = False,
            window_s: int = WINDOW_S, min_since_onset_s: int = MIN_SINCE_ONSET_S):
    """(특징 (N,17), 라벨 (N,), 메타 [(run_id, 끝 인덱스, 셀)]). 엣지 FaultClassifier와 같은 규칙."""
    s = score_run(residual_model, run)
    z = s["z"]
    reg = telemetry.regime(run["charge"], run["discharge"])
    cur = run["i"] if use_current else np.full(len(run["t"]), np.nan)
    X, y, meta = [], [], []
    lab = run["label"]
    for e in range(window_s - 1, len(run["t"]), stride):
        sl = slice(e - window_s + 1, e + 1)
        if s["valid"][sl].mean() < MIN_VALID_FRAC:
            continue
        if run["ambiguous"] is not None and run["ambiguous"][max(0, e - 4):e + 1].any():
            continue
        if not telemetry.usable(run)[sl].all():       # 센서·통신 고장 구간은 라벨을 믿을 수 없다
            continue
        f = window_features(run["t"][sl], run["v"][sl], z[sl], reg[sl], run["temp"][sl], cur[sl])
        for k in range(f.shape[0]):
            if lab is not None:
                recent = lab[max(0, e - min_since_onset_s + 1):e + 1, k]
                if (recent != recent[-1]).any():
                    continue
            X.append(f[k])
            y.append(int(lab[e, k]) if lab is not None else 0)
            meta.append((run["run_id"], e, k))
    return np.array(X).reshape(-1, len(FEATURES)), np.array(y, dtype=int), meta


def _dataset(runs, residual_model, use_current=False, **win):
    Xs, ys, metas = [], [], []
    for r in runs:
        X, y, m = windows(r, residual_model, use_current=use_current, **win)
        Xs.append(X); ys.append(y); metas += m
    if not Xs:
        return np.zeros((0, len(FEATURES))), np.zeros(0, int), []
    return np.concatenate(Xs), np.concatenate(ys), metas


def confusion(y, p, n=len(telemetry.CLASSES)):
    m = np.zeros((n, n), dtype=int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def scores(y, p) -> dict:
    m = confusion(y, p)
    out, f1s = {}, []
    for c, name in enumerate(telemetry.CLASSES):
        tp, support, pred = m[c, c], m[c].sum(), m[:, c].sum()
        rec = tp / support if support else None
        prec = tp / pred if pred else None
        f1 = 2 * rec * prec / (rec + prec) if rec and prec else (0.0 if support else None)
        if f1 is not None:
            f1s.append(f1)
        out[name] = {"support": int(support), "recall": None if rec is None else round(float(rec), 3),
                     "precision": None if prec is None else round(float(prec), 3)}
    return {"macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
            "accuracy": round(float((y == p).mean()), 4) if len(y) else None,
            "per_class": out, "confusion": m.tolist()}


def fit_mlp(Xtr, ytr, Xva, yva, seed=0, device=None, log=None, class_weight: str = "balanced") -> dict:
    """class_weight: balanced(클래스 빈도의 역수) / sqrt(그 제곱근, 고장 창이 아주 적을 때 정상 창 오분류를 줄인다)."""
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("③ 학습에는 PyTorch가 필요함 (pip install -r requirements-train.txt)") from e
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if len(Xva) == 0:   # val이 없으면 학습 데이터로 조기 종료를 판단한다
        Xva, yva = Xtr, ytr
    mean = Xtr.mean(axis=0)
    std = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
    n_cls = len(telemetry.CLASSES)
    counts = np.bincount(ytr, minlength=n_cls).astype(float)
    weight = np.where(counts > 0, counts.sum() / (n_cls * np.maximum(counts, 1)), 0.0)
    if class_weight == "sqrt":
        weight = np.sqrt(weight)

    def t(a, dtype=torch.float32):
        return torch.as_tensor(a, dtype=dtype, device=device)

    xtr, ytr_t = t((Xtr - mean) / std), t(ytr, torch.long)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], HIDDEN), torch.nn.ReLU(),
                              torch.nn.Linear(HIDDEN, n_cls)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=t(weight))
    best, best_state, since = -1.0, None, 0
    batch = 512
    for epoch in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(xtr), device=device)
        for b in range(0, len(xtr), batch):
            idx = perm[b:b + batch]
            opt.zero_grad()
            loss_fn(net(xtr[idx]), ytr_t[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(t((Xva - mean) / std)).argmax(1).cpu().numpy()
        f1 = scores(yva, pv)["macro_f1"]
        if f1 is not None and f1 > best:
            best, since = f1, 0
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                break
        if log and epoch % 50 == 0:
            log(f"epoch {epoch} val_macro_f1 {f1}")
    layers = [{"W": best_state["0.weight"].T.round(7).tolist(), "b": best_state["0.bias"].round(7).tolist()},
              {"W": best_state["2.weight"].T.round(7).tolist(), "b": best_state["2.bias"].round(7).tolist()}]
    return {"norm_mean": mean.round(7).tolist(), "norm_std": std.round(7).tolist(), "layers": layers,
            "train_info": {"device": device, "epochs": epoch + 1, "best_val_macro_f1": best,
                           "class_weight_mode": class_weight, "class_weight": weight.round(4).tolist()}}


def event_accuracy(runs, model, onset_s: int = 30, stride: int = STRIDE_S, min_since_onset_s: int = MIN_SINCE_ONSET_S) -> dict:
    """고장 이벤트마다 시작 onset_s초 뒤부터의 창 예측 다수결이 맞았는지."""
    from app.pipelines import events
    res = {c: {"events": 0, "correct": 0} for c in telemetry.CLASSES[1:]}
    for run in runs:
        X, y, meta = windows(run, model["residual"], stride=stride, use_current=bool(model.get("use_current")),
                             window_s=int(model["window_s"]), min_since_onset_s=min_since_onset_s)
        if not len(X):
            continue
        pred = mlp_forward(model, X).argmax(1)
        for ev in events.fault_events(run):
            sel = [j for j, (_, e, k) in enumerate(meta)
                   if k == ev["cell"] and ev["start"] + onset_s <= e <= ev["end"]]
            if not sel:
                continue
            name = telemetry.CLASSES[ev["cls"]]
            res[name]["events"] += 1
            vote = np.bincount(pred[sel], minlength=len(telemetry.CLASSES)).argmax()
            res[name]["correct"] += int(vote == ev["cls"])
    return {k: {**v, "accuracy": round(v["correct"] / v["events"], 3) if v["events"] else None} for k, v in res.items()}


def test_vectors(model: dict, run: dict) -> dict:
    clf = FaultClassifier(model)
    steps = []
    for k in range(min(N_TEST_VECTOR_STEPS, len(run["t"]))):
        step = {"t": float(run["t"][k]), "v": residual_pipeline._vec(run["v"][k]),
                "i": residual_pipeline._vec(run["i"][k])[0], "temp": residual_pipeline._vec(run["temp"][k]),
                "charge": bool(run["charge"][k]), "discharge": bool(run["discharge"][k])}
        o = clf.update({**step, "v": np.array(step["v"], float), "i": np.nan if step["i"] is None else step["i"],
                        "temp": np.array(step["temp"], float)})
        steps.append({"input": step, "expected": None if o is None else {"probs": o["probs"].round(10).tolist()}})
    return {"description": "엣지 OTA 적용 후 자체 확인용. 처음부터 순서대로 update()에 넣고, expected가 있는 줄의 확률을 비교한다",
            "reference": "app/edge_ref/classifier.py", "tolerance": 1e-6, "steps": steps}


def train_on(runs: list[dict], residual_model: dict | None = None, use_current: bool = False, seed: int = 0,
             log=None, window_s: int = WINDOW_S, stride_s: int = STRIDE_S, min_since_onset_s: int = MIN_SINCE_ONSET_S,
             event_onset_s: int = 30, class_weight: str = "balanced") -> dict:
    labelled = [r for r in runs if r["label"] is not None]
    if not any(r["label"].any() for r in labelled):
        raise ValueError("고장 라벨이 있는 run이 없음 (합성 데이터 또는 리그 고장 주입 세션 필요)")
    by = {s: [r for r in labelled if r["split"] == s] for s in ("train", "val", "test")}
    if residual_model is None or residual_model.get("pack_normalized"):
        # ③ 안의 z 계산용 ②는 팩 보정 없이 쓴다 (엣지 FaultClassifier가 보정값 없이 돌기 때문에 학습과 맞춘다)
        normal = lambda rs: [r for r in rs if not r["label"].any()]   # noqa: E731
        residual_model = residual_pipeline.fit(normal(by["train"]), normal(by["val"]), use_current)
    win = {"window_s": window_s, "stride": stride_s, "min_since_onset_s": min_since_onset_s}
    data = {s: _dataset(rs, residual_model, use_current, **win) for s, rs in by.items()}
    (Xtr, ytr, _), (Xva, yva, _) = data["train"], data["val"]
    if len(Xtr) == 0:
        raise ValueError("학습 창이 없음")
    weights = fit_mlp(Xtr, ytr, Xva, yva, seed=seed, log=log, class_weight=class_weight)
    model = {"type": "mlp_classifier", "classes": telemetry.CLASSES, "features": FEATURES,
             "window_s": window_s, "min_valid_frac": MIN_VALID_FRAC, "use_current": use_current,
             "norm_mean": weights["norm_mean"], "norm_std": weights["norm_std"], "layers": weights["layers"],
             "residual": residual_model}

    def evaluate(split):
        X, y, _ = data[split]
        return scores(y, mlp_forward(model, X).argmax(1)) if len(X) else None

    val, test = evaluate("val"), evaluate("test")
    metrics = {"val_macro_f1": val["macro_f1"] if val else None, "val": val, "test": test,
               "test_events": event_accuracy(by["test"], model, onset_s=event_onset_s, stride=stride_s,
                                             min_since_onset_s=min_since_onset_s),
               "window": {"window_s": window_s, "stride_s": stride_s, "min_since_onset_s": min_since_onset_s,
                          "class_weight": class_weight},
               "windows": {s: {telemetry.CLASSES[c]: int((d[1] == c).sum()) for c in range(len(telemetry.CLASSES))}
                           for s, d in data.items()},
               "train_info": weights["train_info"]}
    vec_run = next((r for r in by["test"] + by["val"] + by["train"] if r["label"].any()), labelled[0])
    return {
        "model": model,
        "metrics": metrics,
        "input_spec": {"cells": 4, "sample_period_s": 1.0, "window_s": window_s, "record": "normalized_sample_v1",
                       "features": FEATURES, "classes": telemetry.CLASSES},
        "data_range": {"runs": len(labelled), "sources": sorted({r["source"] for r in labelled})},
        "extra_files": {"test_vectors.json": test_vectors(model, vec_run)},
    }


def train(params: dict) -> dict:
    runs = data_client.load_runs(params.get("pack_id", "pack-01"), params.get("start"), params.get("end"))
    return train_on(runs, use_current=bool(params.get("use_current") or False))
