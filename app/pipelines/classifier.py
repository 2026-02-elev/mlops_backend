"""③ 고장 분류기 학습. 라벨이 있는 run(합성 데이터, 리그 고장 주입 세션)이 필요하다.

순서
  1. ② 계수를 정상 train run으로 맞춘다 (분류기 패키지에 같이 넣어 엣지가 z를 직접 계산)
  2. run마다 60초 창을 STRIDE_S 간격으로 잘라 셀별 특징 17개를 만든다 (edge_ref/classifier.py와 같은 함수)
     라벨 = 창 끝 시점의 셀 라벨. 고장이 시작된 지 MIN_SINCE_ONSET_S가 안 된 창과 경계 근처 창은 뺀다
     창 길이·간격·최소 경과는 train_on 인자로 바꿀 수 있다 (실측은 주입이 8~60초라 20초 창을 쓴다).
     창 길이는 모델에 저장되어 엣지 FaultClassifier가 그대로 따른다
  3. 작은 MLP를 PyTorch로 학습한다. 기본은 특징 17 → 32 → 4, CrossEntropy, softmax.
     head="multilabel"이면 17 → 32 → 3(esr, leak, heat), BCEWithLogitsLoss, sigmoid.
  4. 가중치를 JSON 배열로 내보낸다. 엣지는 numpy로 순전파만 한다 (ADR-011)

기본 train() / train_on()은 softmax 단일 레이블이다. 기존 모델 파일·게이트·OTA 테스트 벡터를 유지한다.
정수 라벨만 있는 run(합성, 2026-11 실측 번들)이면 멀티레이블 학습 라벨은 한 행의 정답 비트가 최대 하나다.
그 학습으로 복합 장애 실측 성능이 나왔다고 보지 않는다.
run에 label_multi (T,4,3)가 있으면(2026-11-21 실측 복합 고장 데이터셋, core/fault_dataset.py)
멀티레이블은 그 multi-hot을 그대로 정답으로 쓰고, softmax는 한 셀에 고장이 둘 이상인 창을 뺀다.
"""
import numpy as np

from app.core import data_client, telemetry
from app.edge_ref.classifier import (
    CLASSIFIER_MULTI, FAULT_CLASSES, FEATURES, REPRESENTATIVE_PRIORITY, ClassifierConfigError,
    FaultClassifier, decode_probs, mlp_forward, validate_classifier, window_features,
)
from app.edge_ref.residual import score_run
from app.pipelines import residual as residual_pipeline

if tuple(telemetry.CLASSES[1:]) != tuple(FAULT_CLASSES):
    raise RuntimeError("고장 클래스 순서가 telemetry.CLASSES와 edge_ref.classifier.FAULT_CLASSES가 다름")

WINDOW_S = 60
STRIDE_S = 5
MIN_SINCE_ONSET_S = 10
MIN_VALID_FRAC = 0.5
HIDDEN = 32
MAX_EPOCHS = 400
PATIENCE = 40
N_TEST_VECTOR_STEPS = 90


def windows(run: dict, residual_model: dict, stride: int = STRIDE_S, use_current: bool = False,
            window_s: int = WINDOW_S, min_since_onset_s: int = MIN_SINCE_ONSET_S, multi: bool = False):
    """(특징 (N,17), 라벨 (N,) 또는 multi면 (N,3) multi-hot, 메타 [(run_id, 끝 인덱스, 셀)]). 엣지 FaultClassifier와 같은 규칙.

    run에 label_multi (T,4,3)가 있으면(실측 복합 고장 데이터셋) 그 값으로 창 라벨과 "최근 라벨이 같은지"를 정한다.
    softmax(multi=False)는 한 셀에 고장이 둘 이상인 창을 담을 수 없어서 뺀다."""
    s = score_run(residual_model, run)
    z = s["z"]
    reg = telemetry.regime(run["charge"], run["discharge"])
    cur = run["i"] if use_current else np.full(len(run["t"]), np.nan)
    X, y, meta = [], [], []
    lab = run["label"]
    labm = run.get("label_multi")
    amb_cell = run.get("ambiguous_cell")         # 셀마다 애매한 시점이 있으면 시점 전체 대신 셀별로 뺀다
    for e in range(window_s - 1, len(run["t"]), stride):
        sl = slice(e - window_s + 1, e + 1)
        if s["valid"][sl].mean() < MIN_VALID_FRAC:
            continue
        if amb_cell is None and run["ambiguous"] is not None and run["ambiguous"][max(0, e - 4):e + 1].any():
            continue
        if not telemetry.usable(run)[sl].all():       # 센서·통신 고장 구간은 라벨을 믿을 수 없다
            continue
        f = window_features(run["t"][sl], run["v"][sl], z[sl], reg[sl], run["temp"][sl], cur[sl])
        for k in range(f.shape[0]):
            if amb_cell is not None and amb_cell[max(0, e - 4):e + 1, k].any():
                continue
            if labm is not None:
                recent = labm[max(0, e - min_since_onset_s + 1):e + 1, k]
                if (recent != recent[-1]).any() or (not multi and int(recent[-1].sum()) >= 2):
                    continue
            elif lab is not None:
                recent = lab[max(0, e - min_since_onset_s + 1):e + 1, k]
                if (recent != recent[-1]).any():
                    continue
            X.append(f[k])
            if multi:
                y.append(labm[e, k].astype(float) if labm is not None
                         else integer_labels_to_multihot([int(lab[e, k]) if lab is not None else 0])[0])
            else:
                y.append(int(lab[e, k]) if lab is not None else 0)
            meta.append((run["run_id"], e, k))
    if multi:
        return np.array(X).reshape(-1, len(FEATURES)), np.array(y, dtype=float).reshape(-1, len(FAULT_CLASSES)), meta
    return np.array(X).reshape(-1, len(FEATURES)), np.array(y, dtype=int), meta


def _dataset(runs, residual_model, use_current=False, multi=False, **win):
    Xs, ys, metas = [], [], []
    for r in runs:
        X, y, m = windows(r, residual_model, use_current=use_current, multi=multi, **win)
        Xs.append(X); ys.append(y); metas += m
    if not Xs:
        y0 = np.zeros((0, len(FAULT_CLASSES))) if multi else np.zeros(0, int)
        return np.zeros((0, len(FEATURES))), y0, []
    return np.concatenate(Xs), np.concatenate(ys), metas


def as_multihot(y: np.ndarray) -> np.ndarray:
    """창 라벨 → (N, 3) multi-hot. 이미 multi-hot(실측 복합 고장 라벨)이면 그대로, 정수면 펼친다."""
    y = np.asarray(y)
    return y.astype(np.float64) if y.ndim == 2 else integer_labels_to_multihot(y)


def window_counts(y: np.ndarray) -> dict:
    y = np.asarray(y)
    if y.ndim == 1:
        return {telemetry.CLASSES[c]: int((y == c).sum()) for c in range(len(telemetry.CLASSES))}
    n_on = (y >= 0.5).sum(axis=1)
    return {"normal": int((n_on == 0).sum()),
            **{name: int((y[:, c] >= 0.5).sum()) for c, name in enumerate(FAULT_CLASSES)},
            "two_or_more": int((n_on >= 2).sum())}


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


THRESHOLD_GRID = [round(float(x), 2) for x in np.linspace(0.05, 0.95, 19)]


def integer_labels_to_multihot(y: np.ndarray) -> np.ndarray:
    """클래스 번호 (0 정상, 1 esr, 2 leak, 3 heat) → (N, 3) multi-hot.

    한 칸이 정수 하나라 각 행의 1은 최대 한 개다. 두 고장을 동시에 맞힌 정답이 아니다.
    """
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("라벨은 표본마다 정수 하나여야 함. 복합 장애 행을 이 함수로 만들 수 없다")
    out = np.zeros((len(y), len(FAULT_CLASSES)), dtype=np.float64)
    for i, raw in enumerate(y.tolist()):
        c = int(raw)
        if c == 0:
            continue
        if c < 1 or c > len(FAULT_CLASSES):
            raise ValueError(f"알 수 없는 클래스 번호 {c}. 0 정상 / 1 esr / 2 leak / 3 heat")
        out[i, c - 1] = 1.0
    return out


def label_cooccurrence(runs) -> dict:
    """저장 라벨이 한 셀의 복합 장애를 담을 수 있는지. 담을 수 없으면 복합 성능을 계산하지 않는다."""
    if runs and all(r.get("label_multi") is not None for r in runs):
        same = cross = steps = 0
        for run in runs:
            m = np.asarray(run["label_multi"])
            steps += len(m)
            same += int((m.sum(axis=2) >= 2).any(axis=1).sum())
            cross += int((m.any(axis=2).sum(axis=1) >= 2).sum())
        return {"encoding": "multi_hot_per_cell_time", "can_represent_two_faults_on_one_cell": True,
                "timesteps": steps, "timesteps_with_two_or_more_faults_on_one_cell": same,
                "timesteps_with_faults_on_two_or_more_cells": cross}
    timesteps = 0
    multi_cell = 0
    for run in runs:
        lab = run.get("label")
        if lab is None:
            continue
        for row in np.asarray(lab):
            timesteps += 1
            if int(np.count_nonzero(row)) >= 2:
                multi_cell += 1
    return {
        "encoding": "one_integer_class_per_cell_time",
        "can_represent_two_faults_on_one_cell": False,
        "timesteps": timesteps,
        "timesteps_with_faults_on_two_or_more_cells": multi_cell,
    }


def _binary_f1(y, pred) -> float | None:
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    if tp + fp + fn == 0:
        return None
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def _macro_f1_at(Y, P, cuts) -> float | None:
    scores = []
    for c, cut in enumerate(cuts):
        f1 = _binary_f1(Y[:, c], np.asarray(P)[:, c] >= cut)
        if f1 is not None:
            scores.append(f1)
    return float(np.mean(scores)) if scores else None


def multilabel_scores(Y, P, thresholds: dict, measured_multi: bool = False) -> dict:
    """고장별 점수. measured_multi=False면 단일 장애 라벨을 펼친 multi-hot이라 복합 장애 점수가 아니다.
    True면 실측 복합 고장 라벨(label_multi)로 잰 점수다."""
    Y = np.asarray(Y, dtype=float)
    P = np.asarray(P, dtype=float)
    cuts = [float(thresholds[name]) for name in FAULT_CLASSES]
    pred = np.column_stack([P[:, c] >= cuts[c] for c in range(len(FAULT_CLASSES))])
    truth = Y >= 0.5
    per = {}
    f1s = []
    for c, name in enumerate(FAULT_CLASSES):
        f1 = _binary_f1(truth[:, c], pred[:, c])
        tp = int((truth[:, c] & pred[:, c]).sum())
        support = int(truth[:, c].sum())
        pred_n = int(pred[:, c].sum())
        rec = tp / support if support else None
        prec = tp / pred_n if pred_n else None
        if f1 is not None:
            f1s.append(f1)
        per[name] = {
            "support": support,
            "recall": None if rec is None else round(float(rec), 3),
            "precision": None if prec is None else round(float(prec), 3),
            "f1": None if f1 is None else round(float(f1), 3),
        }
    exact = float((pred == truth).all(axis=1).mean()) if len(Y) else None
    return {
        "scope": "measured_multi_hot_labels" if measured_multi else "single_fault_labels_as_multihot",
        "multi_fault_measured": bool(measured_multi),
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "exact_match": None if exact is None else round(exact, 4),
        "per_fault": per,
    }


def tune_thresholds(Y, P) -> tuple[dict, dict]:
    """고장마다 검증 multi-hot F1이 가장 큰 임계값. 양성이 없으면 0.5를 적고 tuned=false.

    동점이면 더 높은 임계값을 고른다. 복합 장애 표본으로 고른 값이 아니다.
    """
    Y = np.asarray(Y, dtype=float)
    P = np.asarray(P, dtype=float)
    thresholds = {}
    tuned = {}
    chosen = {}
    for c, name in enumerate(FAULT_CLASSES):
        if float(Y[:, c].sum()) <= 0:
            thresholds[name] = 0.5
            tuned[name] = False
            chosen[name] = None
            continue
        best_thr, best_f1 = 0.5, -1.0
        for thr in THRESHOLD_GRID:
            f1 = _binary_f1(Y[:, c], P[:, c] >= thr)
            score = -1.0 if f1 is None else float(f1)
            if score > best_f1 + 1e-12 or (abs(score - best_f1) <= 1e-12 and thr > best_thr):
                best_thr, best_f1 = float(thr), score
        thresholds[name] = best_thr
        tuned[name] = True
        chosen[name] = None if best_f1 < 0 else round(best_f1, 4)
    selection = {
        "method": "per_class_max_f1",
        "grid": list(THRESHOLD_GRID),
        "tie_break": "higher_threshold",
        "tuned": tuned,
        "f1_at_threshold": chosen,
        "fallback_if_no_positives": 0.5,
        "note": "단일 장애 라벨을 multi-hot으로 펼친 창으로 고른 값이다. 복합 장애 실측 임계값이 아니다.",
    }
    return thresholds, selection


def _pos_weight(Y, class_weight: str) -> tuple[np.ndarray, list[str]]:
    if class_weight not in ("balanced", "sqrt"):
        raise ValueError("class_weight는 balanced 또는 sqrt")
    pos = np.asarray(Y, dtype=float).sum(axis=0)
    neg = len(Y) - pos
    weight = np.ones(len(FAULT_CLASSES), dtype=np.float64)
    absent = []
    for c, name in enumerate(FAULT_CLASSES):
        if pos[c] > 0:
            weight[c] = neg[c] / pos[c]
        else:
            absent.append(name)
    if class_weight == "sqrt":
        weight = np.sqrt(weight)
    return weight, absent


def _multilabel_layers(state: dict) -> list[dict]:
    return [
        {"W": state["0.weight"].T.round(7).tolist(), "b": state["0.bias"].round(7).tolist()},
        {"W": state["2.weight"].T.round(7).tolist(), "b": state["2.bias"].round(7).tolist()},
    ]


def _numpy_fault_probs(mean, std, state, X) -> np.ndarray:
    """학습 중 선택한 가중치를 엣지와 같은 numpy 순전파로 확률화한다."""
    tmp = {
        "classifier_type": CLASSIFIER_MULTI,
        "output_activation": "sigmoid",
        "norm_mean": mean,
        "norm_std": std,
        "layers": [
            {"W": state["0.weight"].T, "b": state["0.bias"]},
            {"W": state["2.weight"].T, "b": state["2.bias"]},
        ],
    }
    return mlp_forward(tmp, X)


def fit_mlp_multilabel(Xtr, ytr, Xva, yva, seed=0, device=None, log=None, class_weight: str = "balanced",
                       max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE) -> dict:
    """고장 3출력. 손실은 BCEWithLogitsLoss, 양성 가중치는 학습 행의 음성/양성 비.

    가중치는 임계값 0.5에서의 검증 매크로 F1으로 고르고, 그 다음 검증 확률로 임계값을 고른다.
    정답은 정수 라벨을 펼친 것이라 복합 장애 행이 없다.
    """
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("③ 학습에는 PyTorch가 필요함 (pip install -r requirements-train.txt)") from e
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    val_copied = len(Xva) == 0
    if val_copied:
        Xva, yva = Xtr, ytr
    Ytr = as_multihot(ytr)
    Yva = as_multihot(yva)
    mean = Xtr.mean(axis=0)
    std = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
    pos_weight, absent = _pos_weight(Ytr, class_weight)

    def t(a, dtype=torch.float32):
        return torch.as_tensor(a, dtype=dtype, device=device)

    xtr = t((Xtr - mean) / std)
    ytr_t = t(Ytr)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xtr.shape[1], HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, len(FAULT_CLASSES)),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=t(pos_weight))
    best, best_state, since = -1.0, None, 0
    batch = 512
    epoch = -1
    for epoch in range(max_epochs):
        net.train()
        perm = torch.randperm(len(xtr), device=device)
        for b in range(0, len(xtr), batch):
            idx = perm[b:b + batch]
            opt.zero_grad()
            loss_fn(net(xtr[idx]), ytr_t[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(t((Xva - mean) / std))).cpu().numpy()
        f1 = _macro_f1_at(Yva, pv, [0.5] * len(FAULT_CLASSES))
        if f1 is not None and f1 > best:
            best, since = f1, 0
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
        if log and epoch % 50 == 0:
            log(f"epoch {epoch} val_fault_macro_f1@0.5 {f1}")
    if best_state is None:
        best_state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
    Pva = _numpy_fault_probs(mean, std, best_state, Xva)
    thresholds, selection = tune_thresholds(Yva, Pva)
    selection["split"] = "train_because_val_empty" if val_copied else "val"
    selection["weights_selected_at_threshold"] = 0.5
    return {
        "norm_mean": mean.round(7).tolist(),
        "norm_std": std.round(7).tolist(),
        "layers": _multilabel_layers(best_state),
        "thresholds": thresholds,
        "threshold_selection": selection,
        "train_info": {
            "device": device,
            "epochs": epoch + 1,
            "best_val_fault_macro_f1_at_0.5": None if best < 0 else round(float(best), 4),
            "loss": "BCEWithLogitsLoss",
            "class_weight_mode": class_weight,
            "pos_weight": pos_weight.round(4).tolist(),
            "classes_without_positives": absent,
            "val_copied_from_train": val_copied,
            "label_rows_are_single_fault": bool(np.asarray(ytr).ndim == 1),
        },
    }


def assemble_multilabel_model(weights: dict, residual_model: dict, *, use_current: bool, window_s: int) -> dict:
    model = {
        "type": "mlp_classifier",
        "classifier_type": CLASSIFIER_MULTI,
        "output_activation": "sigmoid",
        "classes": list(FAULT_CLASSES),
        "thresholds": weights["thresholds"],
        "threshold_selection": weights["threshold_selection"],
        "representative_priority": list(REPRESENTATIVE_PRIORITY),
        "loss": "BCEWithLogitsLoss",
        "features": FEATURES,
        "window_s": window_s,
        "min_valid_frac": MIN_VALID_FRAC,
        "use_current": use_current,
        "norm_mean": weights["norm_mean"],
        "norm_std": weights["norm_std"],
        "layers": weights["layers"],
        "residual": residual_model,
    }
    validate_classifier(model)
    return model


def multilabel_event_accuracy(runs, model, onset_s: int = 30, stride: int = STRIDE_S,
                              min_since_onset_s: int = MIN_SINCE_ONSET_S) -> dict:
    """단일 장애 이벤트에 대해 대표 label의 다수결이 맞았는지. 복합 장애 정확도가 아니다."""
    from app.pipelines import events
    if resolved_type_is_multi(model) is False:
        raise ClassifierConfigError("multilabel_event_accuracy는 multilabel 모델에만 쓴다")
    res = {c: {"events": 0, "correct": 0} for c in FAULT_CLASSES}
    names = list(telemetry.CLASSES)
    for run in runs:
        X, y, meta = windows(run, model["residual"], stride=stride, use_current=bool(model.get("use_current")),
                             window_s=int(model["window_s"]), min_since_onset_s=min_since_onset_s)
        if not len(X):
            continue
        pred = np.array([names.index(lab) for lab in decode_probs(model, mlp_forward(model, X))["label"]], dtype=int)
        for ev in events.fault_events(run):
            sel = [j for j, (_, e, k) in enumerate(meta)
                   if k == ev["cell"] and ev["start"] + onset_s <= e <= ev["end"]]
            if not sel:
                continue
            name = telemetry.CLASSES[ev["cls"]]
            if name not in res:
                continue
            res[name]["events"] += 1
            vote = np.bincount(pred[sel], minlength=len(telemetry.CLASSES)).argmax()
            res[name]["correct"] += int(vote == ev["cls"])
    return {k: {**v, "accuracy": round(v["correct"] / v["events"], 3) if v["events"] else None,
                "scope": "single_fault_event_representative_label"} for k, v in res.items()}


def resolved_type_is_multi(model: dict) -> bool:
    return model.get("classifier_type") == CLASSIFIER_MULTI


def event_accuracy(runs, model, onset_s: int = 30, stride: int = STRIDE_S, min_since_onset_s: int = MIN_SINCE_ONSET_S) -> dict:
    """고장 이벤트마다 시작 onset_s초 뒤부터의 창 예측 다수결이 맞았는지. 단일 레이블 모델용."""
    if resolved_type_is_multi(model):
        raise ClassifierConfigError(
            "event_accuracy는 단일 레이블(softmax) 모델용이다. 멀티레이블은 multilabel_event_accuracy를 쓴다"
        )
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
    description = "엣지 OTA 적용 후 자체 확인용. 처음부터 순서대로 update()에 넣고, expected가 있는 줄의 확률을 비교한다"
    if model.get("classifier_type") == CLASSIFIER_MULTI:
        description += " 이 모델의 probs는 softmax가 아니라 classes 순서의 독립 확률이다."
    return {"description": description, "reference": "app/edge_ref/classifier.py", "tolerance": 1e-6, "steps": steps}


def _finish_multilabel(by, data, labelled, residual_model, use_current, window_s, seed, log, class_weight,
                       event_onset_s, stride_s, min_since_onset_s) -> dict:
    """같은 창으로 sigmoid 머리를 학습한다. val_macro_f1은 게이트와 섞이지 않게 넣지 않는다."""
    (Xtr, ytr, _), (Xva, yva, _) = data["train"], data["val"]
    weights = fit_mlp_multilabel(Xtr, ytr, Xva, yva, seed=seed, log=log, class_weight=class_weight)
    model = assemble_multilabel_model(weights, residual_model, use_current=use_current, window_s=window_s)

    measured_multi = np.asarray(data["train"][1]).ndim == 2    # 실측 복합 고장 라벨(label_multi)로 학습했는지

    def evaluate(split):
        X, y, _ = data[split]
        if not len(X):
            return None
        return multilabel_scores(as_multihot(y), mlp_forward(model, X), model["thresholds"], measured_multi)

    val, test = evaluate("val"), evaluate("test")
    vec_run = next((r for r in by["test"] + by["val"] + by["train"] if r["label"].any()), labelled[0])
    reason = ("학습·평가 라벨은 실측 복합 고장 데이터셋의 셀별 multi-hot(label_multi)이다. 라벨은 명령한 주입이다."
              if measured_multi else
              "학습 라벨은 셀·시점당 정수 하나(정상/esr/leak/heat)이다. "
              "한 셀의 ESR+LEAK 같은 복합 장애 정답이 스키마에 없다. "
              "아래 점수는 그 정수 라벨을 고장별 비트로 펼친 단일 장애 점수다.")
    return {
        "model": model,
        "metrics": {
            "classifier_type": CLASSIFIER_MULTI,
            "multi_fault_measured": measured_multi,
            "multi_fault_reason": reason,
            "label_cooccurrence": label_cooccurrence(labelled),
            "single_fault_val": val,
            "single_fault_test": test,
            "single_fault_test_events": multilabel_event_accuracy(
                by["test"], model, onset_s=event_onset_s, stride=stride_s, min_since_onset_s=min_since_onset_s),
            "thresholds": model["thresholds"],
            "window": {"window_s": window_s, "stride_s": stride_s, "min_since_onset_s": min_since_onset_s,
                       "class_weight": class_weight, "head": CLASSIFIER_MULTI},
            "windows": {s: window_counts(d[1]) for s, d in data.items()},
            "train_info": weights["train_info"],
            "gate_metric": {
                "omitted": "val_macro_f1",
                "reason": (
                    "기존 게이트의 val_macro_f1은 4클래스 softmax 창 점수다. "
                    "멀티레이블 단일 장애 F1과 숫자를 비교하지 않도록 그 키를 넣지 않는다. "
                    "auto_promote는 지표가 없어 승격하지 않는다."
                ),
            },
        },
        "input_spec": {
            "cells": 4, "sample_period_s": 1.0, "window_s": window_s, "record": "normalized_sample_v1",
            "features": FEATURES, "classes": list(FAULT_CLASSES), "classifier_type": CLASSIFIER_MULTI,
            "output_activation": "sigmoid", "representative_label": "normal", "labels_field": "labels",
            "probs_layout": "independent_faults",
        },
        "data_range": {
            "runs": len(labelled),
            "sources": sorted({r["source"] for r in labelled}),
            "label_scheme": "multi_hot_per_cell_time" if measured_multi else "one_integer_class_per_cell_time",
            "multi_fault_labels_present": measured_multi,
        },
        "extra_files": {"test_vectors.json": test_vectors(model, vec_run)},
    }


def train_on(runs: list[dict], residual_model: dict | None = None, use_current: bool = False, seed: int = 0,
             log=None, window_s: int = WINDOW_S, stride_s: int = STRIDE_S, min_since_onset_s: int = MIN_SINCE_ONSET_S,
             event_onset_s: int = 30, class_weight: str = "balanced", head: str = "single_label") -> dict:
    if head not in ("single_label", CLASSIFIER_MULTI):
        raise ValueError(
            f"classifier head {head!r}는 지원하지 않음. single_label(기존 softmax) 또는 multilabel"
        )
    labelled = [r for r in runs if r["label"] is not None]
    if not any(r["label"].any() for r in labelled):
        raise ValueError("고장 라벨이 있는 run이 없음 (합성 데이터 또는 리그 고장 주입 세션 필요)")
    by = {s: [r for r in labelled if r["split"] == s] for s in ("train", "val", "test")}
    if residual_model is None or residual_model.get("pack_normalized"):
        # ③ 안의 z 계산용 ②는 팩 보정 없이 쓴다 (엣지 FaultClassifier가 보정값 없이 돌기 때문에 학습과 맞춘다)
        normal = lambda rs: [r for r in rs if not r["label"].any()]   # noqa: E731
        residual_model = residual_pipeline.fit(normal(by["train"]), normal(by["val"]), use_current)
    win = {"window_s": window_s, "stride": stride_s, "min_since_onset_s": min_since_onset_s}
    multi = head == CLASSIFIER_MULTI and bool(labelled) and all(r.get("label_multi") is not None for r in labelled)
    data = {s: _dataset(rs, residual_model, use_current, multi=multi, **win) for s, rs in by.items()}
    (Xtr, ytr, _), (Xva, yva, _) = data["train"], data["val"]
    if len(Xtr) == 0:
        raise ValueError("학습 창이 없음")
    if head == CLASSIFIER_MULTI:
        return _finish_multilabel(by, data, labelled, residual_model, use_current, window_s, seed, log,
                                  class_weight, event_onset_s, stride_s, min_since_onset_s)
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
    head = params.get("classifier_head") or "single_label"
    return train_on(runs, use_current=bool(params.get("use_current") or False), head=head)
