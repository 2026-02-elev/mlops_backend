"""엣지가 ③ 고장 분류기를 실행하는 방식의 기준 구현. numpy만 쓴다.

최근 창에서 셀마다 특징 17개를 뽑아 작은 신경망(MLP)에 넣는다.
특징은 모두 "그 셀 - 다른 셀" 기준이라 셀 1~4가 같은 가중치를 쓴다.
z(잔차)는 분류기 패키지에 들어 있는 ② 계수로 직접 계산한다. 그래서 ② 버전이 바뀌어도 ③은 그대로 동작한다.

분류 머리는 모델 파일의 classifier_type으로 갈린다.
  없음 / single_label / softmax   기존 모델. softmax 뒤 argmax로 셀마다 클래스 하나
  multilabel                      ESR·LEAK·HEAT 독립 sigmoid. 한 셀에 고장이 여러 개일 수 있다
메타데이터가 없거나 서로 모순이면 값을 추측하지 않고 ClassifierConfigError를 낸다.
classifier_type 키가 없는 기존 파일은 softmax로 동작한다.

반환은 기존 probs, label을 그대로 두고 labels를 더한다.
  label    셀마다 대표 클래스 하나. 복합 장애의 요약이라 전체를 담지 못한다
  labels   셀마다 탐지된 고장 전부. 고장이 없으면 빈 목록. normal은 다른 고장과 같이 나가지 않는다
멀티레이블 모델의 probs는 4클래스 softmax가 아니다. classifier_type과 probs_layout으로 구분한다.

대표 label은 탐지된 고장 중 확률이 가장 큰 것이다. 확률이 같으면 REPRESENTATIVE_PRIORITY의 앞쪽을 고른다.
이 순서는 softmax argmax가 동률일 때 앞쪽 클래스를 고르는 것과 맞추기 위한 고정 규칙이다.
심각도 순위가 아니고, 복합 장애 데이터로 검증한 규칙도 아니다. ① 보호나 ② 위험 판단에 쓰지 않는다.

ADR-006: 분류 결과는 진단 정보다. ②의 위험 판단을 취소하거나 ① 보호를 우회하거나
릴레이·MOSFET·안전 임계값을 바꾸지 않는다.
"""
from collections import deque

import numpy as np

from app.edge_ref.residual import ResidualScorer

FEATURES = [
    "z_mean", "z_std", "z_min", "z_max",                 # ② 잔차의 창 통계
    "rest_slope_mv_s", "has_rest",                       # 휴지 중 (셀 - 다른 셀) 전압 기울기: 누설
    "load_offset_mv", "has_load",                        # 전류가 흐를 때와 쉴 때의 (셀 - 다른 셀) 차이: 내부저항
    "max_jump_mv",                                       # (셀 - 다른 셀)이 한 번에 바뀐 최대 크기: 내부저항 삽입·전환
    "temp_dev_c", "temp_valid", "temp_rise_c",           # 다른 셀 대비 온도, 창 안 상승: 과열
    "frac_charge", "frac_discharge",                     # 운전 상태 비율
    "v_mean",                                            # 셀 전압 수준 (누설 기울기는 전압에 비례)
    "abs_current_a", "current_valid",                    # 팩 전류 (없으면 0)
]

CLASSIFIER_SINGLE = "single_label"
CLASSIFIER_MULTI = "multilabel"
NORMAL_LABEL = "normal"
FAULT_CLASSES = ("esr", "leak", "heat")
# 탐지된 고장끼리 확률이 정확히 같을 때만 사용한다. 앞쪽 클래스가 이긴다.
REPRESENTATIVE_PRIORITY = FAULT_CLASSES
_SINGLE_TYPES = (None, CLASSIFIER_SINGLE, "softmax")
_DIAGNOSTIC_KEYS = ("probs", "label", "labels", "classifier_type", "probs_layout", "is_multi_fault")


class ClassifierConfigError(ValueError):
    """모델 메타데이터가 빠졌거나 서로 맞지 않는다. 추론 방식을 추측하지 않는다."""


def resolved_type(model: dict) -> str:
    """classifier_type을 해석한다. 키가 없으면 기존 단일 레이블이다."""
    if not isinstance(model, dict):
        raise ClassifierConfigError("모델은 dict여야 함")
    raw = model.get("classifier_type", None)
    if raw in _SINGLE_TYPES:
        return CLASSIFIER_SINGLE
    if raw == CLASSIFIER_MULTI:
        return CLASSIFIER_MULTI
    raise ClassifierConfigError(
        f"지원하지 않는 classifier_type {raw!r}. "
        "없거나 'single_label'/'softmax'(기존 softmax) 또는 'multilabel'(독립 sigmoid)만 가능"
    )


def _class_names(model: dict) -> list[str]:
    classes = model.get("classes")
    if not isinstance(classes, (list, tuple)) or not classes:
        raise ClassifierConfigError("classes는 비어 있지 않은 문자열 목록이어야 함")
    names = []
    for c in classes:
        if not isinstance(c, str) or not c.strip():
            raise ClassifierConfigError(f"classes 항목이 문자열이 아님: {c!r}")
        names.append(c.strip())
    if len(set(names)) != len(names):
        raise ClassifierConfigError(f"classes에 중복이 있음: {names}")
    return names


def _check_layers(model: dict, n_out: int) -> None:
    layers = model.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ClassifierConfigError("layers는 비어 있지 않은 목록이어야 함")
    try:
        mean = np.asarray(model["norm_mean"], dtype=float)
        std = np.asarray(model["norm_std"], dtype=float)
    except KeyError as e:
        raise ClassifierConfigError(f"정규화 값이 없음: {e.args[0]}") from e
    if mean.ndim != 1 or std.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ClassifierConfigError("norm_mean과 norm_std는 유한한 값으로 된 같은 길이의 1차원이어야 함")
    prev = int(mean.shape[0])
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict) or "W" not in layer or "b" not in layer:
            raise ClassifierConfigError(f"layers[{i}]에 W와 b가 필요함")
        w = np.asarray(layer["W"], dtype=float)
        b = np.asarray(layer["b"], dtype=float)
        if w.ndim != 2 or w.shape[0] != prev or not np.isfinite(w).all():
            raise ClassifierConfigError(f"layers[{i}].W 모양 {tuple(w.shape)}가 입력 {prev}와 맞지 않음")
        if b.shape != (w.shape[1],) or not np.isfinite(b).all():
            raise ClassifierConfigError(f"layers[{i}].b 모양이 출력 {w.shape[1]}과 맞지 않음")
        prev = int(w.shape[1])
    if prev != n_out:
        raise ClassifierConfigError(f"마지막 층 출력 {prev}개가 classes {n_out}개와 다름")


def _check_priority(model: dict) -> None:
    raw = model.get("representative_priority")
    if raw is None:
        return
    if not isinstance(raw, (list, tuple)):
        raise ClassifierConfigError("representative_priority는 문자열 목록이어야 함")
    got = [str(x).strip().lower() for x in raw]
    if tuple(got) != REPRESENTATIVE_PRIORITY:
        raise ClassifierConfigError(
            "representative_priority가 이 버전의 고정 순서 "
            f"{list(REPRESENTATIVE_PRIORITY)}와 다름: {got}"
        )


def _activation(model: dict):
    return model.get("output_activation", None)


def fault_names(model: dict) -> list[str]:
    """멀티레이블 출력 이름. 파일에 ESR처럼 적어도 반환은 기존 라벨 문자열(esr)로 맞춘다."""
    names = []
    for c in _class_names(model):
        key = c.lower()
        if key not in FAULT_CLASSES:
            raise ClassifierConfigError(
                f"multilabel classes는 {list(FAULT_CLASSES)}만 가능하고 normal은 넣을 수 없음: {c!r}"
            )
        names.append(key)
    if len(set(names)) != len(names):
        raise ClassifierConfigError(f"multilabel classes가 대소문자만 다른 중복임: {names}")
    return names


def fault_thresholds(model: dict, names: list[str]) -> list[float]:
    """클래스마다 파일에 적힌 임계값. 빠진 값은 0.5로 채우지 않는다."""
    raw = model.get("thresholds", None)
    if not isinstance(raw, dict):
        raise ClassifierConfigError("multilabel 모델에 thresholds 객체가 필요함. 기본값으로 채우지 않음")
    folded: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ClassifierConfigError(f"thresholds 키가 문자열이 아님: {key!r}")
        name = key.strip().lower()
        if name in folded:
            raise ClassifierConfigError(f"thresholds 키가 중복됨: {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ClassifierConfigError(f"thresholds[{key}]는 (0, 1]의 실수여야 함: {value!r}")
        number = float(value)
        if not 0.0 < number <= 1.0:
            raise ClassifierConfigError(f"thresholds[{key}]는 (0, 1]의 실수여야 함: {value!r}")
        folded[name] = number
    if set(folded) != set(names):
        raise ClassifierConfigError(f"thresholds 키 {sorted(folded)}가 classes {names}와 다름")
    return [folded[name] for name in names]


def validate_classifier(model: dict) -> str:
    """추론에 쓰기 전에 머리 종류·활성화·출력 차원·임계값을 확인한다."""
    if model.get("type", "mlp_classifier") != "mlp_classifier":
        raise ClassifierConfigError(
            f"classifier 추론은 type 'mlp_classifier'만 지원함 (지금 값: {model.get('type')!r})"
        )
    kind = resolved_type(model)
    _check_priority(model)
    activation = _activation(model)
    if kind == CLASSIFIER_SINGLE:
        if activation not in (None, "softmax"):
            raise ClassifierConfigError(
                f"single_label 모델의 output_activation은 'softmax'이거나 없어야 함 (지금 값: {activation!r})"
            )
        if "thresholds" in model:
            raise ClassifierConfigError("single_label 모델에 thresholds가 있으면 안 됨. softmax는 argmax를 쓴다")
        _check_layers(model, len(_class_names(model)))
        return kind
    if activation != "sigmoid":
        detail = "키가 없음" if activation is None else repr(activation)
        raise ClassifierConfigError(f"multilabel 모델은 output_activation이 'sigmoid'여야 함 ({detail})")
    names = fault_names(model)
    fault_thresholds(model, names)
    _check_layers(model, len(names))
    return kind


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """BCEWithLogitsLoss로 학습한 로짓의 독립 확률. 큰 값에서도 넘치지 않게 부호를 나눠 계산한다."""
    z = np.asarray(logits, dtype=float)
    out = np.empty(z.shape, dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
    return out


def mlp_logits(model: dict, x: np.ndarray) -> np.ndarray:
    """정규화 → 은닉층(ReLU) → 로짓. 활성화는 mlp_forward가 붙인다."""
    h = (x - np.asarray(model["norm_mean"])) / np.asarray(model["norm_std"])
    layers = model["layers"]
    for k, layer in enumerate(layers):
        h = h @ np.asarray(layer["W"]) + np.asarray(layer["b"])
        if k < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h


def mlp_forward(model: dict, x: np.ndarray) -> np.ndarray:
    """단일 레이블은 softmax (N, 클래스). 멀티레이블은 sigmoid (N, 고장). x는 (N, F)."""
    kind = resolved_type(model)
    h = mlp_logits(model, x)
    if kind == CLASSIFIER_MULTI:
        if _activation(model) != "sigmoid":
            raise ClassifierConfigError("multilabel 모델은 output_activation이 'sigmoid'여야 함")
        return _sigmoid(h)
    if _activation(model) not in (None, "softmax"):
        raise ClassifierConfigError(
            f"single_label 모델의 output_activation은 'softmax'이거나 없어야 함 (지금 값: {_activation(model)!r})"
        )
    h = h - h.max(axis=1, keepdims=True)
    e = np.exp(h)
    return e / e.sum(axis=1, keepdims=True)


def _representative(detected: list[str], probs_row: np.ndarray, names: list[str]) -> str:
    if not detected:
        return NORMAL_LABEL
    if len(detected) == 1:
        return detected[0]
    index = {name: i for i, name in enumerate(names)}
    rank = {name: i for i, name in enumerate(REPRESENTATIVE_PRIORITY)}

    def key(name: str):
        return (-float(probs_row[index[name]]), rank.get(name, len(rank)))

    return min(detected, key=key)


def decode_probs(model: dict, probs: np.ndarray) -> dict:
    """확률표 → 기존 label과 셀별 labels. probs는 복사하지 않는다.

    층 가중치 검사는 FaultClassifier가 만들 때 한 번 한다. 여기 다시 하지 않는다.
    """
    kind = resolved_type(model)
    _check_priority(model)
    table = np.asarray(probs, dtype=float)
    if table.ndim != 2:
        raise ClassifierConfigError(f"probs는 (셀, 클래스) 2차원이어야 함 (지금 ndim {table.ndim})")
    if kind == CLASSIFIER_SINGLE:
        if _activation(model) not in (None, "softmax"):
            raise ClassifierConfigError(
                f"single_label 모델의 output_activation은 'softmax'이거나 없어야 함 (지금 값: {_activation(model)!r})"
            )
        if "thresholds" in model:
            raise ClassifierConfigError("single_label 모델에 thresholds가 있으면 안 됨. softmax는 argmax를 쓴다")
        names = _class_names(model)
        if table.shape[1] != len(names):
            raise ClassifierConfigError(
                f"softmax 확률의 클래스 차원 {table.shape[1]}이 classes {len(names)}개와 다름"
            )
        label = [names[int(j)] for j in table.argmax(axis=1)]
        labels = [[] if name.lower() == NORMAL_LABEL else [name] for name in label]
        return {
            "probs": probs,
            "label": label,
            "labels": labels,
            "classifier_type": CLASSIFIER_SINGLE,
            "probs_layout": "softmax_classes",
            "is_multi_fault": [len(row) >= 2 for row in labels],
        }
    if _activation(model) != "sigmoid":
        raise ClassifierConfigError("multilabel 모델은 output_activation이 'sigmoid'여야 함")
    names = fault_names(model)
    if table.shape[1] != len(names):
        raise ClassifierConfigError(
            f"독립 확률의 차원 {table.shape[1]}이 classes {len(names)}개와 다름"
        )
    if not np.isfinite(table).all():
        raise ClassifierConfigError("multilabel 확률에 유한하지 않은 값이 있음")
    cuts = fault_thresholds(model, names)
    labels = []
    label = []
    for row in table:
        detected = [name for name, p, cut in zip(names, row, cuts) if float(p) >= cut]
        labels.append(detected)
        label.append(_representative(detected, row, names))
    return {
        "probs": probs,
        "fault_probs": probs,
        "label": label,
        "labels": labels,
        "classifier_type": CLASSIFIER_MULTI,
        "probs_layout": "independent_faults",
        "is_multi_fault": [len(row) >= 2 for row in labels],
        "thresholds": {name: cut for name, cut in zip(names, cuts)},
    }


def _relative(x: np.ndarray) -> np.ndarray:
    """(T,4) → 각 셀에서 다른 셀 평균을 뺀 값. NaN 셀은 평균에서 뺀다."""
    out = np.full_like(x, np.nan)
    for k in range(x.shape[1]):
        others = np.delete(x, k, axis=1)
        with np.errstate(all="ignore"):
            m = np.nanmean(others, axis=1) if np.isfinite(others).any() else np.full(len(x), np.nan)
        out[:, k] = x[:, k] - m
    return out


def _slope(t, y):
    ok = np.isfinite(y)
    if ok.sum() < 10:
        return None
    tt, yy = t[ok] - t[ok].mean(), y[ok]
    den = (tt ** 2).sum()
    return None if den == 0 else float((tt * (yy - yy.mean())).sum() / den)


def window_features(t, v, z, reg, temp, i) -> np.ndarray:
    """창 하나 → (셀 4, 특징 17). t (W,), v (W,4), z (W,4), reg (W,) 0휴지/1충전/2방전, temp (W,4), i (W,)."""
    n = v.shape[1]
    d = _relative(v) * 1000.0
    tdev = _relative(temp)
    rest = reg == 0
    load = reg != 0
    feats = np.zeros((n, len(FEATURES)))
    cur_ok = np.isfinite(i)
    for k in range(n):
        zk = z[:, k]
        dk = d[:, k]
        f = feats[k]
        f[0:4] = [zk.mean(), zk.std(), zk.min(), zk.max()]
        s = _slope(t[rest], dk[rest]) if rest.sum() >= 10 else None
        f[4], f[5] = (s, 1.0) if s is not None else (0.0, 0.0)
        a, b = dk[load & np.isfinite(dk)], dk[rest & np.isfinite(dk)]
        f[6], f[7] = (a.mean() - b.mean(), 1.0) if len(a) >= 3 and len(b) >= 3 else (0.0, 0.0)
        jumps = np.abs(np.diff(dk))
        f[8] = float(np.nanmax(jumps)) if np.isfinite(jumps).any() else 0.0
        tk = tdev[:, k]
        ok = np.isfinite(tk)
        f[9] = float(tk[ok].mean()) if ok.any() else 0.0
        f[10] = float(ok.mean())
        f[11] = float(tk[ok][-1] - tk[ok][0]) if ok.sum() >= 2 else 0.0
        f[12], f[13] = float((reg == 1).mean()), float((reg == 2).mean())
        vk = v[:, k][np.isfinite(v[:, k])]
        f[14] = float(vk.mean()) if len(vk) else 0.0
        f[15] = float(np.abs(i[cur_ok]).mean()) if cur_ok.any() else 0.0
        f[16] = float(cur_ok.mean())
    return feats


class FaultClassifier:
    def __init__(self, model: dict):
        self.model = model
        self.classifier_type = validate_classifier(model)
        self.window = int(model["window_s"])
        self.min_valid = float(model.get("min_valid_frac", 0.5))
        self.classes = list(model["classes"])
        self.use_current = bool(model.get("use_current", False))
        self.residual = ResidualScorer(model["residual"])
        self.buf = deque(maxlen=self.window)

    def update(self, step: dict) -> dict | None:
        """측정 한 줄을 넣는다. 창이 차면 진단 결과를, 아니면 None.

        단일 레이블: {"probs": (4, 클래스) softmax, "label": [셀별 클래스], "labels": [[고장], ...], ...}
        멀티레이블: probs는 classes 순서의 독립 확률이다. fault_probs는 그와 같은 배열이다.
        창이 덜 찼거나 잔차가 유효한 줄이 min_valid_frac보다 적으면 None (결측·공백).
        반환에는 경보 해제, 트립, 릴레이, MOSFET, 임계값 변경이 없다.
        """
        r = self.residual.update(step)
        reg = 1 if step["charge"] else 2 if step["discharge"] else 0
        i = float(step.get("i", np.nan)) if self.use_current else np.nan   # 전류를 안 쓰는 모델은 전류 특징을 0으로
        self.buf.append((float(step["t"]), np.asarray(step["v"], float), r["z"] if r["valid"] else np.full(4, np.nan),
                         reg, np.asarray(step.get("temp", [np.nan] * 4), float), i))
        if len(self.buf) < self.window:
            return None
        t, v, z, reg_a, temp, i = (np.array([b[j] for b in self.buf]) for j in range(6))
        valid = np.isfinite(z).all(axis=1)
        if valid.mean() < self.min_valid:
            return None
        zz = np.where(np.isfinite(z), z, 0.0)
        feats = window_features(t, v, zz, reg_a, temp, i)
        width = int(np.asarray(self.model["norm_mean"]).shape[0])
        if feats.shape[1] != width:
            raise ClassifierConfigError(
                f"특징 {feats.shape[1]}개가 모델 입력 {width}개와 다름"
            )
        probs = mlp_forward(self.model, feats)
        out = decode_probs(self.model, probs)
        unknown = set(out) - set(_DIAGNOSTIC_KEYS) - {"fault_probs", "thresholds"}
        if unknown:
            raise ClassifierConfigError(f"진단 결과에 알 수 없는 키가 있음: {sorted(unknown)}")
        return out
