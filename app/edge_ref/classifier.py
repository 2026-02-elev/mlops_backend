"""엣지가 ③ 고장 분류기를 실행하는 방식의 기준 구현. numpy만 쓴다.

최근 60초 창에서 셀마다 특징 17개를 뽑아 작은 신경망(MLP)에 넣고 4개 클래스 확률을 낸다.
    정상 / 내부저항 증가 / 누설 / 과열
특징은 모두 "그 셀 - 다른 셀" 기준이라 셀 1~4가 같은 가중치를 쓴다.
z(잔차)는 분류기 패키지에 들어 있는 ② 계수로 직접 계산한다. 그래서 ② 버전이 바뀌어도 ③은 그대로 동작한다.

ADR-006: 분류 결과는 진단 정보다. ②의 위험 판단을 취소하거나 ① 보호를 우회하는 데 쓰지 않는다.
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


def mlp_forward(model: dict, x: np.ndarray) -> np.ndarray:
    """정규화 → 은닉층(ReLU) → softmax. x (N, F) → 확률 (N, 클래스)."""
    h = (x - np.asarray(model["norm_mean"])) / np.asarray(model["norm_std"])
    layers = model["layers"]
    for k, layer in enumerate(layers):
        h = h @ np.asarray(layer["W"]) + np.asarray(layer["b"])
        if k < len(layers) - 1:
            h = np.maximum(h, 0.0)
    h = h - h.max(axis=1, keepdims=True)
    e = np.exp(h)
    return e / e.sum(axis=1, keepdims=True)


class FaultClassifier:
    def __init__(self, model: dict):
        self.model = model
        self.window = int(model["window_s"])
        self.min_valid = float(model.get("min_valid_frac", 0.5))
        self.classes = model["classes"]
        self.use_current = bool(model.get("use_current", False))
        self.residual = ResidualScorer(model["residual"])
        self.buf = deque(maxlen=self.window)

    def update(self, step: dict) -> dict | None:
        """측정 한 줄을 넣는다. 창이 차면 {"probs": (4,클래스), "label": [셀별 클래스 이름]}을, 아니면 None."""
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
        probs = mlp_forward(self.model, window_features(t, v, zz, reg_a, temp, i))
        return {"probs": probs, "label": [self.classes[j] for j in probs.argmax(axis=1)]}
