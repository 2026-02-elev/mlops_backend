"""엣지가 ② 잔차 모델을 실행하는 방식의 기준 구현. numpy만 쓴다.

엣지 담당은 이 동작과 같은 결과를 내도록 구현하고, OTA 패키지의 test_vectors.json으로 확인한다.
서버의 모니터링도 이 코드를 그대로 써서, 서버와 엣지가 같은 계산을 하도록 맞춘다.

한 시점마다 (셀 4개):
    예상 ΔV = coef · [I, ΔI, V_prev, bal·V_prev, 1]
    z       = (실제 ΔV - 예상 ΔV) / 잔차 표준편차
    ewma    = (1-λ)·ewma + λ·z
    점수    = |ewma| / sqrt(λ / (2-λ))      정상일 때 표준편차가 1이 되도록 맞춘 값
    이상    = 점수 > 임계값
"""
import numpy as np


def expected_dv(coef: np.ndarray, current: float, d_current: float, v_prev: np.ndarray, bal: np.ndarray) -> np.ndarray:
    n = len(v_prev)
    x = np.stack([np.full(n, current), np.full(n, d_current), v_prev, bal * v_prev, np.ones(n)], axis=-1)
    return (x * coef).sum(axis=-1)


class ResidualScorer:
    def __init__(self, model: dict):
        self.coef = np.asarray(model["coef"], dtype=float)
        self.std = np.asarray(model["residual_std_mv"], dtype=float) / 1000.0
        self.lam = float(model["ewma_lambda"])
        self.threshold = float(model["threshold"])
        self.norm = np.sqrt(self.lam / (2 - self.lam))
        self.ewma = np.zeros(len(self.coef))
        self._prev = None

    def update(self, cell_v, current, bal):
        """측정 한 줄(셀 전압, 팩 전류, 밸런싱 상태)을 받아 (예상 ΔV, 점수, 이상 여부)를 셀별로 돌려준다.
        첫 줄은 비교할 직전 값이 없어서 모두 0을 돌려준다."""
        v = np.asarray(cell_v, dtype=float)
        b = np.asarray(bal, dtype=float)
        i = float(current)
        if self._prev is None:
            self._prev = (v, i)
            zeros = np.zeros(len(v))
            return zeros, zeros.copy(), np.zeros(len(v), dtype=bool)
        v_prev, i_prev = self._prev
        dv_hat = expected_dv(self.coef, i, i - i_prev, v_prev, b)
        z = ((v - v_prev) - dv_hat) / self.std
        self.ewma = (1 - self.lam) * self.ewma + self.lam * z
        score = np.abs(self.ewma) / self.norm
        self._prev = (v, i)
        return dv_hat, score, score > self.threshold
