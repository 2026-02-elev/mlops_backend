"""엣지가 부하 측정으로 내부저항(ESR) 증가를 판정하는 기준 구현. numpy만 쓴다.

내부저항은 전류가 흐를 때만 전압 강하로 보인다. 1초 텔레메트리(대부분 휴지)에서는 거의 안 보이므로
Nano가 짧게 부하를 걸고 잰 셀 전압(CGP)과 바로 전 휴지 전압(CGT)을 비교한다.

    강하 drop_k = 휴지 전압 - 부하 중 전압 [mV]
    상대 강하 rel_k = drop_k - 다른 셀 drop 평균         (직렬이라 같은 전류 → 정상이면 셀끼리 비슷)
    z_k = (rel_k - 정상 평균_k) / 정상 표준편차_k       (셀마다 원래 다른 몫은 정상 평균이 흡수)
    z_k > 임계값이면 그 셀 내부저항 증가 의심

전압 교정값(CAL_NOMINAL)과 셀 간 고정 차이는 "휴지 - 부하" 차분과 정상 평균으로 상쇄된다.
"""
import numpy as np


def relative_drop_mv(v_rest, v_load) -> np.ndarray:
    drop = (np.asarray(v_rest, float) - np.asarray(v_load, float)) * 1000.0
    n = len(drop)
    return np.array([drop[k] - np.delete(drop, k).mean() for k in range(n)])


class LoadEsrCheck:
    def __init__(self, model: dict):
        self.mean = np.asarray(model["rel_drop_mean_mv"], float)
        self.std = np.asarray(model["rel_drop_std_mv"], float)
        self.threshold = float(model["threshold"])

    def check(self, v_rest, v_load) -> dict:
        """부하 측정 한 번 → {"z": (4,), "alarm": (4,), "cell": 의심 셀 1~4 또는 None, "valid": bool}."""
        vr, vl = np.asarray(v_rest, float), np.asarray(v_load, float)
        if not (np.isfinite(vr).all() and np.isfinite(vl).all()):
            return {"z": np.full(4, np.nan), "alarm": np.zeros(4, bool), "cell": None, "valid": False}
        z = (relative_drop_mv(vr, vl) - self.mean) / self.std
        alarm = z > self.threshold
        return {"z": z, "alarm": alarm, "cell": int(np.argmax(z)) + 1 if alarm.any() else None, "valid": True}
