"""학습 데이터 가져오기.

원래 경로는 MLOps → API Gateway → 시계열 DB다 (아키텍처 명세서 5.2).
Gateway와 DB 제품이 정해지면 load_telemetry() 안만 바꾸면 된다.

지금은 DATA_SOURCE=demo일 때 파이프라인이 끝까지 도는지 확인하는 가짜 데이터를 만든다.
분석이나 모델 비교에는 쓰지 않는다.

반환 형식 (텔레메트리 메시지 5.3과 같은 채널):
    {"ts": (T,), "cell_v": (T,4), "current": (T,), "temp": (T,4),
     "bal": (T,4), "pwm_duty": (T,), "dt": 초, "source": 출처}
"""
import zlib

import numpy as np

from app.config import data_source


def load_telemetry(pack_id: str, start=None, end=None) -> dict:
    src = data_source()
    if src == "demo":
        return _demo(seed=zlib.crc32(pack_id.encode()) % 1000)
    raise NotImplementedError(f"데이터 소스 '{src}'는 아직 연결되지 않았다 (시계열 DB 연동 예정)")


def _demo(seed: int = 0, n: int = 6000, dt: float = 0.1) -> dict:
    """슈퍼커패시터 2.7V 5F 4직렬을 흉내 낸 가짜 데이터 (10Hz, 10분)."""
    rng = np.random.default_rng(seed)
    cap = 5.0 * (1 + rng.normal(0, 0.03, 4))
    esr = 0.05 * (1 + rng.normal(0, 0.1, 4))
    r_leak, r_bal, r_load = 2e4, 47.0, 22.0
    duty = np.repeat(rng.uniform(0.05, 0.4, n // 50 + 1), 50)[:n]   # 5초마다 부하 변경

    v = np.full(4, 2.3) + rng.normal(0, 0.01, 4)
    V, I, bal = np.empty((n, 4)), np.empty(n), np.zeros((n, 4))
    charging = False
    for k in range(n):
        if charging and v.max() >= 2.4:
            charging = False
        if not charging and v.min() <= 1.3:
            charging = True
        i = -0.3 if charging else duty[k] * v.sum() / r_load
        b = charging & (v > v.mean() + 0.02)
        v = v - (i + v / r_leak + b * v / r_bal) / cap * dt
        V[k] = v - i * esr + rng.normal(0, 0.002, 4)
        I[k] = i + rng.normal(0, 0.001)
        bal[k] = b
    return {"ts": np.arange(n) * dt, "cell_v": V, "current": I,
            "temp": 25 + rng.normal(0, 0.05, (n, 4)), "bal": bal,
            "pwm_duty": np.where(I > 0, duty, 0.0), "dt": dt, "source": "demo"}
