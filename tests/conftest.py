import os

# 모니터링 캐시는 운영용. 시험은 매번 새로 계산한다 (캐시 시험만 MONITOR_CACHE_S를 따로 켠다).
os.environ.setdefault("MONITOR_CACHE_S", "0")
