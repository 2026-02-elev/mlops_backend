"""CellGuard MLOps 서비스.

라우터 하나가 일 하나를 맡는다. 새 기능은 routers/에 파일을 추가하고 아래에서 연결한다.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import VERSION
from app.core import jobs, scheduler, server_ai
from app.routers import edge, feedback, health, models, ops, packs, predict, train


@asynccontextmanager
async def lifespan(_app: FastAPI):
    jobs.mark_interrupted()   # 지난번에 끝나지 못한 학습 작업 정리
    scheduler.start()         # RETRAIN_INTERVAL_MIN > 0일 때만 자동 재학습 시작
    server_ai.start()         # PREDICT_INTERVAL_MIN > 0일 때만 서버 AI(④⑤⑥) 주기 실행 시작
    ops.warm_cache()          # 모니터링 결과를 뒤에서 미리 계산 (gateway 모드)
    yield
    scheduler.stop()
    server_ai.stop()


app = FastAPI(
    title="CellGuard MLOps",
    version=VERSION,
    description="학습, 모델 저장소, 배포 게이트, OTA 패키지, 서버 AI, 모니터링. 운영에서는 API Gateway를 통해서만 호출된다.",
    lifespan=lifespan,
)

for module in (health, models, train, predict, feedback, edge, ops, packs):
    app.include_router(module.router)
