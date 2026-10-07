from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.core import jobs
from app.pipelines import PIPELINES
from app.schemas import ModelName, TrainJob, TrainRequest

router = APIRouter(prefix="/train", tags=["학습"])


@router.post("/{model}", response_model=TrainJob, status_code=202,
             responses={501: {"description": "아직 학습 파이프라인이 없는 모델"}})
def start_training(model: ModelName, background: BackgroundTasks, req: TrainRequest | None = None):
    """학습을 시작하고 작업 ID를 바로 돌려준다. 진행 상황은 GET /train/jobs/{job_id}로 확인한다."""
    if model not in PIPELINES:
        raise HTTPException(501, f"'{model}' 학습 파이프라인은 아직 없음")
    params = (req or TrainRequest()).model_dump(mode="json")
    job = jobs.create(model, params)
    background.add_task(jobs.run, job["job_id"], model, params)
    return job


@router.get("/jobs", response_model=list[TrainJob])
def list_jobs(limit: int = 20):
    """최근 학습 작업 목록 (최신순)."""
    return jobs.list_jobs(limit)


@router.get("/jobs/{job_id}", response_model=TrainJob)
def job_status(job_id: str):
    """학습 작업 하나의 상태. 끝나면 등록된 버전과 게이트 판정이 들어 있다."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"작업 {job_id} 없음")
    return job
