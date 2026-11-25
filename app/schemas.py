"""요청·응답 형식. API Gateway·엣지·웹 담당과의 약속이고, /docs에 그대로 문서화된다."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ModelName = Literal["residual", "classifier", "degradation", "rul", "anomaly", "load_esr"]
Stage = Literal["draft", "production", "archived"]


class GateDecision(BaseModel):
    candidate: str
    production: str | None = Field(None, description="비교 대상이었던 운영 버전")
    metric: str | None = None
    candidate_score: float | None = None
    production_score: float | None = None
    passed: bool
    reasons: list[str] = Field([], description="탈락 이유. 통과면 빈 목록")
    evaluated_at: str
    forced: bool = Field(False, description="게이트 탈락인데 사람이 강제로 승격했는지")
    note: str | None = Field(None, description="참고 사항. 학습 데이터 종류가 운영 버전과 달라 비교를 건너뛴 경우 등")


class Manifest(BaseModel):
    name: str
    version: str
    stage: Stage = "draft"
    sha256: str = Field(description="model.json의 SHA-256")
    size_bytes: int
    created_at: str
    promoted_at: str | None = None
    metrics: dict = {}
    input_spec: dict = Field({}, description="채널 순서, 샘플링 주기 등. 엣지 코드와 반드시 같아야 한다")
    data_range: dict = Field({}, description="어떤 데이터로 학습했는지 (팩, 기간, 샘플 수, 출처)")
    files: dict[str, str] = Field({}, description="패키지에 들어가는 파일별 SHA-256. 엣지가 OTA 적용 전에 검증한다")
    gate: GateDecision | None = None
    gateway: dict | None = Field(None, description="운영 승격 때 Gateway OTA에 등록·배포 지정한 결과 (엣지 모델만)")


class ModelList(BaseModel):
    models: list[Manifest]


class TrainRequest(BaseModel):
    pack_id: str = Field("pack-01", description="학습 데이터를 가져올 팩")
    start: datetime | None = Field(None, description="학습 구간 시작. 비우면 데이터 소스 기본값")
    end: datetime | None = None
    auto_promote: bool = Field(False, description="학습이 끝나면 게이트를 거쳐 통과 시 바로 운영으로 승격")
    dataset: Literal["ren", "synthetic"] | None = Field(
        None, description="⑤ 잔여 수명 학습 데이터. ren(기본, Ren SCs) / synthetic(코드 확인용 가짜 곡선)")
    use_current: bool | None = Field(
        None, description="② ③에서 팩 전류(INA219)를 입력으로 쓸지. 기본 false (INA219 미확보)")
    pack_normalized: bool | None = Field(
        None, description="② 팩 보정 모델로 학습할지. 리그마다 POST /packs/{pack_id}/calibrate로 구한 보정값과 함께 쓴다")
    classifier_head: Literal["single_label", "multilabel"] | None = Field(
        None,
        description="③ 고장 분류기만 사용. 비우면 single_label(기존 softmax 4클래스, argmax). "
                    "multilabel은 ESR/LEAK/HEAT 독립 sigmoid. 복합 장애 실측 성능은 검증되지 않았고, "
                    "val_macro_f1을 넣지 않아 기존 게이트로는 승격되지 않는다")


class TrainJob(BaseModel):
    job_id: str
    model: str
    status: Literal["queued", "running", "succeeded", "failed"]
    trigger: str = Field("manual", description="manual(사람) / scheduler(자동 재학습)")
    created_at: str
    finished_at: str | None = None
    version: str | None = Field(None, description="학습이 끝나 등록된 모델 버전")
    promoted: bool | None = Field(None, description="auto_promote일 때 승격됐는지")
    gate: GateDecision | None = None
    error: str | None = None


class FeedbackIn(BaseModel):
    pack_id: str
    cell: int = Field(ge=1, le=4, description="셀 번호 1~4 (텔레메트리와 같음)")
    ts: float = Field(description="판정 시각 (epoch 초)")
    predicted: str
    corrected: str = Field(description="사람이 확인한 실제 상태")
    note: str = ""


class EdgeVersionReport(BaseModel):
    pack_id: str
    model: str
    version: str
    status: Literal["applied", "rolled_back", "failed"] = Field(
        description="applied: 적용 성공 / failed: 검증 실패로 적용 안 함 / rolled_back: 되돌림 (version은 되돌린 뒤의 버전)")
    ts: float
    detail: str = Field("", description="실패·롤백 이유 (체크섬 불일치, 테스트 벡터 불일치 등)")


class RulRequest(BaseModel):
    """한 셀의 열화 이력. 보통 ④ 열화 추세 결과를 그대로 넣는다."""
    cycle: list[float] = Field(description="사이클 번호 (오름차순)")
    capacitance_f: list[float] = Field(description="사이클별 정전용량 (F)")
    esr_ohm: list[float] = Field(description="사이클별 내부저항 (Ω)")
    pack_id: str = Field("pack-01", min_length=1, description="이력의 팩 ID. 결과에 그대로 적는다")
    cell: int = Field(ge=1, le=4, description="이력의 셀 번호 (1부터 4). 결과에 그대로 적는다 (대시보드가 셀별로 보여 줌)")
    device_id: str | None = Field(None, description="결과를 Gateway에 저장할 장비 ID. 비우면 DEVICE_ID 설정")


_DEVICE = "결과를 Gateway에 저장할 장비 ID. 비우면 데이터의 장비 ID, 그것도 없으면 DEVICE_ID 설정"


class CellQuery(BaseModel):
    pack_id: str = "pack-01"
    cell: int = Field(1, ge=1, le=4, description="셀 번호 1~4")
    start: datetime | None = None
    end: datetime | None = None
    device_id: str | None = Field(None, description=_DEVICE)


class PackQuery(BaseModel):
    pack_id: str = "pack-01"
    start: datetime | None = None
    end: datetime | None = None
    device_id: str | None = Field(None, description=_DEVICE)
