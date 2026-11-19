"""환경변수 설정. 컨테이너마다 다른 값은 코드가 아니라 docker-compose.yml에서 넣는다."""
import os
from pathlib import Path

SERVICE = "mlops"
VERSION = "0.6.0"


def model_dir() -> Path:
    """모델 저장소 경로. Docker 볼륨에 연결된다."""
    return Path(os.environ.get("MODEL_DIR", "models"))


def data_dir() -> Path:
    """작업 기록, 피드백, 엣지 버전 보고, 추정 결과를 두는 곳. DB가 정해지기 전 임시 저장소다."""
    return Path(os.environ.get("DATA_DIR", "data"))


def data_source() -> str:
    """학습 데이터 출처. demo(작은 가짜 데이터) / files(TELEMETRY_DIR의 파일) / gateway(API Gateway export)."""
    return os.environ.get("DATA_SOURCE", "demo")


def telemetry_dir() -> Path:
    """DATA_SOURCE=files일 때 읽을 normalized_sample_v1 데이터 위치 (합성 생성기 출력, 수집기 outbox)."""
    return Path(os.environ.get("TELEMETRY_DIR", str(data_dir() / "telemetry")))


def gateway_url() -> str:
    """API Gateway 주소 (Gateway 루트, 뒤에 /api/v1/...을 붙인다).
    같은 Docker 네트워크면 http://gateway:3000. 비어 있으면 Gateway와 주고받지 않는다."""
    return os.environ.get("GATEWAY_URL", "")


def gateway_token() -> str:
    """Gateway 쓰기 API 토큰 (Gateway의 MLOPS_API_TOKEN과 같은 값). 모델 등록·배포 버전 지정·AI 결과 저장에 필요."""
    return os.environ.get("GATEWAY_TOKEN", "")


def gateway_token_header() -> str:
    """토큰을 담을 헤더. 기본은 Gateway 방식인 `Authorization: Bearer <토큰>`."""
    return os.environ.get("GATEWAY_TOKEN_HEADER", "Authorization")


def gateway_page_limit() -> int:
    """/datasets/export 한 번에 받을 행 수 (Gateway 상한 10000)."""
    return int(os.environ.get("GATEWAY_PAGE_LIMIT", "10000"))


def gateway_lookback_days() -> float:
    """기간을 안 주고 Gateway 데이터를 읽을 때 지금부터 며칠 전까지 읽을지."""
    return float(os.environ.get("GATEWAY_LOOKBACK_DAYS", "30"))


def device_id() -> str:
    """서버 AI 결과를 Gateway에 저장할 때 쓸 기본 장비 ID (요청이나 데이터에 장비 ID가 없을 때)."""
    return os.environ.get("DEVICE_ID", "")


def retrain_interval_min() -> float:
    """자동 재학습을 확인하는 주기(분). 0이면 자동 재학습을 끈다."""
    return float(os.environ.get("RETRAIN_INTERVAL_MIN", "0"))


def feedback_retrain_threshold() -> int:
    """마지막 학습 이후 라벨 정정이 이만큼 쌓이면 재학습한다. 0이면 이 조건을 끈다."""
    return int(os.environ.get("FEEDBACK_RETRAIN_THRESHOLD", "20"))
