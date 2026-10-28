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
    """학습 데이터 출처. demo(작은 가짜 데이터) / files(TELEMETRY_DIR의 파일) / gateway(예정)."""
    return os.environ.get("DATA_SOURCE", "demo")


def telemetry_dir() -> Path:
    """DATA_SOURCE=files일 때 읽을 normalized_sample_v1 데이터 위치 (합성 생성기 출력, 수집기 outbox)."""
    return Path(os.environ.get("TELEMETRY_DIR", str(data_dir() / "telemetry")))


def gateway_url() -> str:
    """API Gateway 주소. 시계열 DB·DB 조회와 OTA 등록에 쓴다. [미정]"""
    return os.environ.get("GATEWAY_URL", "")


def retrain_interval_min() -> float:
    """자동 재학습을 확인하는 주기(분). 0이면 자동 재학습을 끈다."""
    return float(os.environ.get("RETRAIN_INTERVAL_MIN", "0"))


def feedback_retrain_threshold() -> int:
    """마지막 학습 이후 라벨 정정이 이만큼 쌓이면 재학습한다. 0이면 이 조건을 끈다."""
    return int(os.environ.get("FEEDBACK_RETRAIN_THRESHOLD", "20"))
