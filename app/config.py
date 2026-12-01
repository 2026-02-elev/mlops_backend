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
    """학습·분석 데이터 출처. gateway(기본, API Gateway export = 운영 실측) / demo(작은 가짜 데이터, 테스트·시연) /
    files(TELEMETRY_DIR의 파일, 오프라인 개발)."""
    return os.environ.get("DATA_SOURCE", "gateway")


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


def gateway_max_samples() -> int:
    """export 한 번에 메모리에 올릴 텔레메트리 행 수 상한 (컨테이너 메모리 400MB 보호). 넘으면 앞쪽(오래된) 행까지만 쓴다.
    0이면 상한 없음."""
    return int(os.environ.get("GATEWAY_MAX_SAMPLES", "30000"))


def device_id() -> str:
    """서버 AI 결과를 Gateway에 저장할 때 쓸 기본 장비 ID (요청이나 데이터에 장비 ID가 없을 때)."""
    return os.environ.get("DEVICE_ID", "")


def retrain_interval_min() -> float:
    """자동 재학습을 확인하는 주기(분). 0이면 자동 재학습을 끈다."""
    return float(os.environ.get("RETRAIN_INTERVAL_MIN", "0"))


def retrain_window_hours() -> float:
    """DATA_SOURCE=gateway에서 자동 재학습(스케줄러)이 읽을 최근 기간(시간). 큰 학습은 GPU PC에서 하고 가져온다."""
    return float(os.environ.get("RETRAIN_WINDOW_HOURS", "24"))


def predict_interval_min() -> float:
    """서버 AI(④ 열화 → ⑤ 잔여 수명, ⑥ 의심 구간) 주기 실행 간격(분). 0이면 끈다."""
    return float(os.environ.get("PREDICT_INTERVAL_MIN", "60"))


def predict_window_hours() -> float:
    """주기 실행 한 번에 분석할 최근 기간(시간). 주기보다 조금 길게 잡아 구간이 경계에서 잘리지 않게 한다."""
    return float(os.environ.get("PREDICT_WINDOW_HOURS", "2"))


def predict_start_delay_s() -> float:
    """컨테이너 시작 뒤 첫 주기 실행까지 기다릴 시간(초)."""
    return float(os.environ.get("PREDICT_START_DELAY_S", "120"))


def monitor_window_hours() -> float:
    """GET /monitoring/residual이 기간 없이 불렸을 때 읽을 최근 기간(시간). DATA_SOURCE=gateway일 때만 쓴다."""
    return float(os.environ.get("MONITOR_WINDOW_HOURS", "3"))


def feedback_retrain_threshold() -> int:
    """마지막 학습 이후 라벨 정정이 이만큼 쌓이면 재학습한다. 0이면 이 조건을 끈다."""
    return int(os.environ.get("FEEDBACK_RETRAIN_THRESHOLD", "20"))
