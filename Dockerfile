# 1. 가벼운 파이썬 베이스 이미지
FROM python:3.12-slim

# 2. 컨테이너 안의 작업 폴더
WORKDIR /srv

# 3. 의존성을 먼저 설치한다. 코드만 바뀌면 이 단계는 캐시를 재사용해서 빌드가 빨라진다.
#    ③⑥ 재학습용 PyTorch는 CPU 버전을 설치한다 (서버는 GPU가 없다).
#    개발 이미지(DEV=true)에서만 테스트 도구를 추가로 설치한다
ARG DEV=false
COPY requirements.txt requirements-dev.txt requirements-train.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu \
    && if [ "$DEV" = "true" ]; then pip install --no-cache-dir -r requirements-dev.txt; fi

# 4. 코드 복사
COPY app ./app

# 5. root가 아닌 일반 사용자로 실행 (보안 모범 사례).
#    저장 폴더를 미리 만들고 소유자를 맞춰둔다. 볼륨이 처음 붙을 때 이 권한을 물려받는다
RUN useradd --create-home appuser \
    && mkdir -p /srv/models /srv/data \
    && chown appuser /srv/models /srv/data
USER appuser
ENV MODEL_DIR=/srv/models DATA_DIR=/srv/data

EXPOSE 8000

# 6. 컨테이너가 시작될 때 실행할 명령
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
