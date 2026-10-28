# 문제 해결

자주 겪는 상황과 해결 방법이다. 실행 방법은 [README](../README.md)를 본다.

| 증상 | 원인 | 해결 |
| --- | --- | --- |
| WSL에서 `The command 'docker' could not be found` | Docker Desktop이 꺼져 있거나 WSL 통합이 꺼짐 | Docker Desktop을 켜고, Settings → Resources → WSL Integration에서 사용하는 배포판(Ubuntu-24.04)을 켠다 |
| Windows 터미널에서 `docker` 명령을 못 찾음 | Docker 설치 전에 열어둔 창 | 터미널을 새로 연다 |
| 코드를 고쳤는데 반영이 안 됨 | 개발 모드가 아니거나 `app/` 밖의 파일을 고침 | `docker compose up -d`로 띄웠는지 확인. `requirements*.txt`나 `Dockerfile`을 고쳤다면 `docker compose up --build -d` |
| 새 파이썬 패키지를 못 찾음 (`ModuleNotFoundError`) | 이미지를 다시 빌드하지 않음 | `docker compose up --build -d` |
| 모델이나 기록이 사라짐 | `docker compose down -v`로 볼륨까지 지움 | 평소에는 `-v` 없이 `docker compose down`만 쓴다 |
| 학습 작업이 "컨테이너 재시작으로 중단됨" | 학습 도중에 컨테이너가 재시작됨 (개발 모드에서 코드를 저장하면 자동 새로고침으로 재시작된다) | 학습을 다시 요청한다 |
| 승격 요청이 409 | 배포 게이트 탈락. 응답에 이유가 들어 있다 | 이유를 확인한다. 꼭 올려야 하면 `?force=true` (강제 승격했다는 사실이 manifest에 기록된다) |
| `/predict/rul`이 409 | 운영 중인 ⑤ 모델이 없음 | `/train/rul`로 학습하고 승격한다 |
| `/train/rul` 작업이 "Ren 데이터가 아직 없음" | `{DATA_DIR}/ren/cycles.csv`가 없음 | 데이터 준비 전에는 `{"dataset": "synthetic"}`으로 코드만 확인한다 |
| ③ 또는 ⑥ 학습 작업이 "PyTorch가 필요함" | 컨테이너 밖(로컬 파이썬)에서 돌렸는데 PyTorch가 없음 | `pip install -r requirements-train.txt` (GPU PC는 pytorch.org의 CUDA 설치 명령). 컨테이너에는 CPU 버전이 들어 있다 |
| 학습이 "normalized_sample_v1 데이터가 없음" | `DATA_SOURCE=files`인데 `TELEMETRY_DIR`에 데이터가 없음 | 합성 생성기 출력 폴더를 `TELEMETRY_DIR`로 지정한다 (`docs/AI_MODELS.md`) |
| ② 게이트가 "val_event_recall 지표가 없음"으로 탈락 | val run에 고장 run이 없음 (정상 데이터만으로 학습) | 고장 주입 run이 섞인 데이터로 학습하거나, 확인 후 `?force=true`로 승격 |
| 노트북이 느려짐 | Docker Desktop과 WSL이 메모리를 잡고 있음 | 안 쓸 때 Docker Desktop을 끄고 PowerShell에서 `wsl --shutdown` (열려 있는 WSL 작업도 같이 꺼진다) |
| 테스트에서 `httpx2` 경고 | 테스트 도구 쪽 안내 메시지 | 동작에는 영향 없다 |
| 포트 8000이 이미 사용 중 | 다른 프로그램이나 이전 컨테이너가 8000을 쓰고 있음 | `docker ps`로 확인하고 정리하거나, `docker-compose.yml`의 `ports`를 바꾼다 |
