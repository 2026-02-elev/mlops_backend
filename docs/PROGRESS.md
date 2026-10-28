# 진행 상황

다른 작업 세션이나 팀원이 이어서 볼 수 있도록 지금 어디까지 왔는지 적는다. 작업이 끝날 때마다 갱신한다.

- 마지막 갱신: 2026-10-28
- 담당: 김영재 (MLOps, AI 모델)
- 레포: `2026-02-elev/mlops_backend` (비공개), 작업 브랜치 `feature/ai-models`

## 한눈에 보기

| 영역 | 상태 |
| --- | --- |
| MLOps 서비스 (저장소·게이트·OTA·모니터링·자동 재학습) | 동작. v0.6.0 |
| ① 고정 임계값 | Nano 펌웨어 몫 (안용호). 여기서는 평가 기준선으로만 씀 |
| ② 잔차 + EWMA | 동작. 합성 데이터로 평가 |
| ③ 고장 분류기 | 동작. PyTorch 학습, numpy 엣지 추론 |
| ④ 열화 추정 | 동작. 전류 없이 상대 정전용량 |
| ⑤ 잔여 수명 | 코드 완료. Ren SCs 데이터 다운로드 대기 (아직 받지 말라는 결정) |
| ⑥ 오토인코더 | 동작. 서버 전용, 검토용 |
| 테스트 | 29개 통과 (Docker 컨테이너, 2026-10-28) |
| SAD 문서 | `CloudAIoT/팀프로젝트_CellGuard/소프트웨어_아키텍처_명세서_CellGuard_v0.1 (수정).docx` 2026-10-28 갱신 |

## 최근 결과 (합성 데이터 120 run, 팩 하나 고정)

합성 데이터라 성능이 아니라 방법 확인용이다. test 이벤트가 고장 종류별 4개뿐이다.

| | 내부저항 증가 | 누설 | 과열 |
| --- | --- | --- | --- |
| ② 탐지율 | 75% | 75% | 100% |
| ① TRIP 탐지율 | 0% | 0% | 0% |
| ③ 재현율 | 79% | 84% | 88% |

- ② 정상 run 오경보 시간당 0회, ③ 매크로 F1 0.84, ⑥ AUROC 0.75 (누설에 약함), ④ 상대 정전용량 오차 1.8%
- ②는 그 팩의 정상 데이터로 학습해야 한다. run마다 셀 정전용량이 다르면 성능이 크게 떨어졌다

## 하드웨어 현황 (팀 레포 기준, 2026-10-28)

| 항목 | 현황 | AI 쪽 영향 |
| --- | --- | --- |
| 엣지 보드 | Raspberry Pi Zero 2 WH (Zero W에서 바뀜) + Arduino Nano | numpy 추론 그대로. RAM 512MB라 PyTorch는 엣지에 올리지 않음 |
| 팩 전류 INA219 | 미구매, 전류 null | ②③은 전류 없이 동작 (`use_current=false`) |
| 온도 센서 | 상온 이하 포화 (null) | 과열 판정은 센서 수정 전제 |
| 밸런싱·냉각팬 | 회로 없음 / 검증 전 | 입력에서 뺌 |
| 펌웨어 | 시운전 0.1.6-LOAD-VERIFY (셀당 1V 이하, MOSFET OFF 후 측정) | 내부저항 증가는 부하 중 측정이 있어야 보임 |
| 텔레메트리 | `normalized_sample_v1` (1초, 셀 1~4, 결측 null) | 모든 모델이 이 형식만 읽음 |

## 팀 레포 (2026-02-elev)

hardware, docs, arudino-firmware, data-collector, data-generator (안용호) / api-gateway (`/health`만) / cellguard-dashboard (최진영, 목업) / mlops_backend (김영재)

## 정해진 것

- MLOps 코드와 AI 모델 코드는 이 레포에 둔다
- 무거운 학습은 별도 PC(RTX 3090)에서 한다. 방법은 [AI_MODELS](AI_MODELS.md)
- 서버 → 엣지 모델 배포는 API Gateway를 거친 pull 방식 OTA
- SAD는 v0.1 유지. ADR-006·007은 안용호가 개정했으니 손대지 않는다

## 확인이 필요한 것

- INA219를 살지 (②④ 전류 입력)
- 온도 센서 수정 여부 (③ 과열)
- 정규 펌웨어에서 부하 중 셀 전압을 잴 수 있는지 (③ 내부저항 증가, ④ 내부저항)
- Gateway API: MLOps로 넘기는 경로, 수집기 업로드 형식, 대시보드용 `/cells/...`
- 대시보드 프록시 주소가 MLOps 포트(8000)를 가리키는 문제 (최진영)
- 서버 전체 통합 compose를 어느 레포에 둘지

## 다음 할 일

1. RTX 3090 PC에서 합성 run 400개로 ②③⑥ 학습·평가
2. 리그 정상·고장 주입 데이터가 나오면 재학습·최종 검증
3. Ren 데이터 받기 → ⑤ 학습 (허락 후)
4. 엣지 담당에게 `edge_ref/`, Gateway 담당에게 `docs/API.md` 공유

## 작업 환경 메모

- 코드: WSL `~/cellguard/mlops`, Docker Desktop + compose 개발 모드 (`docker compose up -d`)
- 테스트: `docker compose exec mlops python -m pytest -q -p no:cacheprovider tests`
- 합성 데이터: 팀 `data-generator`의 `cg-sim` + `scripts/make_synthetic_config.py`
