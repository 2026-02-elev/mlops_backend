# CellGuard MLOps

CellGuard 서버의 MLOps 컨테이너. 학습·재학습, 모델 저장소, 배포 게이트, OTA 패키지, 서버 AI, 모니터링을 맡는다.
아키텍처 명세서(SAD v0.2)의 MLOps 컨테이너, OTA 패키지(4.2), 모델 배치(4.3), 데이터 모델(5.4), 모니터링(8장)을 따른다.

## 성능

### 실측 복합 고장 (리그 772 에피소드, 2026-11-23)

하드웨어 담당이 준 리그 데이터셋(2026-11-18\~20, 62시간)이다. 정상 15%, 단일 고장 45%, 2\~3종 동시 복합 고장 40%.
②, ③, 부하 측정 판정을 다시 학습하고, 엣지 v3와 같은 판정 규칙으로 에피소드를 재생해 Pi에서 돈 v1과 비교했다.
v1 재생 결과가 Pi의 실제 기록과 거의 같아서(오경보 104건 일치) 같은 기준으로 비교할 수 있다.
자세한 내용은 [docs/results/2026-11-23_fault_dataset.md](docs/results/2026-11-23_fault_dataset.md).

| test 115 에피소드 | 내부저항 증가 | 누설 | 과열 | 오경보 | 정상 에피소드 중 오경보 | 에피소드 8분류 정확도 | 매크로 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pi 기록 (v1) | 81.4% | 70.6% | 97.4% | 104 | 10/27 | 67.8% | 0.648 |
| 새 ②·부하 판정 + v1 ③ (지금 엣지에 바로 OTA 가능) | 88.4% | 70.6% | 97.4% | 65 | 9/27 | 67.8% | 0.635 |
| 새 모델, ③ 멀티레이블 (엣지 코드 갱신 필요) | 88.4% | 74.5% | 97.4% | 12 | 0/27 | 80.0% | 0.739 |

- 부하 판정은 이 리그의 정상 부하로 셀별 기준만 다시 맞췄는데 오경보가 37건에서 0건이 됐다.
- ③ 멀티레이블은 셀마다 ESR·LEAK·HEAT를 따로 낸다. 임계값은 val 에피소드를 엣지 규칙으로 재생해 골랐다.

### 실측 (리그 14세션, 2026-11-11)

수집기가 내보낸 리그 데이터(2026-11-07부터 11-10까지, 약 22시간)로 학습하고, 시간상 마지막 3세션으로 평가했다.
평가 구간은 정상 운전 1.5시간, 고장 이벤트는 종류별 10개에서 19개다. 자세한 내용은 [docs/results/2026-11-11_measured.md](docs/results/2026-11-11_measured.md).

| 고장 | 맡는 판정기 | 탐지율 / 정확도 | 평균 지연 | ① 고정 임계값 |
| --- | --- | --- | --- | --- |
| 과열 (17건) | ② 잔차 모델 | 탐지율 100% | 18초 | 0% |
| 누설 (10건) | ③ 고장 분류기 | 고장 종류 정확도 90% | - | 0% |
| 내부저항 증가 (19건) | 부하 측정 판정 | 탐지율 100%, 셀 식별 100% | 부하 측정 1번 | 0% |

| 모델 | 지표 |
| --- | --- |
| ② 잔차 모델 | 정상 1.5시간 동안 오경보 0회 (임계값 7.13) |
| ③ 고장 분류기 | 창 단위 정확도 97.8%, 매크로 F1 0.659. 재현율 / 정밀도: 누설 77% / 76%, 과열 84% / 87%, 내부저항 증가 12% / 2% (이 고장은 부하 측정 판정이 맡음). 정상 창의 1.6%를 고장으로 분류 |
| 부하 측정 판정 | 정상 부하 169번 중 경보 0번. 주입 셀 점수 중앙값 6.9, 정상 최대 3.0, 임계값 4.0 |
| ⑥ 오토인코더 | AUROC 0.60, 정상 창 오경보 0.2%. 가장 약해서 검토용으로만 쓴다 |
| ④ 열화 추정 | 정답 정전용량이 없어 정확도는 못 잰다. 정상 구간 138개에서 셀별 상대 정전용량 표준편차 0.025\~0.037 (반복성) |

> 리그 1대·팩 1개, 셀 전압 0.8 V 이하, 전류 센서 없음. 라벨은 수집기가 명령한 고장 주입이고 실제 셀 고장을 검증한 라벨은 아니다
> (측정값에 효과가 보이는 것은 확인함). 이 리그에서 이렇게 동작했다는 결과로만 쓴다.

### ⑤ 잔여 수명 (Ren 공개 데이터, 2026-11-11)

슈퍼커패시터 113개를 1만 사이클 충방전한 공개 데이터(figshare "SCs", CC BY 4.0)로 학습했다. 수명 끝은 정전용량 85%
(흔히 쓰는 80%는 1만 사이클 안에 5개만 도달). 셀 단위 5겹 교차검증, 같은 표본에서 기준선과 비교했다.
자세한 내용은 [docs/results/2026-11-11_ren_rul.md](docs/results/2026-11-11_ren_rul.md).

| 평가 | 남은 사이클 평균 오차 | 95% 구간 포함률 |
| --- | --- | --- |
| GPR (셀 단위 교차검증) | 650 사이클 | 94.9% |
| GPR (한 배치를 통째로 빼고 학습) | 1,022 사이클 | 93.9% |
| 기준선: 최근 기울기 연장 | 1,539 사이클 | - |
| 기준선: 평균적인 셀 | 1,633 사이클 | - |

1만 사이클 안에 수명 끝에 닿지 않은 건강한 셀에서 수명 끝을 너무 이르게 예측한 비율은 2.6%다.
실험실 정전류 시험 데이터라 우리 리그 셀에 바로 쓰려면 사이클 정의와 정전용량 기준을 맞추는 보정이 필요하다.

### 합성 데이터 (400 run, 2026-10-28)

팀 생성기로 만든 합성 데이터라 성능이 아니라 방법 확인용이다. test 56 run, 고장 이벤트 종류별 11\~13개.
자세한 내용은 [docs/results/2026-10-28_synth400_rtx3090.md](docs/results/2026-10-28_synth400_rtx3090.md).

| | 내부저항 증가 | 누설 | 과열 |
| --- | --- | --- | --- |
| ② 탐지율 · 평균 지연 | 100% · 33초 | 61.5% · 102초 | 100% · 17초 |
| ③ 고장 종류 정확도 | 100% | 100% | 100% |
| ① 고정 임계값 | 0% | 0% | 0% |

② 오경보 시간당 0회, ③ 매크로 F1 0.83 · 창 정확도 95.5%, ⑥ AUROC 0.77, ④ 상대 정전용량 오차 1.7%.

### ③ 복합 장애

기본 `POST /train/classifier`는 위 표와 같은 softmax 단일 레이블이다. 셀마다 `label` 하나.
`{"classifier_head": "multilabel"}`로 학습한 모델만 ESR·LEAK·HEAT를 따로 내고, 한 셀의 고장을 `labels`에 여러 개 넣는다.
클래스 이름은 기존과 같이 `esr`, `leak`, `heat`, `normal`이다.

2026-11-21 실측 복합 고장 데이터셋은 셀마다 multi-hot 라벨(`label_multi`)이 있어서, 멀티레이블은 그 라벨로 학습·평가한다
(위 "실측 복합 고장" 표, `scripts/train_faults.py`). 정수 라벨만 있는 예전 데이터로는 한 셀의 복합 장애를 학습하지 못한다.
`label`은 하위 호환용 대표값이고 복합 장애 전체가 아니다. 엣지 v3는 아직 `label`만 읽어서, 멀티레이블 모델을 쓰려면
엣지 코드 갱신이 필요하다 (결과 문서의 "바로 쓰려면"). 계약·PC 벤치마크·바꾼 파일은
[docs/MULTILABEL_FAULTS.md](docs/MULTILABEL_FAULTS.md),
[docs/results/2026-11-18_multilabel_classifier.md](docs/results/2026-11-18_multilabel_classifier.md).

## 문서

| 문서 | 내용 |
| --- | --- |
| [docs/GUIDE.md](docs/GUIDE.md) | 핵심 개념, 학습부터 엣지 적용까지의 흐름, 모델별 설명. **처음이면 여기부터** |
| [docs/PROGRESS.md](docs/PROGRESS.md) | 지금 어디까지 왔는지, 정해진 것, 확인이 필요한 것, 다음 할 일 |
| [docs/AI_MODELS.md](docs/AI_MODELS.md) | AI 모델 ①\~⑥과 부하 측정 판정 설계, 합성 학습 데이터 만들기, 실측 데이터로 학습하기, RTX 3090 PC에서 학습하기 |
| [docs/MULTILABEL_FAULTS.md](docs/MULTILABEL_FAULTS.md) | ③ 복합 장애. 기존 softmax와 sigmoid 멀티레이블의 반환 계약 |
| [docs/results/](docs/results/) | 학습·실험 결과 (합성 400 run, 비교 실험, 팩 보정, 실측) |
| [docs/API.md](docs/API.md) | 엔드포인트와 요청·응답 형식 (코드에서 자동 생성) |
| [docs/AI_RESULTS.md](docs/AI_RESULTS.md) | 서버 AI 결과(④⑤⑥)를 Gateway `ai_results`에 저장하는 형식. 종류 구분, 필드·자료형·단위, 예시 JSON |
| [docs/openapi.json](docs/openapi.json) | 같은 명세를 도구(Swagger, Postman 등)로 불러올 수 있는 파일 |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | 자주 겪는 오류와 해결 |

## 구조

```
app/
├── main.py               앱 생성, 라우터 연결, 시작·종료 처리
├── config.py             환경변수
├── schemas.py            요청·응답 형식 = 다른 담당과의 약속 (/docs에 그대로 문서화)
├── routers/              HTTP 창구. 입력 확인 → core 호출 → 응답만 한다
│   ├── health.py         /health
│   ├── models.py         /models    저장소, 게이트 판정, 운영 승격, OTA 패키지, 모델 가져오기
│   ├── train.py          /train     학습 시작, 작업 목록·상태
│   ├── predict.py        /predict   서버 AI (④⑤⑥)
│   ├── feedback.py       /feedback  라벨 정정
│   ├── edge.py           /edge      엣지 적용 버전 보고 (배포 이력)
│   ├── packs.py          /packs     팩 보정 (리그별 셀 이득)
│   └── ops.py            /monitoring, /scheduler  드리프트 감시, 자동 재학습
├── core/                 실제 일. HTTP와 상관없이 동작한다
│   ├── registry.py       모델 저장소 (버전, 단계, 파일별 체크섬, 학습 데이터 범위)
│   ├── gate.py           배포 판단 게이트 (운영 버전보다 나을 때만 승격)
│   ├── packaging.py      OTA 패키지 zip
│   ├── jobs.py           학습 작업 실행과 기록
│   ├── monitoring.py     잔차 드리프트, 이상 판정률, 엣지 판정 오경보율
│   ├── scheduler.py      자동 재학습 (확인 → 학습 → 게이트 → 승격)
│   ├── server_ai.py      서버 AI 주기 실행 (④ 열화 → ⑤ 잔여 수명, ⑥ 의심 구간 → Gateway 저장)
│   ├── store.py          임시 저장소 (DB 대신 파일)
│   ├── telemetry.py      텔레메트리 표준 형식 (normalized_sample_v1 → run). 모든 모델이 이것만 읽는다
│   ├── measured.py       실측 번들(수집기 export) → cycle 단위 run, 명령한 주입 라벨, 부하 측정 쌍
│   ├── fault_dataset.py  실측 복합 고장 데이터셋 → 에피소드 run, 셀별 multi-hot 라벨, 균형 방전 제외, 부하 측정 쌍
│   ├── edge_replay.py    엣지 v3 판정 규칙으로 재생·에피소드 채점, 멀티레이블 ③ 임계값 고르기
│   ├── data_client.py    학습 데이터 가져오기 (demo / 합성·수집기 파일 / Gateway export)
│   ├── gateway_client.py API Gateway와 주고받기 (export 나눠 받기, AI 결과 저장, 엣지 모델 등록·배포 버전 지정,
│   │                     보정값 저장, OTA 적용 이력·엣지 판정 읽기)
│   ├── deploy.py         운영 승격 (저장소 승격 + 엣지 모델이면 Gateway OTA 등록)
│   └── demo_data.py      테스트·시연용 작은 가짜 데이터
├── pipelines/
│   ├── residual.py       ② 잔차 + EWMA 학습·평가 + 테스트 벡터
│   ├── classifier.py     ③ 고장 분류기 학습 (PyTorch) + 테스트 벡터
│   ├── anomaly.py        ⑥ 오토인코더 학습·의심 구간 찾기 (PyTorch)
│   ├── degradation.py    ④ 정전용량·내부저항 추정 (전류 없으면 셀 간 상대값)
│   ├── rul.py            ⑤ 잔여 수명 (가우시안 프로세스, Ren SCs 데이터, 셀 단위 교차검증)
│   ├── calibration.py    팩 보정 (셀 이득, ② pack_normalized 모델용)
│   ├── load_esr.py       부하 측정 내부저항 판정 학습·평가 (실측)
│   └── events.py         고장 이벤트 단위 평가 (탐지율, 지연, 오경보, ① TRIP 비교)
└── edge_ref/             엣지 담당에게 넘길 기준 구현 (numpy와 표준 라이브러리만)
    ├── residual.py       엣지가 ②를 실행하는 방식
    ├── classifier.py     엣지가 ③을 실행하는 방식
    ├── load_check.py     엣지가 부하 측정으로 내부저항 증가를 판정하는 방식
    └── ota_agent.py      엣지 OTA 에이전트 (확인 → 받기 → 검증 → 적용 → 보고 → 되돌림)
scripts/
├── demo_ota.py           배포 전 과정 시연
├── export_api.py         API 명세 문서 생성
├── make_synthetic_config.py  AI 학습용 합성 시나리오 설정 (팀 생성기 cg-sim 입력)
├── train_all.py          ②③⑥ 학습 + ④ 평가 + 보고서 (GPU PC 오프라인용, 합성·실측 번들 모두)
├── train_faults.py       실측 복합 고장 데이터셋으로 ②③·부하 판정 학습 + 엣지 판정 재생 비교 (GPU PC용)
├── upload_models.py      GPU PC에서 학습한 모델을 서버 저장소로 올리기
├── import_edge_models.py 엣지에 깔린 모델 패키지를 같은 버전으로 들이고 승격 (최초 1회, 호스트에서)
├── check_deploy.py       서버에 올린 모델의 테스트 벡터 재현 확인
├── ren_to_cycles.py      Ren 원본(xls) → ⑤ 입력 cycles.csv (학습 PC용, xlrd 필요)
└── train_rul.py          ⑤ 학습·교차검증·기준선 비교 + 보고서 (학습 PC용)
docs/                     가이드, 문제 해결, API 명세 (API.md·openapi.json은 export_api.py가 생성), 결과(results/)
tests/
├── test_api.py           전체 흐름 테스트 (서버)
├── test_models.py        모델 코드 단위 테스트
├── test_measured.py      실측 번들 읽기, 부하 측정 판정, 짧은 창 설정
├── test_rul.py           Ren 변환 계산, 수명 끝 찾기와 외삽, ⑤ 교차검증
├── test_fault_dataset.py 복합 고장 데이터셋 읽기, 엣지 판정 재생·채점, 멀티레이블 창 라벨, 임계값 고르기
└── test_gateway.py       가짜 Gateway(PR #5·#8 규칙)와 실제 HTTP로 export·diagnostics, 결과 저장, 모델 등록·롤백, Bearer 토큰
.github/workflows/        깃허브에 올리면 자동 테스트
```

## 구현 상태

| 기능 | 경로 | 상태 |
| --- | --- | --- |
| 상태 확인 | `GET /health` | 동작 |
| 모델 목록·조회·운영 버전 | `GET /models`, `/models/{name}/{version}`, `/models/{name}/production` | 동작 |
| 게이트 판정만 해보기 | `POST /models/{name}/{version}/evaluate` | 동작 |
| 운영 승격 | `POST /models/{name}/{version}/promote` | 동작. 게이트 탈락이면 409, `?force=true`로 강제 가능(기록됨). 엣지 모델(②③·부하 판정)은 Gateway에도 등록하고 배포 버전으로 지정 |
| Gateway OTA 다시 올리기 | `POST /models/{name}/{version}/gateway-sync` | 동작. 승격 때 Gateway가 꺼져 있었으면 운영 버전을 다시 등록·지정. 운영 버전이 아니면 409 |
| OTA 패키지 | `GET /models/{name}/{version}/package` | 동작. 파일별 체크섬 + 테스트 벡터 포함 |
| 모델 가져오기 | `POST /models/{name}/import` | 동작. GPU PC에서 학습한 패키지를 체크섬 확인 후 새 버전으로 등록 (`scripts/upload_models.py`). `?keep_version=true`면 패키지 버전 그대로 (엣지 모델 시딩, 아래) |
| 팩 보정 | `POST /packs/{pack_id}/calibrate`, `GET /packs/{pack_id}/calibration` | 동작. 리그마다 셀 정전용량 비율을 구해 ② 보정 모델에 넣음 (`docs/AI_MODELS.md`). MLOps에 저장한 뒤 Gateway `PUT /api/v1/packs/{pack_id}/calibration`에도 저장 (실패해도 보정은 유지, 결과는 `gateway` 칸) |
| ② 학습 | `POST /train/residual` | 동작. 고장 탐지율·오경보·① TRIP 비교까지 평가 |
| ③ 학습 | `POST /train/classifier` | 동작 (PyTorch). 기본은 기존 softmax. 선택 필드 `classifier_head=multilabel`은 복합 장애 출력용. 실측 복합 고장 데이터셋으로는 `scripts/train_faults.py`에서 학습·평가. OTA 테스트 벡터는 확률만 비교 |
| ⑥ 학습 | `POST /train/anomaly` | 동작 (PyTorch, 서버 전용) |
| ⑤ 학습 | `POST /train/rul`, 학습 PC는 `scripts/train_rul.py` | 동작. Ren 데이터(`{DATA_DIR}/ren/cycles.csv`)가 있어야 함. `"dataset": "synthetic"`으로 코드 확인 가능 |
| 실측 학습 | `python -m scripts.train_all --data <번들 폴더>` | 동작 (오프라인). 실측용 설정이 자동으로 붙음 (`docs/AI_MODELS.md`) |
| 부하 측정 내부저항 판정 | `POST /train/load_esr` (`DATA_SOURCE=gateway`), 실측 번들은 `train_all` | 동작. 서버에서는 Gateway export의 diagnostics(부하 중 전압 `LOADED_SAMPLE`)와 직전 휴지 전압으로 학습. 실제 Gateway로 확인 (실측 3세션, 부하 측정 81건) |
| 학습 작업 | `GET /train/jobs`, `/train/jobs/{id}` | 동작 |
| ④ 열화 추세 | `POST /predict/degradation` | 동작 (전류 없으면 셀 간 상대 정전용량) |
| ⑤ 잔여 수명 예측 | `POST /predict/rul` | 동작 (운영 중인 ⑤ 모델 필요) |
| ⑥ 의심 구간 | `POST /predict/anomaly` | 동작 (운영 중인 ⑥ 모델 필요) |
| Gateway 학습 데이터 | `DATA_SOURCE=gateway` → Gateway `GET /api/v1/datasets/export` | 동작. 실제 Gateway(develop)로 확인 (실측 1,500행을 MQTT로 넣고 4페이지로 받아 cycle run 8개). 데이터가 없으면 404, Gateway에 못 닿으면 502 |
| Gateway 결과 저장 | ④⑤⑥ 응답 후 Gateway `POST /api/v1/ai/results` (`ai_result_v1`) | 동작. 실제 Gateway DB의 `ai_results`에 저장되는 것 확인. `GATEWAY_URL`이 있을 때만, 응답의 `gateway` 칸에 저장 여부 |
| Gateway 엣지 모델 배포 | 승격 때 `POST /api/v1/models` + `PUT /api/v1/ota/targets/{종류}` | 동작. 실제 Gateway(develop)로 등록·배포 지정·다운로드 체크섬·롤백 확인. Gateway 이름 residual / fault_classifier / load_classifier, 버전 `{종류}-{MLOps 버전}`, 파일은 OTA 패키지 zip. 결과는 manifest의 `gateway` 칸 |
| 라벨 정정 | `POST`, `GET /feedback` | 동작 (임시 파일 저장소) |
| 엣지 배포 이력 | `GET /edge/versions` | 동작. Gateway `GET /api/v1/ota/deployments`(엣지 보고)를 MLOps 이름으로 바꿔 장비·모델별 지금 버전과 이력. Gateway에 못 닿으면 로컬 기록(`source=local`). `POST /edge/versions`는 예전 에이전트 호환용(사용 중단 예정, 로컬 저장) |
| 모니터링 | `GET /monitoring/residual` | 동작. ② 잔차 드리프트 + `DATA_SOURCE=gateway`면 Gateway 엣지 판정(`ai-predictions`)의 오경보율 (`match=none`인 탐지 = 오경보) |
| 자동 재학습 | `GET /scheduler`, `POST /scheduler/tick` | 동작. 주기 실행은 `RETRAIN_INTERVAL_MIN`으로 켬. gateway일 때 최근 `RETRAIN_WINDOW_HOURS`만 읽음 |
| 서버 AI 주기 실행 | `PREDICT_INTERVAL_MIN`(기본 60분), `POST /scheduler/predict`(지금 한 번), 상태는 `GET /scheduler`의 `server_ai` | 동작. 최근 `PREDICT_WINDOW_HOURS`의 ④ 열화 → ⑤ 잔여 수명, ⑥ 의심 구간을 계산해 Gateway `ai_results`에 저장. 같은 결과는 다시 안 보냄. ⑤는 ④ 절대값(INA219 전류 필요) 이력이 13개 이상일 때만 |

## 핵심 흐름

```
학습 ─→ 등록(draft) ─→ 게이트 ─통과→ 운영(production) ─→ OTA 패키지 ─→ 엣지 검증 ─통과→ 적용 → 보고
                          └탈락→ draft로 남음 (이유 기록)          └실패→ 지금 버전 유지 → 보고
운영 중: 모니터링(드리프트) · 라벨 정정 누적 ─→ 자동 재학습 ─→ 다시 게이트
```

### 배포 게이트

새 버전은 **지금 운영 버전보다 같거나 나을 때만** 운영으로 올라간다. 절대 기준(너무 나쁘면 무조건 탈락)도 있다.
판정 결과는 manifest의 `gate`에 남는다. 정책은 `core/gate.py`의 `POLICIES`.
운영 버전과 학습 데이터 종류(합성 / 실측)가 다르면 지표를 직접 비교할 수 없어서, 비교는 건너뛰고 절대 기준만 본다 (`gate.note`에 기록).

### OTA 패키지와 엣지 검증

패키지에는 `model.json`, `test_vectors.json`, `manifest.json`이 들어 있다. 엣지 OTA 에이전트(`app/edge_ref/ota_agent.py`)는

1. 패키지 체크섬을 응답 헤더 `X-Package-SHA256`과 비교한다 (전송 중 손상)
2. 파일별 체크섬을 `manifest["files"]`와 비교한다
3. `test_vectors.json`의 입력을 자기 추론 코드(②③, 부하 측정 판정)에 넣어 기대 출력과 비교한다 (학습-서빙 불일치)

셋 다 통과할 때만 적용하고, 지금 버전은 `previous`로 보관한다.

전달은 Gateway OTA (pull)다. 운영 승격 때 MLOps가 패키지를 Gateway `POST /api/v1/models`로 등록하고
`PUT /api/v1/ota/targets/{종류}`로 배포 버전을 지정한다. 엣지는 `GET /api/v1/ota/targets/{종류}`로 확인해 내려받고,
받은 파일의 SHA-256을 `sha256_hex`와 비교한 뒤 위 1~3을 한다. 결과는 Gateway `POST /api/v1/ota/deployments`로 보고하고
(`success` / `failed` / `rolled_back`), MLOps `GET /edge/versions`가 그 이력을 읽는다.
`app/edge_ref/ota_agent.py`는 MLOps에서 직접 받는 예전 기준 구현이라 `POST /edge/versions`(로컬 저장)로 보고한다.

### 엣지에 깔린 모델을 저장소에 들이기 (최초 1회)

Pi에서 지금 쓰는 모델(② residual v5, ③ classifier v3, 부하 판정 load_esr v2)은 `tests/fixtures/edge_models/`에 있다
(data-collector `edge/tests/fixtures`와 같은 파일). 같은 버전으로 들이고 운영으로 올리면 Gateway 버전이
`residual-v5`, `fault_classifier-v3`, `load_classifier-v2`가 되어 엣지 버전과 맞는다.

```
python scripts/import_edge_models.py --server http://localhost:8000
```

스크립트는 표준 라이브러리만 쓰고 호스트에서 실행한다 (이미지에는 `app/`만 들어간다). 하는 일은 패키지마다 아래 두 요청이다.

```
curl -X POST "localhost:8000/models/residual/import?keep_version=true" -H "Content-Type: application/zip" \
     -H "X-Package-SHA256: $(sha256sum tests/fixtures/edge_models/residual-v5.zip | cut -d' ' -f1)" \
     --data-binary @tests/fixtures/edge_models/residual-v5.zip
curl -X POST "localhost:8000/models/residual/v5/promote?force=true"
# classifier-v3.zip → /models/classifier/..., /models/classifier/v3/promote?force=true
# load_esr-v2.zip   → /models/load_esr/...,   /models/load_esr/v2/promote?force=true
```

③ v3는 게이트 지표 이름이 예전과 달라(`val_macro_f1` 없음) 게이트를 통과하지 못하므로 `force=true`로 올린다 (기록은 `gate.forced`).
같은 버전·같은 내용이 이미 있으면 그대로 돌려주므로 다시 실행해도 된다. 내용이 다르면 409.

### 모니터링과 자동 재학습

운영 중인 ② 모델로 최근 데이터를 다시 계산해서, 잔차가 학습 때보다 1.5배 넘게 커지면 드리프트로 본다.
`DATA_SOURCE=gateway`면 Gateway 엣지 판정(`GET /api/v1/devices/{id}/ai-predictions`)으로 실제 오경보율도 낸다:
탐지(`is_anomaly`이고 `event`가 `cleared`가 아님) 중 `match`가 `none`이면 오경보, `injected`는 맞는 탐지, `balance`는 균형 방전 중이라 따로 센다.
`false_alarm_rate` = 오경보 / match가 있는 탐지, `false_alarms_per_h` = 오경보 / 정상 운전 시간. 모델별(`by_model`)로도 낸다.
자동 재학습은 다음 중 하나면 실행된다: 운영 모델 없음 / 드리프트 / 라벨 정정이 기준 건수 이상 누적.

### 서버 AI 주기 실행 (④⑤⑥)

`PREDICT_INTERVAL_MIN`(기본 60분, 0이면 끔)마다 최근 `PREDICT_WINDOW_HOURS`(기본 2시간)의 Gateway 데이터를 받아
장비·팩별로 ④ 열화 추세 → ⑤ 잔여 수명, ⑥ 의심 구간을 계산해 Gateway `POST /api/v1/ai/results`에 저장한다 (`core/server_ai.py`).

- 지난번에 보낸 것과 같은 결과는 다시 보내지 않는다 (`{DATA_DIR}/server_ai_sent.json`)
- ⑤ 입력은 ④가 낸 절대 정전용량·내부저항 이력이다 (`{DATA_DIR}/degradation_history.jsonl`). INA219 전류가 없으면 ④는 셀 간 상대값만 내므로 ⑤는 이유를 남기고 건너뛴다
- ⑥은 Gateway run마다 따로 저장한다. 기간이 겹치면 한 run에 결과가 여러 개 생길 수 있다 (대시보드는 최신 것을 쓴다)
- 메모리(400MB) 보호: 한 번에 받는 텔레메트리는 `GATEWAY_MAX_SAMPLES`행까지, 학습 작업이나 자동 재학습이 돌고 있으면 그 주기는 건너뛴다
- Gateway에 못 닿거나 401/503이면 예외를 내지 않고 `GET /scheduler`의 `server_ai.last_error`에 남기고 다음 주기에 다시 한다

### ⑤ 잔여 수명

Ren SCs 데이터를 사이클별 표로 바꾼 `{DATA_DIR}/ren/cycles.csv`(열: `cell_id, cycle, capacitance_f, esr_ohm`)를 읽는다.
원본 xls를 이 표로 바꾸는 변환기는 `scripts/ren_to_cycles.py`다 (원본 15 GB라 학습 PC에서만 다룬다).
수명 끝 기준은 정전용량 85%다. Ren 셀은 1만 사이클 뒤에도 정전용량 중앙값이 83.4%라 흔히 쓰는 80%로는 학습할 수 없다.

## 실행

```
docker compose up -d                 # 개발 모드 (코드 고치면 바로 반영). 기본 DATA_SOURCE=gateway
DATA_SOURCE=demo PREDICT_INTERVAL_MIN=0 docker compose up -d   # Gateway 없이 가짜 데이터로
docker compose logs -f               # 로그
docker compose down                  # 컨테이너 삭제. 볼륨은 남는다
```

`requirements*.txt`나 `Dockerfile`을 고쳤을 때만 `docker compose up --build -d`.
API 문서(화면): http://localhost:8000/docs

## 테스트

```
docker compose exec mlops python -m pytest -q -p no:cacheprovider tests
```

테스트는 임시 폴더를 쓰므로 실제 볼륨은 건드리지 않는다.

## 배포 시연

```
DATA_SOURCE=demo docker compose up -d
docker compose exec mlops python -m scripts.demo_ota
```

학습 → 승격 → 엣지 적용 → 손상된 패키지 거부 → 버그 있는 엣지 코드 거부 → 새 버전 적용 → 되돌림까지 차례로 보여준다.
실행 중인 서버에 실제로 요청하므로 실행할 때마다 모델 저장소에 새 버전이 쌓인다.

## API 명세 문서

```
docker compose exec mlops python -m scripts.export_api
```

`docs/API.md`(팀 공유용 표)와 `docs/openapi.json`(Gateway 담당이 도구로 불러올 수 있는 명세)을 만든다.

## 직접 해보기

아래 예시는 Gateway 없이 `DATA_SOURCE=demo`로 띄웠을 때 바로 된다. `gateway`면 Gateway에 데이터가 있어야 한다.

```
curl -X POST localhost:8000/train/residual -H "Content-Type: application/json" -d '{"auto_promote": true}'
curl localhost:8000/train/jobs                          # 작업 결과, 게이트 판정
curl localhost:8000/models/residual/production          # 운영 버전
curl -OJ localhost:8000/models/residual/v1/package      # OTA 패키지
curl localhost:8000/monitoring/residual                 # 드리프트 확인
curl -X POST localhost:8000/scheduler/tick              # 자동 재학습 한 번 실행
curl -X POST localhost:8000/predict/degradation -H "Content-Type: application/json" -d '{"cell": 1}'
curl -X POST localhost:8000/train/classifier -H "Content-Type: application/json" -d '{"auto_promote": true}'
curl -X POST localhost:8000/train/anomaly -H "Content-Type: application/json" -d '{"auto_promote": true}'
curl -X POST localhost:8000/predict/anomaly -H "Content-Type: application/json" -d '{}'
curl -X POST localhost:8000/train/rul -H "Content-Type: application/json" -d '{"dataset": "synthetic", "auto_promote": true}'
```

## 환경변수

| 이름 | 기본값 | 뜻 |
| --- | --- | --- |
| `MODEL_DIR` | `/srv/models` | 모델 저장소 (볼륨 `mlops_models`) |
| `DATA_DIR` | `/srv/data` | 작업 기록, 피드백, 엣지 보고, Ren 데이터 (볼륨 `mlops_data`) |
| `DATA_SOURCE` | `gateway` | 학습·추정 데이터 출처. `gateway`(Gateway `/api/v1/datasets/export`) / `files`(합성 생성기·수집기 파일) / `demo`(작은 가짜, 테스트·개발용) |
| `TELEMETRY_DIR` | `{DATA_DIR}/telemetry` | `DATA_SOURCE=files`일 때 읽을 normalized_sample_v1 데이터 위치 |
| `GATEWAY_URL` | (빈 값) | API Gateway 루트 주소 (같은 Docker 네트워크면 `http://gateway:3000`). 있으면 서버 AI 결과 저장, 엣지 모델 승격 때 Gateway OTA 등록 |
| `GATEWAY_TOKEN`, `GATEWAY_TOKEN_HEADER` | (빈 값), `Authorization` | Gateway의 `MLOPS_API_TOKEN`과 같은 값. `Authorization: Bearer <토큰>`으로 보냄. 틀리면 401이 상태·응답에 그대로 남음. 값은 `.env`나 서버 비밀 파일로만 넣는다 |
| `GATEWAY_PAGE_LIMIT` | `10000` | export를 한 번에 받을 행 수 |
| `GATEWAY_LOOKBACK_DAYS` | `30` | 기간을 안 주면 지금부터 며칠 전까지 읽을지 |
| `GATEWAY_MAX_SAMPLES` | `30000` | 한 번에 받는 텔레메트리 최대 행 수 (약 110MB). 넘으면 오래된 쪽부터 여기까지만 쓰고 `truncated`. 0이면 제한 없음 |
| `DEVICE_ID` | (빈 값) | 서버 AI 결과를 저장할 기본 장비 ID (요청과 데이터에 장비 ID가 없을 때) |
| `PREDICT_INTERVAL_MIN` | `60` | 서버 AI(④→⑤, ⑥) 주기 실행(분). 0이면 끔 |
| `PREDICT_WINDOW_HOURS` | `2` | 서버 AI가 한 번에 읽는 최근 기간(시간) |
| `PREDICT_START_DELAY_S` | `120` | 컨테이너 시작 뒤 첫 서버 AI 실행까지 기다릴 시간(초) |
| `MONITOR_WINDOW_HOURS` | `3` | `GET /monitoring/residual`을 기간 없이 부를 때 읽을 최근 기간(시간, gateway일 때) |
| `RETRAIN_INTERVAL_MIN` | `0` | 자동 재학습 확인 주기(분). 0이면 끔 |
| `RETRAIN_WINDOW_HOURS` | `24` | 자동 재학습이 읽는 최근 기간(시간, gateway일 때) |
| `FEEDBACK_RETRAIN_THRESHOLD` | `20` | 라벨 정정이 이만큼 쌓이면 재학습 |

## 임시로 해둔 것 (팀 결정 후 바꿀 곳)

| 지금 | 나중에 | 바꿀 파일 |
| --- | --- | --- |
| 피드백·작업 기록·보정값·⑤ 입력 이력을 파일에 저장 | DB | `core/store.py`, `core/jobs.py` |
| 판정 임계값, 게이트 기준 | 리그 데이터로 결정 (⑤ 수명 끝 85%는 Ren 데이터로 정함) | `pipelines/residual.py`, `core/gate.py` |

## 다음 할 일

- [x] RTX 3090 PC에서 합성 run 400개로 ②③⑥ 학습·평가 (결과: `docs/results/2026-10-28_synth400_rtx3090.md`)
- [x] 리그 실측 데이터로 ②③⑥ 재학습·평가, 부하 측정 판정 추가 (결과: `docs/results/2026-11-11_measured.md`)
- [x] 실측으로 학습한 모델을 서버 저장소에 등록 (② v4, ③ v2, ⑥ v2, 부하 측정 판정 v1, 엣지 테스트 벡터 재현 확인)
- [x] 부하 측정 판정을 OTA 패키지·게이트에 넣기
- [x] Gateway 연결: 학습 데이터 `/api/v1/datasets/export`, 서버 AI 결과 `/api/v1/ai/results` (`core/gateway_client.py`, 실제 Gateway develop으로 확인)
- [x] 기본 데이터 소스를 `gateway`로 (코드·compose). 서버 AI 주기 실행, 보정값·배포 이력·오경보율을 Gateway로 (feat/spec-alignment)
- [ ] 운영 서버 compose에 `GATEWAY_URL=http://gateway:3000`, `GATEWAY_TOKEN` 설정 확인 (`/health`의 `gateway_configured`)
- [ ] 엣지 모델 시딩: `scripts/import_edge_models.py` (residual v5, classifier v3, load_esr v2)
- [x] Gateway PR #8 반영: Bearer 토큰, 엣지 모델 등록·배포 버전 지정(`core/deploy.py`), export의 diagnostics로 부하 측정 판정 학습
- [ ] 엣지 담당: `ai_prediction_v1`·`ota_deployment_v1`에 `model_name`, Gateway OTA(`/api/v1/ota/targets/{종류}`)로 받기
- [ ] ② 누설용 점수 (휴지 중 셀 간 전압 기울기)
- [ ] 하드웨어 담당과 확인: 운전 중에도 주기적으로 부하 측정을 하는지 (부하 측정 판정에 필요)
- [x] Ren 데이터 받기 → 사이클별 표 변환기 → ⑤ 학습·평가 (결과: `docs/results/2026-11-11_ren_rul.md`)
- [ ] ⑤ 모델을 서버 저장소에 등록 (lab-pc 저장소에는 등록됨)
- [ ] ⑤를 리그 셀에 쓰기 위한 보정 (④가 내는 상대 정전용량 추이를 ⑤ 입력 형식으로, 사이클 정의 맞추기)
- [ ] 엣지 담당에게 `edge_ref/`(②③ 추론, OTA 에이전트)와 테스트 벡터 형식 공유
- [ ] Gateway 담당에게 `docs/API.md`, `docs/openapi.json` 공유
- [ ] 피드백·엣지 보고·작업 기록을 DB로 옮길지 Gateway 담당과 정하기 (`core/store.py`)
- [ ] 서버 컨테이너 전체를 한 번에 띄우는 통합 compose를 어느 레포에 둘지 팀과 정하기
