# CellGuard MLOps API 명세 (v0.6.0)

학습, 모델 저장소, 배포 게이트, OTA 패키지, 서버 AI, 모니터링. 운영에서는 API Gateway를 통해서만 호출된다.

코드에서 자동 생성한 문서다. 손으로 고치지 말고 `python -m scripts.export_api`로 다시 만든다.

## 상태

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/health` | API Gateway와 Docker가 이 컨테이너가 살아 있는지 확인하는 경로. | - | 200 | - |

## 모델 저장소

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/models` | 저장된 모델 버전 목록. name을 주면 그 모델만. | - | 200 | - |
| `POST` | `/models/{name}/import` | 다른 곳(GPU PC)에서 학습한 모델 패키지(zip)를 새 버전으로 들인다. 형식은 OTA 패키지와 같다. | - | 201 | 400 |
| `GET` | `/models/{name}/production` | 지금 운영 중인 버전. 엣지 OTA 에이전트가 새 버전이 있는지 확인할 때 쓴다. | - | 200 | - |
| `GET` | `/models/{name}/{version}` | 한 버전의 manifest (단계, 체크섬, 성능, 입력 사양, 학습 데이터 범위, 게이트 판정). | - | 200 | - |
| `POST` | `/models/{name}/{version}/evaluate` | 게이트 판정만 해본다. 승격은 하지 않는다. | - | 200 | - |
| `POST` | `/models/{name}/{version}/promote` | 게이트를 통과하면 운영(production)으로 올린다. OTA로 엣지에 내려갈 대상이 된다. | - | 200 | 409 |
| `POST` | `/models/{name}/{version}/gateway-sync` | 운영 중인 엣지 모델을 Gateway OTA에 다시 등록·배포 지정한다 (승격 때 Gateway가 꺼져 있었던 경우). | - | 200 | 409 |
| `GET` | `/models/{name}/{version}/package` | OTA 패키지(zip). 응답 헤더 X-Package-SHA256으로 받은 파일이 깨지지 않았는지 확인한다. | - | 200 | - |

## 학습

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `POST` | `/train/{model}` | 학습을 시작하고 작업 ID를 바로 돌려준다. 진행 상황은 GET /train/jobs/{job_id}로 확인한다. | TrainRequest / null | 202 | 501 |
| `GET` | `/train/jobs` | 최근 학습 작업 목록 (최신순). | - | 200 | - |
| `GET` | `/train/jobs/{job_id}` | 학습 작업 하나의 상태. 끝나면 등록된 버전과 게이트 판정이 들어 있다. | - | 200 | - |

## 서버 AI

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `POST` | `/predict/degradation` | ④ 열화 추세: 충전·방전 구간별 정전용량·내부저항 추정. 팩 전류가 없으면 팩 평균 대비 상대값. | CellQuery | 200 | 404, 502 |
| `POST` | `/predict/rul` | ⑤ 잔여 수명: 한 셀의 열화 이력으로 남은 사이클 수와 95% 신뢰구간을 낸다. | RulRequest | 200 | 409 |
| `POST` | `/predict/anomaly` | ⑥ 오토인코더: 정상 패턴으로 복원되지 않는 구간을 검토용 의심 구간으로 낸다 (시작·끝·최대 오차·의심 셀). | PackQuery | 200 | 409, 404, 502 |

## 피드백

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `POST` | `/feedback` | 판정이 틀렸을 때 사람이 확인한 실제 상태를 받는다. | FeedbackIn | 201 | - |
| `GET` | `/feedback` | 쌓인 라벨 정정 목록. | - | 200 | - |

## 엣지 버전

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/edge/versions` | 팩·모델별로 지금 적용돼 있는 버전과 전체 보고 이력. | - | 200 | - |
| `POST` | `/edge/versions` | 엣지 OTA 에이전트가 적용 결과(적용 / 실패 / 되돌림)를 보고한다. | EdgeVersionReport | 201 | - |

## 운영

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/monitoring/residual` | 운영 중인 ② 모델의 최근 잔차 비율(드리프트)과 이상 판정률(오경보). | - | 200 | - |
| `GET` | `/scheduler` | 자동 재학습 설정과 마지막 실행 결과. | - | 200 | - |
| `POST` | `/scheduler/tick` | 재학습이 필요한지 지금 한 번 확인하고, 필요하면 학습 → 게이트 → 승격까지 실행한다. | - | 200 | - |

## 팩 보정

| 메서드 | 경로 | 설명 | 요청 본문 | 성공 | 그 외 응답 |
| --- | --- | --- | --- | --- | --- |
| `POST` | `/packs/{pack_id}/calibrate` | 이 팩의 정상 운전 데이터로 셀 이득(보정값)을 구해 저장한다. 셀이 건강할 때(리그 설치 직후) 실행한다. | - | 200 | - |
| `GET` | `/packs/{pack_id}/calibration` | 이 팩의 최신 보정값. 엣지 OTA 에이전트가 받아 간다. | - | 200 | 404 |

## 데이터 형식

### CellQuery

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `pack_id` | string |  |  |
| `cell` | integer |  | 셀 번호 1~4 |
| `start` | string / null |  |  |
| `end` | string / null |  |  |
| `device_id` | string / null |  | 결과를 Gateway에 저장할 장비 ID. 비우면 데이터의 장비 ID, 그것도 없으면 DEVICE_ID 설정 |

### EdgeVersionReport

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `pack_id` | string | 예 |  |
| `model` | string | 예 |  |
| `version` | string | 예 |  |
| `status` | applied / rolled_back / failed | 예 | applied: 적용 성공 / failed: 검증 실패로 적용 안 함 / rolled_back: 되돌림 (version은 되돌린 뒤의 버전) |
| `ts` | number | 예 |  |
| `detail` | string |  | 실패·롤백 이유 (체크섬 불일치, 테스트 벡터 불일치 등) |

### FeedbackIn

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `pack_id` | string | 예 |  |
| `cell` | integer | 예 | 셀 번호 1~4 (텔레메트리와 같음) |
| `ts` | number | 예 | 판정 시각 (epoch 초) |
| `predicted` | string | 예 |  |
| `corrected` | string | 예 | 사람이 확인한 실제 상태 |
| `note` | string |  |  |

### GateDecision

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `candidate` | string | 예 |  |
| `production` | string / null |  | 비교 대상이었던 운영 버전 |
| `metric` | string / null |  |  |
| `candidate_score` | number / null |  |  |
| `production_score` | number / null |  |  |
| `passed` | boolean | 예 |  |
| `reasons` | list[string] |  | 탈락 이유. 통과면 빈 목록 |
| `evaluated_at` | string | 예 |  |
| `forced` | boolean |  | 게이트 탈락인데 사람이 강제로 승격했는지 |
| `note` | string / null |  | 참고 사항. 학습 데이터 종류가 운영 버전과 달라 비교를 건너뛴 경우 등 |

### Manifest

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `name` | string | 예 |  |
| `version` | string | 예 |  |
| `stage` | draft / production / archived |  |  |
| `sha256` | string | 예 | model.json의 SHA-256 |
| `size_bytes` | integer | 예 |  |
| `created_at` | string | 예 |  |
| `promoted_at` | string / null |  |  |
| `metrics` | object |  |  |
| `input_spec` | object |  | 채널 순서, 샘플링 주기 등. 엣지 코드와 반드시 같아야 한다 |
| `data_range` | object |  | 어떤 데이터로 학습했는지 (팩, 기간, 샘플 수, 출처) |
| `files` | object |  | 패키지에 들어가는 파일별 SHA-256. 엣지가 OTA 적용 전에 검증한다 |
| `gate` | GateDecision / null |  |  |
| `gateway` | object / null |  | 운영 승격 때 Gateway OTA에 등록·배포 지정한 결과 (엣지 모델만) |

### ModelList

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `models` | list[Manifest] | 예 |  |

### PackQuery

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `pack_id` | string |  |  |
| `start` | string / null |  |  |
| `end` | string / null |  |  |
| `device_id` | string / null |  | 결과를 Gateway에 저장할 장비 ID. 비우면 데이터의 장비 ID, 그것도 없으면 DEVICE_ID 설정 |

### RulRequest

한 셀의 열화 이력. 보통 ④ 열화 추세 결과를 그대로 넣는다.

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `cycle` | list[number] | 예 | 사이클 번호 (오름차순) |
| `capacitance_f` | list[number] | 예 | 사이클별 정전용량 (F) |
| `esr_ohm` | list[number] | 예 | 사이클별 내부저항 (Ω) |
| `pack_id` | string / null |  | 이력의 팩 ID. 결과에 그대로 적는다 |
| `cell` | integer / null |  | 이력의 셀 번호 1~4. 결과에 그대로 적는다 (대시보드가 셀별로 보여 줌) |
| `device_id` | string / null |  | 결과를 Gateway에 저장할 장비 ID. 비우면 DEVICE_ID 설정 |

### TrainJob

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `job_id` | string | 예 |  |
| `model` | string | 예 |  |
| `status` | queued / running / succeeded / failed | 예 |  |
| `trigger` | string |  | manual(사람) / scheduler(자동 재학습) |
| `created_at` | string | 예 |  |
| `finished_at` | string / null |  |  |
| `version` | string / null |  | 학습이 끝나 등록된 모델 버전 |
| `promoted` | boolean / null |  | auto_promote일 때 승격됐는지 |
| `gate` | GateDecision / null |  |  |
| `error` | string / null |  |  |

### TrainRequest

| 필드 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `pack_id` | string |  | 학습 데이터를 가져올 팩 |
| `start` | string / null |  | 학습 구간 시작. 비우면 데이터 소스 기본값 |
| `end` | string / null |  |  |
| `auto_promote` | boolean |  | 학습이 끝나면 게이트를 거쳐 통과 시 바로 운영으로 승격 |
| `dataset` | ren / synthetic / null |  | ⑤ 잔여 수명 학습 데이터. ren(기본, Ren SCs) / synthetic(코드 확인용 가짜 곡선) |
| `use_current` | boolean / null |  | ② ③에서 팩 전류(INA219)를 입력으로 쓸지. 기본 false (INA219 미확보) |
| `pack_normalized` | boolean / null |  | ② 팩 보정 모델로 학습할지. 리그마다 POST /packs/{pack_id}/calibrate로 구한 보정값과 함께 쓴다 |
| `classifier_head` | single_label / multilabel / null |  | ③ 고장 분류기만 사용. 비우면 single_label(기존 softmax 4클래스, argmax). multilabel은 ESR/LEAK/HEAT 독립 sigmoid. 복합 장애 실측 성능은 검증되지 않았고, val_macro_f1을 넣지 않아 기존 게이트로는 승격되지 않는다 |
