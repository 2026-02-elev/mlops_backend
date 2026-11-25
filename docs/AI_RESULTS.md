# 서버 AI 결과 형식 (ai_result_v1)

MLOps 서버 AI(④ 열화 추세, ⑤ 잔여 수명, ⑥ 오토인코더)는 결과를 Gateway `POST /api/v1/ai/results`로 보낸다.
Gateway는 문서 전체를 `cellguard.ai_results.payload`(JSONB)에 저장한다. 웹 대시보드용 조회 API가 이 문서를 읽을 때 이 형식을 따른다.

- 만드는 곳: `app/core/gateway_client.py`의 `make_ai_result`, `app/routers/predict.py`
- 예시: [examples/](examples/) (리그 실측과 공개 데이터로 실제로 만든 결과. 배열은 앞 3개만 남김)
- Gateway 형식 검사: api-gateway `schemas/ai_result_v1.schema.json`과 `src/routes/aiResultRoutes.js`의 값 검사 (develop, PR #11).
  검사를 통과하지 않으면 Gateway가 400으로 거절하므로, MLOps는 통과하는 것만 보낸다 (아래 각 종류의 "보내는 규칙")

## 종류 구분

`payload.results.kind`로 구분한다. 결과 본문은 `results` 아래 같은 이름의 키에 있다. `results`에는 이 두 키만 있다.

| `results.kind` | 결과 위치 | 모델 | `model_version` |
| --- | --- | --- | --- |
| `degradation` | `results.degradation` | ④ 열화 추세 | `degradation-estimator-{MLOps 버전}` |
| `rul` | `results.rul` | ⑤ 잔여 수명 | `rul-{모델 버전}` |
| `anomaly` | `results.anomaly` | ⑥ 오토인코더 | `anomaly-{모델 버전}` |

- `result_id`는 `mlops-{kind}-{임의 20자}`다
- 조회 예: `WHERE payload->'results'->>'kind' = 'degradation'`

## 공통 (바깥 필드)

| 필드 | 자료형 | 설명 |
| --- | --- | --- |
| `schema_version` | string | `"ai_result_v1"` 고정 |
| `result_id` | string | 결과 ID. 같은 ID가 다시 오면 Gateway가 무시한다 |
| `run_id` | string 또는 null | Gateway 실험(run) ID. ④는 분석한 데이터가 실험 하나에서 왔을 때만 있고, 여러 실험에 걸치면 null. ⑤는 null. ⑥은 항상 있다 |
| `device_id` | string | 장비 ID |
| `model_version` | string | 위 표 |
| `analyzed_at` | string | 분석 시각 (UTC ISO 8601) |

## ④ degradation

`POST /predict/degradation` 한 번에 셀 하나를 분석한다. 그래서 셀마다 결과가 따로 쌓인다. 화면에는 `cell`별 최신 1건을 쓴다.

| 필드 | 자료형 | 단위·설명 |
| --- | --- | --- |
| `pack_id` | string | |
| `cell` | int | 1\~4 |
| `basis` | string | `relative_to_pack_mean`: 팩 전류가 없어서 팩 평균 대비 값 (지금 리그). `absolute`: 팩 전류로 절대값 계산 |
| `source` | string[] | 분석한 데이터의 출처 |
| `estimated_at` | string | 추정 시각 (ISO 8601) |
| `n_points` | int | 보낸 점의 전체 개수 (1 이상) |
| `latest` | object | 가장 최근 점 (아래 점 형식) |
| `points` | object[] | 최근 200개까지, 시간순 |

점 하나 (충전 또는 방전 구간 하나의 추정값):

| 필드 | 자료형 | 단위·설명 |
| --- | --- | --- |
| `start_at`, `end_at` | string | 그 충·방전 구간의 측정 시각 (UTC ISO 8601) |
| `regime` | string | `charge` / `discharge` |
| `cell` | int | 1\~4 |
| `rel_capacitance` | float | 팩 평균 대비 정전용량 비율, 평균 = 1.0. 지금 리그에서 차트의 주 값 |
| `rel_esr` | float 또는 null | 팩 평균 대비 내부저항 비율. 셀 평균 점프가 너무 작으면 null |
| `esr_jump_mv` | float | mV. 충·방전 전환 순간의 전압 점프 |
| `soh_pct` | float | %. `basis`가 `absolute`면 첫 점 대비 정전용량, `relative_to_pack_mean`이면 `rel_capacitance` × 100이라 건강도(SOH)가 아니다 |
| `esr_change_pct` | float 또는 null | %. 첫 점 대비 내부저항 변화 |
| `capacitance_f` | float 또는 null | F. 팩 전류가 있을 때만 (지금은 null) |
| `esr_ohm` | float 또는 null | Ω. 팩 전류가 있을 때만 (지금은 null) |
| `run_id`, `t_start`, `t_end` | string, float | MLOps 내부 구간 ID와 그 구간 시작부터 잰 초. 아래 "시각과 내부 ID" |

보내는 규칙: 측정 시각이나 `esr_jump_mv`가 없는 점(구간 앞뒤의 전환 순간이 기록에 없을 때)은 Gateway로 보내지 않는다.
`latest`와 `n_points`도 보낸 점 기준이다. 보낼 점이 없으면 결과를 저장하지 않는다 (`POST /predict/degradation` 응답의 `gateway.reason`).

## ⑤ rul

`POST /predict/rul`에 셀 하나의 열화 이력(`cycle`, `capacitance_f`, `esr_ohm`)과 `cell`(꼭 넣음), `pack_id`(비우면 `pack-01`)를 넣으면 결과가 생긴다.
④ 결과가 ⑤로 자동으로 넘어가지는 않는다. 서버에 운영 중인 ⑤ 모델이 없으면 409이고 결과도 저장되지 않는다.

| 필드 | 자료형 | 단위·설명 |
| --- | --- | --- |
| `pack_id` | string | 요청에 넣은 값 |
| `cell` | int | 1\~4. 요청에 넣은 값 |
| `rul_cycles` | int | 사이클. 남은 수명 |
| `interval_95` | [int, int] | 사이클. 95% 신뢰구간 [아래, 위] |
| `soh_pct` | float | %. 초기 정전용량 대비 |
| `esr_ratio` | float | 배. 초기 내부저항 대비 |
| `current_cycle` | float | 이력의 마지막 사이클 번호 |
| `unit` | string | `"cycles"` |
| `eol_soh` | float | 0.85. 정전용량이 초기의 85% 아래로 떨어지면 수명 끝 |

- 공개 슈퍼커패시터 데이터(Ren)로 학습한 모델이다. 리그 셀에 쓰려면 사이클 정의와 정전용량 기준을 맞추는 보정이 필요하다
- 대시보드 API 명세서 v0.1 4.6의 이름으로 내보낼 때: `remaining_cycles` ← `rul_cycles`, `confidence_interval` ← `interval_95` (`level` 0.95)

## ⑥ anomaly

정상 패턴으로 복원되지 않는 창(지금 운영 모델은 20초)을 이어 붙인 의심 구간 목록이다. 모델 중 가장 약해서 화면에는 "검토용 의심 구간"으로 보여 준다.
`POST /predict/anomaly` 한 번에 여러 실험을 분석해도 **실험(Gateway run)마다 결과를 1건씩** 보낸다. 바깥 `run_id`가 그 실험이다.

| 필드 | 자료형 | 단위·설명 |
| --- | --- | --- |
| `pack_id` | string | |
| `threshold` | float | 단위 없음. 의심으로 보는 복원 오차 기준 |
| `runs` | int | 그 실험에서 분석한 구간 수 |
| `n_segments` | int | 그 실험의 전체 의심 구간 수 (0이면 의심 구간 없음) |
| `truncated` | bool | true면 의심 구간이 100개를 넘어서 `max_error`가 큰 100개만 보낸 것 |
| `segments` | object[] | 의심 구간, 시간순 |

의심 구간 하나:

| 필드 | 자료형 | 단위·설명 |
| --- | --- | --- |
| `start_at`, `end_at` | string | 구간의 측정 시각 (UTC ISO 8601) |
| `max_error` | float | 단위 없음. 구간 안 최대 복원 오차. `threshold`보다 크다 |
| `suspect_cell` | int | 1\~4. 오차 비중이 가장 큰 셀 |
| `cell_share` | float[4] | 셀별 오차 비중 (합 1) |
| `run_id`, `t_start`, `t_end` | string, float | ④와 같음 |

보내는 규칙: Gateway run_id가 없는 데이터(가짜 데이터 등)와 측정 시각이 없는 의심 구간은 보내지 않는다.

## 시각과 내부 ID

- `start_at`, `end_at`은 측정 레코드의 `timestamp_utc`를 ms까지 적은 값이다 (예: `2026-11-18T14:25:10.223Z`)
- 점·구간 안의 `run_id`는 MLOps가 데이터를 나눈 구간의 ID다. Gateway 데이터는 `{Gateway run_id}#c{cycle_id}`, 예시 파일의 복합 고장 데이터셋은 `{세션}:e{에피소드}`이고, Gateway의 run_id와 다르다
- `t_start`, `t_end`는 그 구간 시작부터 잰 초다. 화면에는 `start_at`, `end_at`을 쓴다

## 바뀐 것

- 2026-11-25: `results.kind`, ④⑥의 `start_at`·`end_at`, ⑤의 `pack_id`·`cell`, ⑥의 `truncated`를 추가했다.
  ⑥이 100개를 고르는 방식을 앞에서부터에서 `max_error`가 큰 순으로 바꿨다 (보내는 순서는 시간순 그대로)
- 2026-11-25: Gateway 형식 검사(api-gateway PR #11)에 맞췄다. `results.source`를 뺐다 (`results`에 다른 키를 허용하지 않음).
  ④는 측정 시각과 `esr_jump_mv`가 있는 점만, ⑥은 실험마다 따로 보낸다. ⑤ 요청에서 `cell`이 필수가 됐다
