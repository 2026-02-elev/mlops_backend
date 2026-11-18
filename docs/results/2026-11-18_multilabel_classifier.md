# 복합 장애 지원 — 변경과 검증 (2026-11-18)

기존 softmax 분류기를 유지한 채, 모델 파일에 `classifier_type: "multilabel"`이 있을 때만 sigmoid 다중 레이블로 추론하게 했다.
이 문서는 코드 변경과 이 PC에서 돌린 확인이다. 라즈베리파이 실측도, 복합 장애 탐지율도 아니다.

## 데이터

작업 공간에 실측 번들(`all_observations.jsonl`, `ai_training_labels.csv`)은 없다.
코드의 라벨 스키마는 셀·시점당 정수 하나다.

| 위치 | 내용 |
| --- | --- |
| `app/core/telemetry.py` `_label_from_truth` | ESR, LEAK, HEAT 마스크를 `if / elif`로 읽어 클래스 하나만 남긴다 |
| `app/core/demo_data.py` | 한 셀, 한 종류만 마스크를 켠다 |
| `app/core/measured.py` `sample_label` | `injection_type` 하나와 셀 하나 |

한 셀에 두 고장을 동시에 적은 정답은 스키마상 불가능하다 (`can_represent_two_faults_on_one_cell: false`).
서로 다른 셀이 같은 시각에 고장인 행은 행렬로는 가능하지만, 데모 생성기는 그런 행을 만들지 않고 실측 파일은 여기에 없다.

따라서 아래를 구분한다.

| 구분 | 결과 |
| --- | --- |
| 디코더·로딩·OTA·결측·잘못된 설정의 코드 테스트 | 통과 (아래 명령) |
| 단일 장애로 분리된 가짜 특징에서 멀티레이블 학습 코드가 도는지 | 통과. 보류 집합 매크로 F1 하한 0.8. 실측이 아님 |
| 기존 softmax를 데모 데이터로 학습하고 OTA 테스트 벡터가 재현되는지 | 통과. `tests/test_api.py`의 기존 분류기 테스트 |
| 리그 단일 장애 성능 | 이번 변경에서 다시 재지 않음. README의 2026-11-11 숫자가 기존 softmax 결과다 |
| 복합 장애 실측 성능 | 미검증 |

멀티레이블 머리는 저장소에 등록하지 않았다. 학습 함수는 있고, 테스트가 메모리에서 작은 특징 행렬로 한 번 돌린 뒤 버린다.

## 반환 계약

- 기존 `probs`, `label`은 삭제하지 않았다
- `label`: 셀마다 대표 클래스 하나. 복합이면 요약이라 전체를 담지 못한다
- `labels`: 셀마다 탐지된 고장 전부. 없으면 `[]`. `normal`은 같이 나가지 않는다
- 기존 모델의 `probs`는 그대로 (4, 4) softmax
- 신규 모델의 `probs`는 (4, 3) 독립 확률이다. `probs_layout`이 `independent_faults`이고 `fault_probs`가 같은 배열이다
- 대표가 여러 개에서 갈릴 때 확률이 같으면 `esr` → `leak` → `heat`. 안전 순위가 아니다
- 클래스 문자열은 `esr`, `leak`, `heat`, `normal`

추론 REST 응답 스키마는 원래 없다. 분류기는 엣지 `update()`다.
`POST /train/classifier`의 URL, 메서드, 기존 필드는 그대로다. `classifier_head`만 선택 필드로 추가했다. 비우면 softmax다.
모르는 값이면 422다. 피드백 API의 `predicted`는 여전히 문자열 하나다.

OTA `expected`는 `probs`만 비교한다. 기존 패키지에 새 메타데이터가 없어도 softmax로 동작한다. 테스트 벡터에 `labels`를 넣지 않아 숫자 비교가 깨지지 않는다.

멀티레이블 메트릭에는 `val_macro_f1`을 넣지 않는다. 기존 게이트가 softmax F1과 비교하지 않게 하기 위해서다. `auto_promote`는 그 지표가 없어 승격하지 않는다.

## 안전

ADR-006을 유지한다. `update()` 결과에 경보, 트립, 릴레이, MOSFET, 임계값 변경 키가 없다.
테스트는 잔차 점수가 커져도 `ResidualScorer.threshold`가 그대로인지 확인한다.
① 고정 임계값 펌웨어는 수정하지 않았다.

## 테스트

```text
py -3 -m pytest -q -p no:cacheprovider tests/test_classifier_multilabel.py
py -3 -m pytest -q -p no:cacheprovider tests/test_models.py tests/test_api.py tests/test_measured.py tests/test_rul.py
```

| 명령 범위 | 결과 |
| --- | --- |
| `tests/test_classifier_multilabel.py` | 27개. 첫 실행에서 25개 통과, 2개는 테스트 기대값 오류(대문자 메타데이터의 대표 레이블, 너무 짧은 데모 길이)라 고친 뒤 그 2개만 다시 실행해 통과 |
| `tests/test_models.py` + 분류기 API 학습·OTA + 모르는 `classifier_head` | 12개 통과 (43.8초) |
| `tests/test_measured.py`, `tests/test_rul.py`, `tests/test_api.py`에서 위 분류기 학습 테스트만 제외 | 43개 통과, 1개 제외, 기존 `torch.load` 경고 1건 (227.9초) |

코드 테스트가 넣은 확률표로 확인한 반환 구조:

| 상황 | `labels` |
| --- | --- |
| 셀 1만 ESR | `[["esr"], [], [], []]` |
| 셀 1 ESR+LEAK | `[["esr", "leak"], [], [], []]` |
| 셀 1 ESR, 셀 2 LEAK, 셀 3 HEAT | `[["esr"], ["leak"], ["heat"], []]` |
| 셀 1 ESR+LEAK, 셀 2 LEAK+HEAT | `[["esr", "leak"], ["leak", "heat"], [], []]` |
| 세 고장 동시, 확률 동률 | `labels`는 셋 다, `label`은 `esr` |
| 모두 임계값 미만 | `[[], [], [], []]`, `label`은 `normal` |
| 확률이 임계값과 같음 | 그 고장을 포함 (`>=`) |

결측 전압으로 창이 채워지면 `None`이다. 잘못된 모델 설정은 `ClassifierConfigError`다.

## 이 PC에서의 크기와 지연

환경: Windows, CPython 3.12, NumPy 1.26.4. `py -3 -m scripts.bench_classifier`.
가중치는 시드 0의 임의 값이고 모양만 학습 내보내기와 같다. 특징 17 → 은닉 32 → 출력 4 또는 3.
같은 잔차 스텁을 붙여 JSON 바이트를 비교했다. 라즈베리파이 Zero 2 WH가 아니다.
`tracemalloc` 정점은 파이썬 할당량이지 프로세스 RSS가 아니다. 호출 400번의 한 차례 측정이라 1ms 안쪽 차이는 타이머 흔들림이 크다.

| | 단일 레이블 | 멀티레이블 | 차이 |
| --- | --- | --- | --- |
| 모델 JSON | 8608바이트 | 8423바이트 | −185바이트 |
| `mlp_forward` 중앙값 | 0.133ms | 0.146ms | +0.014ms |
| `mlp_forward` P95 | 0.329ms | 0.462ms | +0.133ms |
| 창이 찬 `update` 중앙값 | 2.055ms | 3.024ms | +0.969ms |
| 창이 찬 `update` P95 | 5.306ms | 4.208ms | −1.098ms |
| forward 할당 정점 | 6752바이트 | 6752바이트 | 0 |

마지막 층이 4출력에서 3출력으로 줄고, 임계값 같은 메타데이터가 조금 붙는다. 파일은 이 스텁 기준으로 멀티레이블이 약간 작다.
순전파 자체는 0.2ms 안쪽이다. 창 특징 계산이 `update`의 대부분이다. P95가 멀티레이블에서 더 낮게 나온 것은 머리가 더 싸다는 뜻이 아니라, 이 구간의 측정이 흔들린다는 뜻이다.
PyTorch는 엣지 파일에 없다.

## 바꾼 파일

| 파일 | 내용 |
| --- | --- |
| `app/edge_ref/classifier.py` | 메타데이터로 softmax / sigmoid를 나누고 `labels`를 디코딩한다. 특징 추출과 잔차 호출은 유지 |
| `app/pipelines/classifier.py` | 기본 학습은 유지. `head="multilabel"`일 때 BCEWithLogitsLoss, `pos_weight`, 검증 임계값 |
| `app/schemas.py` | `TrainRequest.classifier_head` 선택 필드 |
| `tests/test_classifier_multilabel.py` | 호환, 복합 장애 디코딩, 잘못된 설정, OTA, 안전, 단일 장애 학습 스모크 |
| `tests/test_api.py` | 기존 분류기 패키지가 4클래스 softmax인지, 모르는 head가 422인지 |
| `scripts/bench_classifier.py` | 이 PC에서 크기·지연 비교 |
| `README.md`, `docs/AI_MODELS.md`, `docs/API.md`, `docs/openapi.json` | 계약과 선택 필드 |
| `docs/MULTILABEL_FAULTS.md` | 사용 계약 |

게이트 정책, 잔차 추론, ① 펌웨어, OTA 에이전트의 비교 방식, `train_all`의 기본 머리는 바꾸지 않았다.

## 질문에 대한 답

- 기존 단일 레이블 모델은 그대로 동작하는가? 예. `classifier_type`이 없으면 softmax와 argmax다. 데모 학습 패키지의 클래스는 `normal, esr, leak, heat`이고 OTA는 `probs`만 맞춰 적용됐다.
- 한 셀에서 복수 장애를 반환할 수 있는가? 예. 멀티레이블 모델의 `labels[셀]`에 임계값을 넘긴 고장이 모두 들어간다. 이것은 디코더가 확률표를 그렇게 읽는지의 확인이고, 실측 탐지율은 아니다.
- 서로 다른 셀에서 여러 장애를 반환할 수 있는가? 예. 셀마다 따로 판정한다. 기존 softmax도 셀마다 `label`이 달랐고, `labels`는 그 목록이다.
- `label`과 `labels`는 각각 무엇을 의미하는가? `label`은 셀마다 대표 하나(없으면 `normal`). `labels`는 그 셀의 고장 전체(없으면 빈 목록)다.
- 기존 API 소비자가 영향을 받는가? 기존 URL, 필수 필드, `label`, softmax `probs`는 유지한다. 응답에 키가 늘고, 학습 요청에 선택 필드가 하나 생긴다. 멀티레이블 모델을 올리면 그 모델의 `probs`는 3열 독립 확률이다. `classifier_type`으로 구분한다.
- 기존 OTA 패키지와 호환되는가? 예. 메타데이터가 없으면 기존 경로다. 테스트 벡터는 계속 `probs`만 본다.
- 신규 멀티레이블 모델은 실제로 학습되었는가? 학습 코드는 단일 장애를 펼친 가짜 특징으로 테스트 중에 한 번 돌았다. 리그 데이터나 합성 400 run으로는 학습하지 않았고, 저장소에 등록하지 않았다.
- 복합 장애 실측 성능이 검증되었는가? 아니오.
- 모델 크기와 추론 지연은 얼마나 변했는가? 이 PC, 임의 가중치, 같은 잔차 스텁에서 JSON은 8608바이트에서 8423바이트로 185바이트 줄었다. 순전파 중앙값은 0.133ms에서 0.146ms다. Pi 실측이 아니다.
