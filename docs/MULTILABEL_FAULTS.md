# ③ 복합 장애 (멀티레이블)

고장 분류기는 진단만 한다. 한 셀에 고장이 여러 개 있거나, 셀마다 다른 고장이 있어도 `labels`로 돌려준다.
기본 학습과 이미 배포된 모델은 예전과 같이 셀마다 클래스 하나다.

클래스 이름은 기존 API와 같다. `normal`, `esr`, `leak`, `heat`.
요청 예시의 `ESR`은 이 문자열 `esr`이다. 모델 파일에 `ESR`이라고 적어도 응답은 `esr`로 맞춘다.

## 어떤 모델을 쓰나

모델 JSON의 `classifier_type`으로 갈린다. 키가 없으면 기존 모델이다.

| | 기존 | 멀티레이블 |
| --- | --- | --- |
| `classifier_type` | 없음, `single_label`, `softmax` | `multilabel` |
| 활성화 | softmax | sigmoid. 키가 없거나 다른 값이면 오류 |
| 클래스 | `normal`, `esr`, `leak`, `heat` | `esr`, `leak`, `heat` |
| 판정 | argmax 하나 | 고장마다 파일의 `thresholds` 이상 |
| `probs` | (셀 4, 클래스 4), 합이 1 | (셀 4, 고장 3), 합이 1이 아님 |
| `probs_layout` | `softmax_classes` | `independent_faults` |

임계값이 파일에 없으면 0.5로 채우지 않는다. 모르는 `classifier_type`, 출력 개수 불일치, `normal`을 sigmoid 클래스에 넣은 경우도 오류다.
`representative_priority`를 파일에 적으면 `["esr", "leak", "heat"]`와 같아야 한다. 다른 순서면 오류다.

## 반환

`FaultClassifier.update(step)`은 창이 차기 전이나 잔차가 유효한 줄이 부족하면 `None`이다. 그 외에는 진단 dict다.

```python
{
    "probs": probs,                 # 단일 레이블: softmax. 멀티레이블: 독립 확률
    "label": ["esr", "normal", "normal", "normal"],
    "labels": [["esr"], [], [], []],
    "classifier_type": "single_label",   # 또는 "multilabel"
    "probs_layout": "softmax_classes",   # 또는 "independent_faults"
    "is_multi_fault": [False, False, False, False],
}
```

멀티레이블만 다음을 더한다.

- `fault_probs`: `probs`와 같은 배열. ESR, LEAK, HEAT 독립 확률이라는 뜻의 이름이다
- `thresholds`: 그 추론에 쓴 임계값

`label`은 셀마다 대표 하나다.

- 탐지된 고장이 없으면 `normal`
- 하나면 그 고장
- 여러 개면 그중 확률이 가장 큰 것
- 확률이 같으면 `esr`, 그다음 `leak`, 그다음 `heat`

이 순서는 softmax의 argmax가 동률일 때 앞쪽 클래스를 고르는 것과 맞춘 고정 규칙이다.
심각도 순위가 아니고, 복합 장애 데이터로 검증한 규칙도 아니다. `label`만 보면 나머지 고장을 잃는다.

`labels`가 셀의 고장 전체다. 고장이 없으면 `[]`. `normal`은 다른 고장과 같이 들어가지 않는다.
목록 순서는 모델 `classes` 순서다. 확률 순서가 아니다.

예시 구조 (탐지 성능이 아니다. 디코더에 넣은 확률표의 결과다):

```json
{ "labels": [["esr", "leak"], ["leak", "heat"], [], []] }
```

기존 코드가 `result["label"]`만 읽으면 대표값으로 예전과 같이 동작한다.
복합 장애는 `result["labels"]`를 본다. `probs`의 뜻은 `classifier_type`과 `probs_layout`으로 구분한다.
기존 4클래스 softmax를 3열 독립 확률로 바꿔 넣지 않는다.

## 학습

기본 `POST /train/classifier`와 `train_on(runs)`는 softmax다. 게이트 지표 `val_macro_f1`도 그대로다.

멀티레이블은 본문에 선택 필드를 넣는다.

```json
{ "classifier_head": "multilabel" }
```

오프라인은 `classifier.train_on(runs, head="multilabel")`.
`scripts/train_all.py`는 보고서를 4클래스 혼동행렬로 만들므로 기본 머리를 바꾸지 않는다.

손실은 `BCEWithLogitsLoss`다. `pos_weight`는 학습 행의 음성 수 / 양성 수이고, `class_weight="sqrt"`면 그 제곱근이다.
양성이 없는 고장의 가중치는 1이고, 임계값은 0.5로 두되 `tuned: false`로 남긴다.
가중치는 임계값 0.5에서 검증 매크로 F1이 가장 좋은 시점이다. 그 다음 같은 검증 창에서 고장마다 F1이 최대인 임계값을 고른다.
동점이면 더 높은 임계값이다. 검증 집합이 비어 학습 집합을 대신 쓰면 `threshold_selection.split`에 적는다.

이 점수는 `metrics.single_fault_val`에 있고 `val_macro_f1` 키는 넣지 않는다.
기존 게이트가 softmax F1과 숫자를 비교하지 않게 하기 위해서다. `auto_promote`는 그래서 승격하지 않는다.

## 데이터

정답은 셀·시점당 정수 하나다. `0` 정상, `1` esr, `2` leak, `3` heat.

- 합성 `truth.jsonl`은 ESR, LEAK, HEAT 마스크를 `if / elif`로 읽어 하나만 남긴다
- 데모 생성기는 한 셀에 고장 종류를 하나만 켠다
- 실측 `ai_training_labels.csv`의 `injection_type`도 샘플마다 하나다

그래서 한 셀의 ESR+LEAK 정답을 저장할 자리가 없다. 멀티레이블 학습은 그 정수 하나를 비트 하나로 펼친다.

2026-11-21 실측 복합 고장 데이터셋(`app/core/fault_dataset.py`)은 run에 셀별 multi-hot `label_multi` (T, 4, 3)를 붙인다.
run에 이 값이 있으면 멀티레이블은 그 multi-hot을 그대로 정답으로 쓰고(`metrics.multi_fault_measured: true`),
softmax는 한 셀에 고장이 둘 이상인 창을 학습에서 뺀다. 결과는 [results/2026-11-23_fault_dataset.md](results/2026-11-23_fault_dataset.md).
그 데이터로는 leak·heat 임계값을 엣지 판정 재생(3창 연속 확정)의 val 에피소드 매크로 F1로 다시 고른다
(`edge_replay.tune_multilabel_thresholds`, `threshold_selection.episode_tuning`).
서로 다른 셀의 동시 고장은 라벨 행렬로는 표현할 수 있지만, 이 작업 공간에는 실측 번들이 없고 데모 생성기도 한 셀만 고장난다.
단일 장애 샘플을 이어 붙인 것을 복합 장애 실측이라고 부르지 않는다.

## 안전 (ADR-006)

반환 키는 진단뿐이다. `probs`, `label`, `labels`, `classifier_type`, `probs_layout`, `is_multi_fault`, 그리고 멀티레이블의 `fault_probs`, `thresholds`.
② 잔차의 임계값, 경보, ① 트립, 릴레이, MOSFET을 바꾸거나 끄지 않는다.
분류 결과가 위험 판정을 취소하는 입력이 되어서는 안 된다.

## OTA

테스트 벡터의 `expected`는 예전과 같이 `probs`만 있다. 에이전트는 그 키만 숫자로 비교한다.
`labels`를 기대값에 넣으면 숫자 비교가 깨지므로 넣지 않는다. 레이블 디코딩은 단위 테스트가 담당한다.
`classifier_type`이 없는 기존 패키지는 softmax로 로드된다.

엣지 추론 파일은 numpy만 쓴다. 학습 PC에만 PyTorch가 있으면 된다.
