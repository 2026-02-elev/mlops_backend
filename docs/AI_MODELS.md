# AI 모델 ①\~⑥

아키텍처 명세서(SAD v0.1) 4.3 AI 모델 배치를 구현한 내용이다. 처음이면 [GUIDE](GUIDE.md)의 MLOps 개념부터 본다.

| 모델 | 위치 | 이 레포에서 | 학습 데이터 |
| --- | --- | --- | --- |
| ① 고정 임계값 | 엣지 Nano 펌웨어 | 만들지 않음. 펌웨어(`arudino-firmware`) 몫이고 AI가 바꿀 수 없다 (ADR-006). ②③⑥ 평가 때 비교 기준(TRIP)으로만 쓴다 | — |
| ② 잔차 + EWMA | 엣지 Pi Zero 2 WH | `pipelines/residual.py` 학습, `edge_ref/residual.py` 추론 | 정상 run (라벨 불필요) |
| ③ 고장 분류기 | 엣지 Pi Zero 2 WH | `pipelines/classifier.py` 학습(PyTorch), `edge_ref/classifier.py` 추론(numpy) | 라벨 있는 run |
| ④ 열화 추세 | 서버 | `pipelines/degradation.py` 추정 (학습 없음) | — |
| ⑤ 잔여 수명 | 서버 | `pipelines/rul.py` (가우시안 프로세스) | Ren SCs 공개 데이터 (113셀, `scripts/ren_to_cycles.py`로 변환) |
| ⑥ 오토인코더 | 서버 | `pipelines/anomaly.py` (PyTorch) | 정상 run |

## 입력 데이터

모든 모델이 팀 공통 텔레메트리 형식 `normalized_sample_v1` 하나만 읽는다 (`core/telemetry.py`).
수집기(`data-collector`, 실측)와 합성 생성기(`data-generator`)가 같은 형식을 쓰므로, 지금 합성 데이터로 만든 코드가 실측 데이터에도 그대로 돈다.

- 1초에 한 줄, 셀 번호 1\~4
- 측정 못 한 값은 null + 품질 표시 → NaN으로 읽고 0으로 채우지 않는다
- 합성 데이터의 정답(`truth.jsonl`)은 **라벨로만** 쓰고 입력에는 쓰지 않는다
- train/val/test는 run 단위로 나눈다 (`run_id` 해시, 70/15/15). 같은 run이 학습과 평가에 섞이지 않는다

지금 하드웨어 상황을 그대로 반영했다.

| 상황 | 대응 |
| --- | --- |
| INA219 미구매 → 팩 전류 null | ②③은 기본적으로 전류를 안 쓴다 (`use_current=false`). ④는 전류 없이 상대 정전용량을 낸다 |
| 밸런싱 회로·부하 PWM 없음 | 입력에서 뺐다. 운전 상태는 충·방전 명령으로 판단 |
| 온도가 상온에서 포화 (null) | 온도는 유효할 때만 쓴다. 과열 판정은 온도 센서 수정이 전제 |
| 내부저항은 전류가 흐를 때만 보임 | 충·방전 중 측정과 상태 전환 순간의 점프로 본다 |

## 모델별 설계

### ② 잔차 + EWMA — 셀 간 비교

직렬이라 네 셀에 같은 전류가 흐른다. 그래서 셀 k의 전압 변화는 다른 셀들의 평균 변화로 거의 설명되고, 전류를 몰라도 된다.

```math
\Delta V_k = a \cdot \overline{\Delta V}_{\text{others}} + c \cdot V_{k,\text{prev}} + e \quad (+\; b \cdot I + d \cdot \Delta I)
```

- 계수는 운전 상태(휴지·충전·방전·전환)마다 따로 맞춘다 (ADR-006 "운전 상태별 정상 모델")
- 잔차를 상태별 표준편차로 나눈 z를 EWMA로 쌓아 점수를 만든다. 온도가 유효하면 (셀 - 다른 셀) 온도 점수도 같이 본다
- EWMA는 두 개다. 빠른 것(λ 0.01\~0.1)은 내부저항 삽입 같은 급변을, 느린 것(λ_slow 0.005, 시정수 약 200초)은 누설처럼 천천히 쌓이는 편차를 본다
- λ와 임계값은 데이터로 고른다: 임계값 = max(4, 정상 val run 최대 점수 × 1.2), 그중 val 고장 탐지율이 가장 높은 조합
- 셀마다 정전용량이 조금씩 달라서, 그 팩의 정상 데이터로 맞춰야 한다. 리그를 바꾸면 그 리그의 정상 데이터로 다시 학습하거나, 아래 팩 보정을 쓴다

#### 팩 보정 (`pack_normalized`)

같은 전하가 들어가도 정전용량이 작은 셀은 더 많이 변한다. 이 비율(셀 이득)을 리그마다 한 번 구해 두면, ② 모델 하나를 여러 리그에 쓸 수 있다.

```math
g_k = \frac{1/r_k}{\operatorname{mean}_{j \ne k}(1/r_j)}, \quad r_k = \text{상대 정전용량 (④와 같은 방법, 전류 불필요)}
```

- 보정 모델은 셀의 전압 변화를 \(g_k\)로 나눠 '평균 셀' 기준으로 바꾼 뒤 판단한다 (`pipelines/calibration.py`, `edge_ref/residual.py`)
- 리그 설치 직후(셀이 건강할 때) 정상 충·방전 2구간 이상으로 `POST /packs/{pack_id}/calibrate` → 엣지는 `OtaAgent.update_calibration()`으로 받아 저장한다. 모델을 바꾸거나 되돌려도 보정값은 그대로다
- 보정 모델의 OTA 테스트 벡터에는 학습 때 쓴 보정값이 같이 들어 있어서, 엣지가 같은 조건으로 검증한다
- 학습: `POST /train/residual {"pack_normalized": true}`, 오프라인은 `train_all --pack-normalized`
- 평가: 고장 이벤트 탐지율·지연, 정상 run 오경보율, 같은 이벤트에서 ① TRIP이 잡았는지

### ③ 고장 분류기 — 60초 창, 셀별 특징 17개

특징은 모두 "그 셀 - 다른 셀" 기준이라 셀 1\~4가 같은 가중치를 쓴다 (`edge_ref/classifier.py`의 `FEATURES`).

| 고장 | 주로 보는 특징 |
| --- | --- |
| 내부저항 증가 | 충·방전 중 (셀 - 다른 셀) 전압 차이, 전환 순간 점프, ② z의 최소·최대 |
| 누설 | 휴지 중 (셀 - 다른 셀) 전압 기울기, z 평균 |
| 과열 | 다른 셀 대비 온도, 창 안 온도 상승 |

- 기본 모델: 특징 17 → 은닉 32 (ReLU) → 4 클래스 softmax. `POST /train/classifier`에 `classifier_head`를 비우면 이 모델이다
- 선택 모델: 같은 특징에서 ESR·LEAK·HEAT 3출력 sigmoid (`classifier_head: "multilabel"`). 한 셀에 고장을 여러 개 낼 수 있다. 계약은 [복합 장애](MULTILABEL_FAULTS.md)
- 학습 라벨은 셀·시점당 정수 하나다. 멀티레이블 학습은 그 정답을 비트로 펼친 것이다. 복합 장애 실측 성능은 아직 없다
- 두 머리 모두 PyTorch로 학습하고 가중치를 JSON으로 내보내 엣지는 numpy로 순전파만 한다 (ADR-011). Pi에 PyTorch가 필요 없다
- 분류기 패키지 안에 z 계산용 ② 계수가 같이 들어 있어서, ②가 새 버전이 돼도 ③은 그대로 동작한다
- 클래스 불균형은 손실 가중치로 맞춘다. softmax는 val 매크로 F1, sigmoid는 임계값 0.5에서의 고장별 F1로 조기 종료한 뒤 검증 창으로 임계값을 고른다
- `classifier_type`이 없는 기존 파일은 softmax + argmax다. 모순된 설정은 추측하지 않고 오류다
- 결과는 진단 정보다. ②의 위험 판단을 취소하거나 ① 보호·릴레이·MOSFET·안전 임계값을 바꾸지 못한다 (ADR-006)

### ④ 열화 추세 — 전류 없이 상대 정전용량

한 충·방전 구간 동안 네 셀에 같은 전하가 들어가므로 `C_k / 평균 C = 평균 ΔV / ΔV_k`.
팩 전류가 있으면 `C = ∫I dt / ΔV`로 절대값도 낸다. 합성 데이터에서는 실제 정전용량(manifest 파라미터)과 비교해 오차를 잰다.

### ⑥ 오토인코더 — 서버, 정상 패턴 복원

60초 창(셀별 상대 전압 변화, 팩 전압 변화, 충·방전 명령, 상대 온도)을 128 → 32 → 128로 압축했다 복원한다.
정상 val 창 오차의 99.5 백분위 × 1.1을 넘는 구간을 검토용 의심 구간으로 낸다 (`POST /predict/anomaly`).
라벨 없이 학습하므로 학습하지 않은 유형의 이상도 잡을 수 있다. 합성 라벨로 AUROC와 종류별 탐지율을 같이 잰다.

### ⑤ 잔여 수명 — Ren 공개 데이터

정전용량이 초기의 85% 아래로 떨어지는 사이클을 수명 끝으로 보고 남은 사이클 수와 95% 구간을 낸다 (가우시안 프로세스 회귀).
입력은 정전용량 비율, 최근 200사이클 기울기, 내부저항 비율과 기울기, 현재 사이클이다.

- 데이터: figshare "SCs" (113셀, 1.0 V와 2.7 V 사이 정전류 1만 사이클, CC BY 4.0). 원본 xls를 `scripts/ren_to_cycles.py`로 `cycles.csv`(열: `cell_id, cycle, capacitance_f, esr_ohm`)로 바꾼다
- 수명 끝 85%: 흔히 쓰는 80%는 113개 중 5개만 1만 사이클 안에 도달해서 학습할 수 없다. 88% 이상은 처음 1,000사이클의 빠른 감소를 수명 끝으로 잡는다
- 1만 사이클 안에 85%에 닿지 않은 셀은 수명 끝을 log10(사이클) 직선으로 외삽해서 학습에 넣는다 (빼면 건강한 셀의 수명을 짧게 본다)
- 학습·평가: `MODEL_DIR=... python -m scripts.train_rul --cycles <cycles.csv> --register` (셀 단위 5겹 교차검증, 배치 단위 검증, 기준선 비교)

결과: 셀 단위 교차검증 평균 오차 650 사이클 (기준선 1,539와 1,633), 95% 구간 포함률 94.9%. 자세히는 [Ren 결과](results/2026-11-11_ren_rul.md).
실험실 시험 데이터라 우리 리그 셀에 바로 쓰려면 사이클 정의와 정전용량 기준을 맞추는 보정이 필요하다.

### 부하 측정 내부저항 판정 — 엣지, 실측에서 추가

내부저항 증가는 전류가 흐를 때만 보인다. 실측 1초 텔레메트리는 대부분 휴지라 ②③으로는 거의 안 잡힌다.
Nano가 짧게 건 부하 중 셀 전압(CGP)과 직전 휴지 전압(CGT)의 차이를 셀끼리 비교한다 (`app/edge_ref/load_check.py`).
정상 부하의 셀별 평균·표준편차로 정규화한 z가 임계값(최소 4)을 넘으면 그 셀을 의심한다. 학습은 `app/pipelines/load_esr.py`.
저장소·게이트·OTA에서는 모델 이름 `load_esr`이다. 게이트: val 내부저항 주입 cycle 탐지율 0.5 이상, 정상 부하 경보 비율 5% 이하.
엣지 OTA 에이전트는 테스트 벡터의 `{v_rest, v_load}`를 `LoadEsrCheck.check()`에 넣어 검증한다.

## 실측 데이터로 학습하기

수집기 export 번들(`all_observations.jsonl`, `ai_training_labels.csv`, `all_loaded_observations.jsonl`)을 그대로 넣는다.
읽는 규칙(라벨·제외·cycle 단위 run·시간 순 분할)은 `app/core/measured.py` 맨 위에 적었다.

```bash
python -m scripts.train_all --data <번들 폴더> --out reports
```

번들이면 실측 기본값이 자동으로 붙는다: ② 온도 `temp_mode=rise`, ③⑥ 창 20초·간격 1초, ③ 클래스 가중치 `sqrt`,
⑥ 온도 채널도 창 시작 대비, 부하 측정 내부저항 판정과 ④ 반복성. 이유와 결과는 [실측 결과](results/2026-11-11_measured.md).

②는 실측에서 과열을 맡으므로(내부저항 증가는 부하 측정 판정, 누설은 ③) λ 선택과 게이트 지표 `val_event_recall`을 과열 이벤트로만 계산한다
(`target_classes`, 전체 탐지율은 `val_event_recall_all`에 따로 남김).

서버로 올리기:

```bash
MODEL_DIR=models_measured python -m scripts.train_all --data <번들 폴더> --register --promote   # GPU PC
python -m scripts.upload_models --model-dir models_measured --server http://<서버>:8000 --promote
python -m scripts.check_deploy                                                                  # 서버에서 엣지 검증 재현
```

서버의 운영 버전이 합성 데이터로 학습한 것이면, 게이트는 지표를 직접 비교하지 않고 절대 기준만 본다 (`gate.note`).

## 학습 데이터 만들기 (합성)

팀 생성기의 예제 설정은 기능 확인용이라 run이 27개뿐이다. `scripts/make_synthetic_config.py`가 같은 회로 파라미터로 무작위 run을 많이 만든다.

- 정상 40% / 내부저항 증가 20% / 누설 20% / 과열 20%
- 고장 셀·시작 시각·지속 시간·초기 전압·충방전 길이를 run마다 무작위
- 셀 정전용량은 셀마다 조금씩 다르게 고정 (실제 리그처럼 팩 하나). `--vary-cells`면 run마다 새로 뽑는다 (팩이 매번 바뀌는 더 어려운 조건)
- `--sensor revised`(기본): 가상으로 고친 온도 회로라 과열 포함. `--sensor as_built`: 지금 회로 그대로라 과열 제외

## RTX 3090 PC에서 학습하기

```bash
# 1. 코드 받기
git clone https://github.com/2026-02-elev/mlops_backend.git
git clone https://github.com/2026-02-elev/data-generator.git
cd mlops_backend

# 2. 환경 (conda 예시). PyTorch는 pytorch.org에서 CUDA 버전 설치 명령을 확인한다
conda create -n cellguard python=3.12 -y
conda activate cellguard
pip install -r requirements.txt -r requirements-dev.txt pyyaml
pip install torch --index-url https://download.pytorch.org/whl/cu<버전>   # 드라이버에 맞는 CUDA 버전을 pytorch.org에서 확인
pip install -e ../data-generator

# 3. 합성 데이터 만들기 (run 400개, 약 10~15분)
python scripts/make_synthetic_config.py --base ../data-generator/examples/example_scenarios.yaml --out synth_ml.synth.yaml --runs 400
cg-sim validate-config --config synth_ml.synth.yaml
cg-sim generate --config synth_ml.synth.yaml --out data/telemetry/synth_ml --no-emit-uart

# 4. 학습·평가 → reports/<시각>/report.md
python -m scripts.train_all --data data/telemetry/synth_ml

# 5. 모델 저장소(models/)에 등록하고 게이트를 통과하면 운영 승격
MODEL_DIR=models python -m scripts.train_all --data data/telemetry/synth_ml --register --promote

# 6. MLOps 서버로 올리기 (서버가 다시 체크섬 확인 → 새 버전 등록 → 게이트 → 운영 승격)
python -m scripts.upload_models --model-dir models --server http://<서버 주소>:8000 --promote
```

서버에 네트워크로 닿지 않으면 `models/` 폴더를 서버 쪽 컴퓨터로 옮긴 뒤 거기서 6번을 `--server http://localhost:8000`으로 실행한다.
올라간 ②③은 서버의 OTA 패키지로 엣지에 내려가고, ⑥은 `/predict/anomaly`에서 바로 쓰인다.
서버 버전 번호는 서버 저장소 기준으로 새로 붙고, 원래 버전은 manifest의 `data_range.imported_from`에 남는다.

`--use-current`를 붙이면 ②③이 팩 전류를 입력으로 쓴다 (INA219를 사게 되면 비교용).
③과 ⑥은 GPU가 있으면 자동으로 GPU에서 학습한다. 모델이 작아서 CPU로도 몇 분이면 끝난다.

## 서버 API

| 경로 | 내용 |
| --- | --- |
| `POST /train/residual`, `/train/classifier`, `/train/anomaly` | 학습 (본문 `{"use_current": false, "auto_promote": true}`) |
| `GET /models/{name}/{version}/package` | ②③ OTA 패키지 (테스트 벡터 포함) |
| `POST /predict/degradation` | ④ (본문 `{"cell": 1}`) |
| `POST /predict/anomaly` | ⑥ 의심 구간 목록 |
| `POST /predict/rul` | ⑤ |

서버의 학습 데이터는 `DATA_SOURCE=files`, `TELEMETRY_DIR=<합성 데이터 경로>`로 정한다. 기본은 `gateway`(Gateway export)이고, `demo`는 테스트용 작은 가짜 데이터다.

## 한계

- 합성 데이터 결과는 실측이 아니다. 방법과 파이프라인 확인용이고, 최종 판단은 리그 데이터로 한다 (ADR-008)
- 과열은 온도 센서 수정, 전류를 쓰는 변형은 INA219 확보가 전제다
- 지금 시운전 펌웨어(0.1.6)는 MOSFET을 끈 뒤에만 측정해서 내부저항 증가가 보이지 않을 수 있다. 정규 펌웨어의 부하 중 측정 여부를 하드웨어 담당과 확인해야 한다 (SAD 10.4)
- 게이트 기준값(탐지율 0.5, 오경보 시간당 1회, F1 0.5, AUROC 0.6)은 자리값이다
