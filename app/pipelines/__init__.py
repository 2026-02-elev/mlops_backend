"""모델별 학습 파이프라인. 이름 → 학습 함수.

학습 함수는 params(dict)를 받아 {"model", "metrics", "input_spec", "data_range", "extra_files"}를 돌려준다.
여기에 없는 모델은 POST /train/{model}에서 501(미구현)을 받는다.
① 고정 임계값은 Nano 펌웨어 몫이라 여기 없다 (ADR-006). 평가 때 비교 기준(TRIP)으로만 쓴다.
④ 열화 추세는 학습이 아니라 추정이라 /predict/degradation에서 바로 계산한다.
"""
from app.pipelines import anomaly, classifier, load_esr, residual, rul

PIPELINES = {
    "residual": residual.train,       # ② 엣지 잔차 + EWMA (정상 데이터로 학습)
    "classifier": classifier.train,   # ③ 엣지 고장 분류기 (라벨 있는 데이터, PyTorch)
    "anomaly": anomaly.train,         # ⑥ 서버 오토인코더 (정상 데이터, PyTorch)
    "rul": rul.train,                 # ⑤ 잔여 수명 (Ren SCs 데이터, 코드 확인은 dataset=synthetic)
    "load_esr": load_esr.train,       # 엣지 부하 측정 ESR 판정 (Gateway diagnostics의 부하 측정, DATA_SOURCE=gateway)
}
