"""모델별 학습 파이프라인. 이름 → 학습 함수.

학습 함수는 params(dict)를 받아 {"model", "metrics", "input_spec", "data_range", "extra_files"}를 돌려준다.
여기에 없는 모델은 POST /train/{model}에서 501(미구현)을 받는다.
"""
from app.pipelines import residual, rul

PIPELINES = {
    "residual": residual.train,   # ② 엣지 잔차 모델 (정상 데이터로 학습)
    "rul": rul.train,             # ⑤ 잔여 수명 (Ren SCs 데이터, 코드 확인은 dataset=synthetic)
    # "classifier": ③ 고장 분류기 — 리그 고장 주입 데이터가 생기면
    # "anomaly": ⑥ 오토인코더 — 리그 정상 데이터가 쌓이면
    # ④ 열화 추세는 학습이 아니라 추정이라 /predict/degradation에서 바로 계산한다
}
