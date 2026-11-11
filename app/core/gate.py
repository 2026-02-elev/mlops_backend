"""배포 판단 게이트. 새 버전이 지금 운영 버전보다 나을 때만 운영으로 올린다.

모델마다 정책이 있다.
  metric           비교할 지표 (manifest["metrics"]의 키)
  lower_is_better  낮을수록 좋은 지표인지
  limit            절대 기준. 이보다 나쁘면 운영 버전과 상관없이 탈락
  min_improvement  운영 버전보다 이 비율 이상 나아야 통과 (0이면 같거나 나으면 통과)
  constraints      함께 지켜야 하는 다른 지표 {지표: (">=" 또는 "<=", 기준)}. 하나라도 어기면 탈락

판정 결과는 후보 버전의 manifest["gate"]에 기록해서 나중에 왜 승격됐는지 추적할 수 있게 한다.
기준값은 합성 데이터 기준으로 잡은 자리값이라 리그 데이터가 나오면 다시 정한다.

운영 버전과 학습 데이터 종류(합성 / 실측)가 다르면 지표를 직접 비교할 수 없다 (예: 합성 val F1과 실측 val F1).
이때는 운영 버전과의 비교를 건너뛰고 절대 기준과 constraints만 보며, 그 사실을 decision["note"]에 남긴다.
"""
from datetime import datetime, timezone

from app.core import registry

POLICIES = {
    # ② 잔차 + EWMA: val 고장 이벤트 탐지율. 정상 운전 오경보는 시간당 1회 이하
    "residual": {"metric": "val_event_recall", "lower_is_better": False, "limit": 0.5, "min_improvement": 0.0,
                 "constraints": {"val_false_alarms_per_h": ("<=", 1.0)}},
    # ③ 고장 분류기: val 창 단위 매크로 F1
    "classifier": {"metric": "val_macro_f1", "lower_is_better": False, "limit": 0.5, "min_improvement": 0.0},
    # 부하 측정 내부저항 판정: val 내부저항 주입 cycle 탐지율. 정상 부하 측정의 경보 비율은 5% 이하
    "load_esr": {"metric": "val_event_recall", "lower_is_better": False, "limit": 0.5, "min_improvement": 0.0,
                 "constraints": {"val_false_alarm_rate": ("<=", 0.05)}},
    # ⑥ 오토인코더: val 정상/고장 창 구분 AUROC
    "anomaly": {"metric": "val_auroc", "lower_is_better": False, "limit": 0.6, "min_improvement": 0.0},
    # ⑤ 잔여 수명: 검증 셀의 평균 절대 오차(사이클). 절대 기준은 Ren 데이터를 보고 정한다
    "rul": {"metric": "val_mae_cycles", "lower_is_better": True, "limit": None, "min_improvement": 0.0},
}


def data_kind(manifest: dict) -> str | None:
    """학습 데이터 종류: measured(리그 실측) / synthetic(합성) / ren 등 공개 데이터 이름 / None(알 수 없음, 예전 버전)."""
    dr = manifest.get("data_range") or {}
    sources = [str(s) for s in (dr.get("sources") or [])]
    if any(s.startswith("measured") for s in sources):
        return "measured"
    if "synthetic" in sources or dr.get("dataset") == "synthetic":
        return "synthetic"
    return str(dr["dataset"]) if dr.get("dataset") else None


def _better_or_equal(cand, prod, policy):
    margin = policy["min_improvement"]
    if policy["lower_is_better"]:
        return cand <= prod * (1 - margin)
    return cand >= prod * (1 + margin)


def _within_limit(value, policy):
    if policy["limit"] is None:
        return True
    return value <= policy["limit"] if policy["lower_is_better"] else value >= policy["limit"]


def evaluate(name: str, version: str) -> dict:
    """후보 버전을 판정하고 결과를 manifest에 기록한다. 후보가 없으면 KeyError."""
    candidate = registry.get(name, version)
    if candidate is None:
        raise KeyError(f"{name} {version}")
    policy = POLICIES.get(name)
    production = registry.production(name)
    decision = {
        "candidate": version,
        "production": production["version"] if production else None,
        "metric": policy["metric"] if policy else None,
        "candidate_score": None,
        "production_score": None,
        "passed": False,
        "reasons": [],
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if policy is None:
        decision["reasons"].append(f"'{name}' 모델의 게이트 정책이 없음")
        registry.update(name, version, gate=decision)
        return decision

    metric = policy["metric"]
    cand_score = candidate["metrics"].get(metric)
    decision["candidate_score"] = cand_score
    if cand_score is None:
        decision["reasons"].append(f"후보에 {metric} 지표가 없음")
    elif not _within_limit(cand_score, policy):
        decision["reasons"].append(f"{metric} {cand_score}가 절대 기준 {policy['limit']}을 넘음")
    for name_c, (op, bound) in policy.get("constraints", {}).items():
        value = candidate["metrics"].get(name_c)
        if value is None or not (value <= bound if op == "<=" else value >= bound):
            decision["reasons"].append(f"{name_c} {value}가 기준({op} {bound})을 만족하지 않음")

    if production is not None and production["version"] != version:
        prod_score = production["metrics"].get(metric)
        decision["production_score"] = prod_score
        ck, pk = data_kind(candidate), data_kind(production)
        if ck and pk and ck != pk:
            decision["note"] = (f"학습 데이터 종류가 바뀜 (운영 {pk} → 후보 {ck}). "
                                f"지표를 직접 비교할 수 없어 절대 기준만 봄")
        elif cand_score is not None and prod_score is not None and not _better_or_equal(cand_score, prod_score, policy):
            decision["reasons"].append(f"운영 버전 {production['version']}({prod_score})보다 낫지 않음")

    decision["passed"] = not decision["reasons"]
    registry.update(name, version, gate=decision)
    return decision
