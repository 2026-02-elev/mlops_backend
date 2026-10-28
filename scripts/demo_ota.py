"""배포 시연: 학습 → 게이트 → 운영 승격 → OTA → 엣지 검증 → 적용 → 보고 → 되돌림.

실제 라즈베리파이 대신, 컨테이너 안에서 엣지 OTA 에이전트 기준 구현을 돌려 전 과정을 보여준다.

    실행: docker compose exec mlops python -m scripts.demo_ota

실행 중인 MLOps 서버에 실제로 요청을 보내므로, 실행할 때마다 모델 저장소에 새 버전이 쌓인다.
"""
import json
import tempfile
import time
import urllib.request

import numpy as np

from app.edge_ref.ota_agent import OtaAgent, UrllibHttp
from app.edge_ref.residual import ResidualScorer

SERVER = "http://localhost:8000"
PACK = "pack-01"


class BuggyScorer(ResidualScorer):
    """엣지 개발자가 EWMA 계수를 잘못 옮겨 적은 상황. 오류 없이 다른 점수를 낸다."""

    def __init__(self, model):
        super().__init__(model)
        self.lam = 0.3
        self.norm = np.sqrt(self.lam / (2 - self.lam))


def title(n, text):
    print(f"\n[{n}] {text}")


def show(result):
    print("    →", json.dumps(result, ensure_ascii=False))


def train_and_promote(http):
    req = json.dumps({"pack_id": PACK, "auto_promote": True}).encode("utf-8")
    r = urllib.request.urlopen(urllib.request.Request(SERVER + "/train/residual", data=req,
                                                      headers={"Content-Type": "application/json"}, method="POST"))
    job_id = json.loads(r.read())["job_id"]
    for _ in range(60):
        _, _, body = http.get(f"/train/jobs/{job_id}")
        job = json.loads(body)
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.5)
    raise TimeoutError("학습이 끝나지 않음")


def main():
    http = UrllibHttp(SERVER)
    with tempfile.TemporaryDirectory() as edge_root:
        edge = OtaAgent(http, PACK, edge_root)

        title(1, "서버: 학습 → 게이트 → 운영 승격")
        job = train_and_promote(http)
        show({"version": job["version"], "promoted": job["promoted"], "gate_passed": job["gate"]["passed"]})
        v_old = job["version"]

        title(2, "엣지: 새 버전 확인 → 받기 → 검증 → 적용 → 보고")
        show(edge.check_and_apply())

        title(3, "엣지: 다시 확인 (이미 최신이라 아무것도 안 함)")
        show(edge.check_and_apply())

        title(4, "서버: 재학습 → 게이트 통과 → 새 운영 버전")
        job = train_and_promote(http)
        show({"version": job["version"], "promoted": job["promoted"]})

        title(5, "엣지: 전송 중 파일이 깨진 경우 → 체크섬에서 거부, 지금 버전 유지")
        show(edge.check_and_apply(simulate_corruption=True))

        title(6, "엣지: 엣지 추론 코드에 버그가 있는 경우 → 테스트 벡터에서 거부, 지금 버전 유지")
        buggy_edge = OtaAgent(http, PACK, edge_root, scorer_factory=BuggyScorer)
        show(buggy_edge.check_and_apply())

        title(7, "엣지: 정상 상태로 다시 확인 → 새 버전 적용")
        show(edge.check_and_apply())

        title(8, "엣지: 적용 뒤 문제가 생겨 이전 버전으로 되돌림")
        show(edge.rollback("현장에서 오경보가 늘어남"))
        assert edge.current_version == v_old

        title(9, "서버: 엣지가 보고한 배포 이력 (최근 6건)")
        _, _, body = http.get("/edge/versions")
        for r in json.loads(body)["history"][-6:]:
            print(f"    {r['version']:>4}  {r['status']:<12} {r['detail']}")


if __name__ == "__main__":
    main()
