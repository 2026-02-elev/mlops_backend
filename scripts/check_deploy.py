"""운영 모델 배포 확인: ②③과 부하 측정 판정은 엣지 OTA 에이전트로 받아 테스트 벡터까지 검증하고, ⑥은 의심 구간을 한 번 뽑아본다.

    docker compose exec mlops python -m scripts.check_deploy

GPU PC에서 학습해 올린 모델이 다른 환경(서버·엣지의 numpy)에서도 같은 출력을 내는지 확인하는 용도다.
"""
import json
import tempfile
import urllib.request

from app.edge_ref.ota_agent import OtaAgent, UrllibHttp

SERVER = "http://localhost:8000"


def main():
    http = UrllibHttp(SERVER)
    with tempfile.TemporaryDirectory() as root:
        for name in ("residual", "classifier", "load_esr"):
            agent = OtaAgent(http, "pack-check", f"{root}/{name}", model_name=name)
            print(f"{name}:", json.dumps(agent.check_and_apply(), ensure_ascii=False))
    req = urllib.request.Request(SERVER + "/predict/anomaly", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    body = json.loads(urllib.request.urlopen(req, timeout=120).read())
    print(f"anomaly: 모델 {body['model_version']}, 임계값 {body['threshold']}, run {body['runs']}개, "
          f"의심 구간 {len(body['segments'])}개")
    for s in body["segments"][:3]:
        print("   ", s)


if __name__ == "__main__":
    main()
