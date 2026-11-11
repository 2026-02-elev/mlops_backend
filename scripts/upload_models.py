"""다른 곳(GPU PC)에서 학습해 등록한 모델을 MLOps 서버로 올린다.

    python -m scripts.upload_models --model-dir models --server http://localhost:8000 --promote

model-dir 저장소에서 모델마다 운영(production) 버전을, 없으면 가장 최근 버전을 골라
OTA 패키지와 같은 zip으로 묶어 POST /models/{name}/import로 보낸다.
서버는 체크섬을 확인하고 새 버전으로 등록한 뒤 게이트를 다시 거친다 (--promote면 통과 시 운영 승격).
표준 라이브러리만 쓴다.
"""
import argparse
import json
import os
import urllib.error
import urllib.request

NAMES = ["residual", "classifier", "anomaly", "rul", "load_esr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="학습한 쪽의 모델 저장소 폴더 (train_all --register의 MODEL_DIR)")
    ap.add_argument("--server", default="http://localhost:8000", help="MLOps 서버 주소 (나중에는 API Gateway 주소)")
    ap.add_argument("--models", default=",".join(NAMES), help="올릴 모델 (쉼표로 구분)")
    ap.add_argument("--promote", action="store_true", help="서버 게이트를 통과하면 운영으로 승격")
    a = ap.parse_args()

    os.environ["MODEL_DIR"] = a.model_dir          # app 모듈이 이 저장소를 읽도록
    from app.core import packaging, registry

    for name in filter(None, a.models.split(",")):
        versions = registry.list_models(name)
        if not versions:
            continue
        pick = registry.production(name) or versions[-1]
        data, sha = packaging.build(name, pick["version"])
        url = f"{a.server.rstrip('/')}/models/{name}/import" + ("?promote=true" if a.promote else "")
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/zip", "X-Package-SHA256": sha})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                m = json.loads(r.read())
            gate = m.get("gate") or {}
            print(f"{name}: {pick['version']} → 서버 {m['version']} ({m['stage']}), "
                  f"게이트 {'통과' if gate.get('passed') else '탈락 ' + str(gate.get('reasons'))}")
        except urllib.error.HTTPError as e:
            print(f"{name}: 실패 HTTP {e.code} {e.read().decode('utf-8', 'replace')}")


if __name__ == "__main__":
    main()
