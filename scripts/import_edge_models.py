"""엣지(Pi)에 지금 깔린 모델 패키지를 같은 버전으로 MLOps 저장소에 들이고 운영으로 올린다 (최초 1회 시딩).

    python scripts/import_edge_models.py --server http://localhost:8000
    python scripts/import_edge_models.py --server http://localhost:8000 --no-promote   # 들이기만

기본 패키지는 tests/fixtures/edge_models/ (data-collector/edge/tests/fixtures와 같은 파일):
    residual-v5.zip   → residual v5     → Gateway residual-v5
    classifier-v3.zip → classifier v3   → Gateway fault_classifier-v3
    load_esr-v2.zip   → load_esr v2     → Gateway load_classifier-v2

1. POST /models/{name}/import?keep_version=true  (X-Package-SHA256 헤더). 패키지 버전을 그대로 쓴다.
   같은 버전·같은 내용이 이미 있으면 그대로 돌려주므로 다시 실행해도 안전하다
2. POST /models/{name}/{version}/promote?force=true  운영 승격. classifier v3는 게이트 지표 이름이 달라
   (val_macro_f1 없음) 게이트를 통과하지 못하므로 force로 올린다 (엣지에서 이미 검증해 쓰는 모델).
   서버에 GATEWAY_URL·GATEWAY_TOKEN이 있으면 승격 때 Gateway POST /models + PUT /ota/targets까지 한다.
   결과는 manifest의 gateway 칸에 나온다. 엣지는 이미 같은 버전이라 다시 받지 않는다.

표준 라이브러리만 쓴다. 운영 서버에 돌리기 전에 로컬 서버(docker compose up)에서 먼저 확인한다.
"""
import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "edge_models"
DEFAULT_PACKAGES = ["residual-v5.zip", "classifier-v3.zip", "load_esr-v2.zip"]


def _post(url: str, data: bytes | None = None, headers: dict | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=data if data is not None else b"", method="POST", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"detail": body}


def import_one(server: str, path: Path, promote: bool) -> bool:
    data = path.read_bytes()
    with zipfile.ZipFile(path) as z:
        src = json.loads(z.read("manifest.json"))
    name, version = src["name"], src["version"]
    st, m = _post(f"{server}/models/{name}/import?keep_version=true", data,
                  {"Content-Type": "application/zip", "X-Package-SHA256": hashlib.sha256(data).hexdigest()})
    if st not in (200, 201):
        print(f"{path.name}: 들이기 실패 HTTP {st} {m.get('detail', m)}")
        return False
    print(f"{path.name}: {name} {m['version']} ({m['stage']}) 저장소에 있음")
    if not promote:
        return True
    st, m = _post(f"{server}/models/{name}/{version}/promote?force=true")
    if st != 200:
        print(f"  승격 실패 HTTP {st} {m.get('detail', m)}")
        return False
    gw = m.get("gateway") or {}
    gw_text = (f"Gateway {gw.get('model_version')} 배포 지정" if gw.get("synced")
               else f"Gateway 동기화 안 됨: {gw.get('reason') or gw.get('error') or 'GATEWAY_URL 없음'}")
    print(f"  운영 승격 ({m['stage']}), {gw_text}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://localhost:8000", help="MLOps 서버 주소")
    ap.add_argument("--fixtures", default=str(DEFAULT_DIR), help="패키지 zip 폴더")
    ap.add_argument("--packages", default=",".join(DEFAULT_PACKAGES), help="들일 zip 파일 (쉼표로 구분)")
    ap.add_argument("--no-promote", action="store_true", help="저장소에 들이기만 하고 승격하지 않음")
    a = ap.parse_args()
    server = a.server.rstrip("/")
    ok = all([import_one(server, Path(a.fixtures) / p, not a.no_promote) for p in filter(None, a.packages.split(","))])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
