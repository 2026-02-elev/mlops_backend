"""OTA 패키지 만들기. 엣지 OTA 에이전트가 받아서 검증·적용할 묶음이다.

    {name}-{version}.zip
      ├─ model.json          모델 내용 (계수, 정규화 값, 판정 임계값)
      ├─ test_vectors.json   적용 후 엣지가 스스로 확인할 입력과 기대 출력 (있을 때만)
      └─ manifest.json       버전, 파일별 체크섬, 입력 사양, 성능, 학습 데이터 범위

엣지가 할 일:
  1. 파일마다 SHA-256을 다시 계산해 manifest["files"]와 같은지 확인한다 (전송 중 손상 확인)
  2. test_vectors.json을 자기 추론 코드로 돌려 기대 출력과 같은지 확인한다 (학습-서빙 불일치 확인)
  3. 둘 다 통과하면 적용하고, 하나라도 실패하면 이전 버전을 유지한다

전달 경로 (Gateway OTA, pull 방식)
  1. 운영 승격 때 MLOps가 이 패키지를 Gateway `POST /api/v1/models`(multipart, 파일 이름 {gateway 이름}-{버전}.bin)로
     등록하고 `PUT /api/v1/ota/targets/{gateway 이름}`으로 배포 버전을 지정한다 (core/deploy.py, core/gateway_client.py).
     gateway 이름: residual → residual, classifier → fault_classifier, load_esr → load_classifier. 버전은 "fault_classifier-v3" 형식
  2. 엣지는 Gateway `GET /api/v1/ota/targets/{gateway 이름}`으로 배포 버전과 다운로드 주소·sha256_hex를 받아
     패키지를 내려받고, 받은 바이트의 SHA-256이 sha256_hex와 같은지 본 뒤 위 1~3을 한다
  3. 결과(success / failed / rolled_back)는 Gateway `POST /api/v1/ota/deployments`로 보고하고,
     MLOps `GET /edge/versions`가 그 이력을 읽는다
  MLOps의 `GET /models/{name}/{version}/package`(응답 헤더 X-Package-SHA256)는 같은 패키지를 직접 받는 예전·시험용 경로다.
"""
import hashlib
import io
import json
import zipfile

from app.core import registry

_FIXED_TIME = (1980, 1, 1, 0, 0, 0)   # zip 안 파일 시각을 고정해서 같은 모델이면 같은 패키지가 나오게 한다


def build(name: str, version: str) -> tuple[bytes, str] | None:
    """(zip 바이트, zip의 SHA-256)을 돌려준다. 모델이 없으면 None."""
    manifest = registry.get(name, version)
    if manifest is None:
        return None
    fnames = manifest.get("files") or {"model.json": manifest["sha256"]}
    files = {fname: registry.read_file(name, version, fname) for fname in sorted(fnames)}
    # Gateway 등록 기록은 엣지에 필요 없고, 넣으면 등록한 뒤 패키지 체크섬이 바뀐다
    packed = {k: v for k, v in manifest.items() if k != "gateway"}
    files["manifest.json"] = json.dumps(packed, ensure_ascii=False, indent=2).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname, data in files.items():
            z.writestr(zipfile.ZipInfo(fname, date_time=_FIXED_TIME), data)
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()
