"""파일 기반 모델 저장소. 모델 파일과 설명서(manifest)를 버전별 폴더에 둔다.

    {MODEL_DIR}/{name}/{version}/model.json          모델 내용
    {MODEL_DIR}/{name}/{version}/test_vectors.json   엣지 자체 검증용 입력·기대 출력 (있을 때만)
    {MODEL_DIR}/{name}/{version}/manifest.json       버전, 단계, 체크섬, 성능, 입력 사양, 학습 데이터 범위, 게이트 판정

단계(stage): draft(학습 직후) → production(운영, OTA 대상) → archived(밀려난 이전 운영 버전)
나중에 MLflow 같은 레지스트리로 바꾸더라도 이 파일의 함수 이름은 유지한다.
"""
import hashlib
import json
import re
from datetime import datetime, timezone

from app.config import model_dir


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _folder(name, version):
    return model_dir() / name / version


def _write_manifest(m):
    path = _folder(m["name"], m["version"]) / "manifest.json"
    path.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def _encode(obj) -> bytes:
    """dict는 JSON으로, bytes(학습된 모델 바이너리 등)는 그대로 저장한다."""
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    return json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")


def register(name: str, model: dict, metrics: dict | None = None, input_spec: dict | None = None,
             data_range: dict | None = None, extra_files: dict | None = None) -> dict:
    """모델을 새 버전으로 저장하고 manifest를 돌려준다. 버전은 v1, v2, ... 순서로 붙는다."""
    files = {"model.json": _encode(model)}
    for fname, obj in (extra_files or {}).items():
        files[fname] = _encode(obj)
    return _store(name, files, metrics, input_spec, data_range)


class VersionConflict(ValueError):
    """keep_version으로 들이려는 버전이 이미 있고 내용(model.json 체크섬)이 다름."""


def import_package(name: str, files: dict[str, bytes], keep_version: bool = False) -> dict:
    """다른 곳(GPU PC 등)에서 학습해 등록한 모델 패키지를 이 저장소에 새 버전으로 들인다.
    패키지 형식은 OTA 패키지와 같다 (packaging.build). 파일별 체크섬이 맞지 않으면 ValueError.
    원래 저장소의 버전·만든 시각은 data_range["imported_from"]에 남긴다. 단계는 draft, 게이트는 다시 거친다.

    keep_version=True이면 새 번호를 붙이지 않고 패키지의 버전(v5 등)을 그대로 쓴다. 엣지에 이미 깔린 모델을
    같은 버전으로 저장소에 들일 때 쓴다 (Gateway 버전 이름이 엣지와 같아지도록).
    같은 버전이 이미 있으면 model.json 체크섬이 같을 때 그 버전을 그대로 돌려주고(다시 실행해도 안전),
    다르면 VersionConflict."""
    if "manifest.json" not in files or "model.json" not in files:
        raise ValueError("manifest.json과 model.json이 있어야 함")
    src = json.loads(files["manifest.json"])
    if src.get("name") != name:
        raise ValueError(f"패키지의 모델 이름 {src.get('name')}이 {name}과 다름")
    expected = src.get("files") or {"model.json": src.get("sha256")}
    for fname, sha in expected.items():
        if fname not in files or _sha(files[fname]) != sha:
            raise ValueError(f"{fname} 체크섬 불일치 또는 파일 없음")
    payload = {fname: files[fname] for fname in expected}
    version = None
    if keep_version:
        version = src.get("version")
        if not isinstance(version, str) or not re.fullmatch(r"v[1-9][0-9]*", version):
            raise ValueError(f"패키지 버전 {version!r}을 그대로 쓸 수 없음 (v1, v2 ... 형식이어야 함)")
        existing = get(name, version)
        if existing is not None:
            if existing.get("sha256") == _sha(payload["model.json"]):
                return existing
            raise VersionConflict(f"{name} {version}이 이미 있고 내용이 다름")
    data_range = dict(src.get("data_range") or {})
    data_range["imported_from"] = {"version": src.get("version"), "created_at": src.get("created_at"),
                                   "sha256": src.get("sha256")}
    return _store(name, payload, src.get("metrics"), src.get("input_spec"), data_range, version)


def _store(name, files: dict[str, bytes], metrics, input_spec, data_range, version: str | None = None) -> dict:
    if version is None:
        base = model_dir() / name
        existing = [int(p.name[1:]) for p in base.glob("v*") if p.name[1:].isdigit()]
        version = f"v{max(existing, default=0) + 1}"
    folder = _folder(name, version)
    folder.mkdir(parents=True)
    for fname, data in files.items():
        (folder / fname).write_bytes(data)

    manifest = {
        "name": name,
        "version": version,
        "stage": "draft",
        "sha256": _sha(files["model.json"]),
        "size_bytes": len(files["model.json"]),
        "created_at": _now(),
        "metrics": metrics or {},
        "input_spec": input_spec or {},
        "data_range": data_range or {},
        "files": {fname: _sha(data) for fname, data in files.items()},
        "gate": None,
    }
    _write_manifest(manifest)
    return manifest


def get(name: str, version: str) -> dict | None:
    path = _folder(name, version) / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_file(name: str, version: str, fname: str = "model.json") -> bytes:
    return (_folder(name, version) / fname).read_bytes()


def load_model(name: str, version: str) -> dict:
    return json.loads(read_file(name, version, "model.json"))


def list_models(name: str | None = None) -> list[dict]:
    """저장된 manifest를 이름, 버전 순으로 돌려준다."""
    pattern = f"{name}/v*/manifest.json" if name else "*/v*/manifest.json"
    found = [json.loads(p.read_text(encoding="utf-8")) for p in model_dir().glob(pattern)]
    return sorted(found, key=lambda m: (m["name"], int(m["version"][1:])))


def update(name: str, version: str, **fields) -> dict | None:
    """manifest의 일부 항목을 고친다 (게이트 판정 기록 등)."""
    m = get(name, version)
    if m is None:
        return None
    m.update(fields)
    _write_manifest(m)
    return m


def promote(name: str, version: str) -> dict | None:
    """버전을 운영(production)으로 올리고, 같은 이름의 기존 운영 버전은 archived로 내린다.
    게이트 확인은 하지 않는다. 확인이 필요하면 app.core.gate를 먼저 거친다."""
    target = get(name, version)
    if target is None:
        return None
    for m in list_models(name):
        if m.get("stage") == "production" and m["version"] != version:
            m["stage"] = "archived"
            _write_manifest(m)
    target["stage"] = "production"
    target["promoted_at"] = _now()
    _write_manifest(target)
    return target


def production(name: str) -> dict | None:
    """지금 운영 중인 버전. 없으면 None."""
    return next((m for m in list_models(name) if m.get("stage") == "production"), None)
