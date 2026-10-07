"""임시 저장소. DB 제품이 정해지기 전까지 기록을 JSON Lines 파일(DATA_DIR/{이름}.jsonl)에 쌓는다.

DB로 바꿀 때는 이 파일 안만 고친다. append(), read_all() 이름과 동작은 그대로 둔다.
"""
import json
import threading

from app.config import data_dir

_lock = threading.Lock()


def _path(collection: str):
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{collection}.jsonl"


def append(collection: str, record: dict) -> dict:
    with _lock:
        with _path(collection).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_all(collection: str) -> list[dict]:
    with _lock:
        path = _path(collection)
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
