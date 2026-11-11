"""엣지 OTA 에이전트 기준 구현. 엣지 담당이 라즈베리파이에서 같은 순서로 구현한다.

전달 방식이 [미정]이라 가장 단순한 pull 방식으로 만든다 (엣지가 주기적으로 새 버전을 확인).
push로 정해지면 '알림을 받았을 때 check_and_apply()를 부른다'로 바꾸면 된다.

적용 순서:
  1. 운영 버전 확인          GET  /models/{name}/production
  2. 패키지 받기             GET  /models/{name}/{version}/package
  3. 검증 1: 패키지 체크섬   응답 헤더 X-Package-SHA256과 비교 (전송 중 손상)
  4. 검증 2: 파일별 체크섬   manifest["files"]와 비교
  5. 검증 3: 테스트 벡터     내 추론 코드로 돌려 기대 출력과 비교 (학습-서빙 불일치)
  6. 셋 다 통과하면 적용하고 지금 버전은 previous로 보관. 하나라도 실패하면 지금 버전 유지
  7. 결과 보고               POST /edge/versions

numpy와 표준 라이브러리만 쓴다 (라즈베리파이에 추가 설치 없이).
"""
import hashlib
import io
import json
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from app.edge_ref.classifier import FaultClassifier
from app.edge_ref.load_check import LoadEsrCheck
from app.edge_ref.residual import ResidualScorer

# 모델 이름 → 엣지 추론 코드. ②③은 1초 측정을 update()로, 부하 측정 판정은 부하 측정 한 번을 check()로 받는다
RUNNERS = {"residual": ResidualScorer, "classifier": FaultClassifier, "load_esr": LoadEsrCheck}


def as_step(inp: dict) -> dict:
    """테스트 벡터 입력(JSON) → update()에 넣을 값. null은 NaN으로 바꾼다."""
    def arr(x):
        return np.array([np.nan if v is None else float(v) for v in x], dtype=float)
    return {"t": float(inp["t"]), "v": arr(inp["v"]), "i": np.nan if inp.get("i") is None else float(inp["i"]),
            "temp": arr(inp.get("temp") or [None] * len(inp["v"])),
            "charge": bool(inp["charge"]), "discharge": bool(inp["discharge"])}


class UrllibHttp:
    """실제 HTTP 통신. 운영에서는 base_url에 API Gateway 주소를 넣는다."""

    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def get(self, path: str) -> tuple[int, dict, bytes]:
        try:
            with urllib.request.urlopen(self.base + path, timeout=10) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def post_json(self, path: str, body: dict) -> int:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code


def _header(headers: dict, key: str) -> str | None:
    return next((v for k, v in headers.items() if k.lower() == key.lower()), None)


def _flip_last_byte(data: bytes) -> bytes:
    return data[:-1] + bytes([data[-1] ^ 0xFF])


class OtaAgent:
    def __init__(self, http, pack_id: str, root, model_name: str = "residual", scorer_factory=None):
        self.http = http
        self.pack_id = pack_id
        self.model_name = model_name
        self.root = Path(root)
        # 엣지의 실제 추론 코드. 테스트 벡터로 이걸 검증한다 (② ResidualScorer, ③ FaultClassifier, LoadEsrCheck)
        self.scorer_factory = scorer_factory or RUNNERS[model_name]

    @property
    def current_version(self) -> str | None:
        path = self.root / "current" / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))["version"] if path.exists() else None

    def check_and_apply(self, simulate_corruption: bool = False) -> dict:
        status, _, body = self.http.get(f"/models/{self.model_name}/production")
        if status == 404:
            return {"action": "none", "reason": "서버에 운영 버전이 없음", "current": self.current_version}
        latest = json.loads(body)["version"]
        if latest == self.current_version:
            return {"action": "none", "reason": f"이미 최신 ({latest})", "current": latest}

        status, headers, data = self.http.get(f"/models/{self.model_name}/{latest}/package")
        if status != 200:
            return self._report(latest, "failed", f"패키지 다운로드 실패 (HTTP {status})")
        if simulate_corruption:   # 시연용: 전송 중 파일이 깨진 상황
            data = _flip_last_byte(data)
        ok, detail, files = self.verify(data, _header(headers, "X-Package-SHA256"))
        if not ok:
            return self._report(latest, "failed", detail)
        self._install(files)
        return self._report(latest, "applied", detail)

    def verify(self, data: bytes, expected_sha: str | None) -> tuple[bool, str, dict]:
        if expected_sha is None or hashlib.sha256(data).hexdigest() != expected_sha:
            return False, "패키지 체크섬 불일치 (전송 중 손상)", {}
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {name: z.read(name) for name in z.namelist()}
        manifest = json.loads(files["manifest.json"])
        for fname, sha in manifest["files"].items():
            if hashlib.sha256(files.get(fname, b"")).hexdigest() != sha:
                return False, f"{fname} 체크섬 불일치", {}
        if "test_vectors.json" in files:
            ok, detail = self._run_test_vectors(json.loads(files["model.json"]), json.loads(files["test_vectors.json"]))
            if not ok:
                return False, detail, {}
        return True, "체크섬과 테스트 벡터 통과", files

    def _run_test_vectors(self, model: dict, vectors: dict) -> tuple[bool, str]:
        cal = vectors.get("calibration")   # 팩 보정을 쓰는 ② 모델은 학습 때 쓴 보정값이 테스트 벡터에 같이 들어 있다
        runner = self.scorer_factory(model, cal) if cal is not None else self.scorer_factory(model)
        tol = vectors["tolerance"]
        for i, step in enumerate(vectors["steps"]):
            inp = step["input"]
            if hasattr(runner, "check"):      # 부하 측정 판정: {"v_rest", "v_load"} 한 쌍씩
                out = runner.check(inp["v_rest"], inp["v_load"])
            else:
                out = runner.update(as_step(inp))
            expected = step["expected"]
            if expected is None:          # 아직 출력이 없어야 하는 줄 (③은 창이 찰 때까지 None)
                if out is not None:
                    return False, f"테스트 벡터 {i}번째에서 출력 불일치 (학습-서빙 불일치)"
                continue
            for key, want in expected.items():
                got = None if out is None else out.get(key)
                if got is None or not np.allclose(np.asarray(got, float), np.asarray(want, float), atol=tol):
                    return False, f"테스트 벡터 {i}번째에서 출력 불일치 (학습-서빙 불일치)"
        return True, ""

    def _install(self, files: dict):
        """새 파일을 incoming에 다 쓴 뒤 폴더 이름만 바꿔서, 중간에 꺼져도 반쯤 적용된 상태가 남지 않게 한다."""
        current, previous, incoming = self.root / "current", self.root / "previous", self.root / "incoming"
        if incoming.exists():
            shutil.rmtree(incoming)
        incoming.mkdir(parents=True)
        for name, data in files.items():
            (incoming / name).write_bytes(data)
        if previous.exists():
            shutil.rmtree(previous)
        if current.exists():
            current.rename(previous)
        incoming.rename(current)

    def rollback(self, reason: str = "운영 중 문제 발생") -> dict:
        """적용 뒤 문제가 생겼을 때 이전 버전으로 되돌린다."""
        current, previous, broken = self.root / "current", self.root / "previous", self.root / "broken"
        if not previous.exists():
            return {"action": "none", "reason": "되돌릴 이전 버전이 없음", "current": self.current_version}
        bad = self.current_version
        if broken.exists():
            shutil.rmtree(broken)
        if current.exists():
            current.rename(broken)
        previous.rename(current)
        return self._report(self.current_version, "rolled_back", f"{bad}에서 되돌림: {reason}")

    def update_calibration(self) -> dict:
        """이 팩의 보정값을 서버에서 받아 저장한다 (리그 설치 후 보정이 끝났을 때 한 번, 보정이 바뀌면 다시).
        모델 폴더(current/previous) 밖에 두어서 모델을 바꾸거나 되돌려도 보정값은 그대로 남는다."""
        status, _, body = self.http.get(f"/packs/{self.pack_id}/calibration")
        if status != 200:
            return {"action": "none", "reason": f"서버에 이 팩의 보정값이 없음 (HTTP {status})"}
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "calibration.json").write_bytes(body)
        return {"action": "saved", "calibration": json.loads(body)}

    def load_scorer(self):
        """지금 적용된 모델로 추론기를 만든다. 엣지의 판정 루프가 이걸 쓴다.
        팩 보정을 쓰는 ② 모델이면 저장해 둔 보정값을 같이 넣는다."""
        model = json.loads((self.root / "current" / "model.json").read_text(encoding="utf-8"))
        cal_path = self.root / "calibration.json"
        if model.get("pack_normalized") and cal_path.exists():
            return self.scorer_factory(model, json.loads(cal_path.read_text(encoding="utf-8")))
        return self.scorer_factory(model)

    def _report(self, version: str, status: str, detail: str) -> dict:
        body = {"pack_id": self.pack_id, "model": self.model_name, "version": version,
                "status": status, "ts": time.time(), "detail": detail}
        self.http.post_json("/edge/versions", body)
        return {"action": status, "version": version, "detail": detail, "current": self.current_version}
