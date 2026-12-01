import hashlib
import io
import zipfile

from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.core import deploy, gate, packaging, registry
from app.schemas import GateDecision, Manifest, ModelList, ModelName

router = APIRouter(prefix="/models", tags=["모델 저장소"])


def _not_found(name, version):
    return HTTPException(404, f"{name} {version} 모델이 없음")


@router.get("", response_model=ModelList)
def list_models(name: str | None = None):
    """저장된 모델 버전 목록. name을 주면 그 모델만."""
    return {"models": registry.list_models(name)}


@router.post("/{name}/import", response_model=Manifest, status_code=201,
             responses={400: {"description": "패키지가 깨졌거나 체크섬이 맞지 않음"},
                        409: {"description": "keep_version=true인데 같은 버전이 이미 있고 내용이 다름"}},
             openapi_extra={"requestBody": {"required": True,
                                            "content": {"application/zip": {"schema": {"type": "string",
                                                                                       "format": "binary"}}}}})
async def import_model(name: ModelName, request: Request,
                       promote: bool = Query(False, description="게이트를 통과하면 바로 운영으로 올림"),
                       keep_version: bool = Query(False, description="새 번호 대신 패키지의 버전(v5 등)을 그대로 씀. "
                                                                     "같은 버전·같은 내용이 이미 있으면 그대로 돌려줌")):
    """다른 곳(GPU PC)에서 학습한 모델 패키지(zip)를 새 버전으로 들인다. 형식은 OTA 패키지와 같다.
    헤더 X-Package-SHA256이 있으면 전송 중 손상을 확인한다. 게이트를 다시 거치고,
    promote=true이면 통과했을 때 운영으로 올린다. 게이트에서 탈락해도 draft로는 등록된다.
    엣지에 이미 깔린 모델을 같은 버전으로 들일 때는 keep_version=true (scripts/import_edge_models.py)."""
    data = await request.body()
    expected = request.headers.get("x-package-sha256")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise HTTPException(400, "패키지 체크섬 불일치 (전송 중 손상)")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {n: z.read(n) for n in z.namelist()}
        manifest = registry.import_package(name, files, keep_version=keep_version)
    except registry.VersionConflict as e:
        raise HTTPException(409, str(e))
    except (zipfile.BadZipFile, ValueError, KeyError) as e:
        raise HTTPException(400, f"패키지를 들일 수 없음: {e}")
    if keep_version and manifest.get("gate") is not None:
        return manifest                 # 예전에 같은 내용으로 들인 버전 (게이트·단계는 그대로 둔다)
    decision = gate.evaluate(name, manifest["version"])
    if promote and decision["passed"]:
        return deploy.promote(name, manifest["version"])
    return registry.get(name, manifest["version"])


@router.get("/{name}/production", response_model=Manifest)
def get_production(name: str):
    """지금 운영 중인 버전. 엣지 OTA 에이전트가 새 버전이 있는지 확인할 때 쓴다."""
    manifest = registry.production(name)
    if manifest is None:
        raise HTTPException(404, f"{name}의 운영 버전이 없음")
    return manifest


@router.get("/{name}/{version}", response_model=Manifest)
def get_model(name: str, version: str):
    """한 버전의 manifest (단계, 체크섬, 성능, 입력 사양, 학습 데이터 범위, 게이트 판정)."""
    manifest = registry.get(name, version)
    if manifest is None:
        raise _not_found(name, version)
    return manifest


@router.post("/{name}/{version}/evaluate", response_model=GateDecision)
def evaluate(name: str, version: str):
    """게이트 판정만 해본다. 승격은 하지 않는다."""
    if registry.get(name, version) is None:
        raise _not_found(name, version)
    return gate.evaluate(name, version)


@router.post("/{name}/{version}/promote", response_model=Manifest,
             responses={409: {"description": "게이트 탈락. force=true로 강제 승격할 수 있다"}})
def promote(name: str, version: str,
            force: bool = Query(False, description="게이트에서 탈락해도 올림 (이유는 manifest gate.forced에 남음)")):
    """게이트를 통과하면 운영(production)으로 올린다. OTA로 엣지에 내려갈 대상이 된다."""
    if registry.get(name, version) is None:
        raise _not_found(name, version)
    decision = gate.evaluate(name, version)
    if not decision["passed"]:
        if not force:
            raise HTTPException(409, {"message": "게이트 탈락", "gate": decision})
        decision["forced"] = True
        registry.update(name, version, gate=decision)
    return deploy.promote(name, version)


@router.post("/{name}/{version}/gateway-sync", response_model=Manifest,
             responses={409: {"description": "운영 버전이 아님"}})
def gateway_sync(name: str, version: str):
    """운영 중인 엣지 모델을 Gateway OTA에 다시 등록·배포 지정한다 (승격 때 Gateway가 꺼져 있었던 경우).
    결과는 manifest의 gateway 칸에 남는다."""
    m = registry.get(name, version)
    if m is None:
        raise _not_found(name, version)
    if m.get("stage") != "production":
        raise HTTPException(409, f"{name} {version}은 운영 버전이 아님. 운영 버전만 엣지 배포 대상으로 올린다")
    return deploy.sync(name, version)


@router.get("/{name}/{version}/package", response_class=Response,
            responses={200: {"content": {"application/zip": {}}, "description": "OTA 패키지"}})
def package(name: str, version: str):
    """OTA 패키지(zip). 응답 헤더 X-Package-SHA256으로 받은 파일이 깨지지 않았는지 확인한다."""
    built = packaging.build(name, version)
    if built is None:
        raise _not_found(name, version)
    data, sha = built
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{name}-{version}.zip"',
        "X-Package-SHA256": sha,
    })
