from fastapi import APIRouter, HTTPException, Response

from app.core import gate, packaging, registry
from app.schemas import GateDecision, Manifest, ModelList

router = APIRouter(prefix="/models", tags=["모델 저장소"])


def _not_found(name, version):
    return HTTPException(404, f"{name} {version} 모델이 없음")


@router.get("", response_model=ModelList)
def list_models(name: str | None = None):
    """저장된 모델 버전 목록. name을 주면 그 모델만."""
    return {"models": registry.list_models(name)}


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
def promote(name: str, version: str, force: bool = False):
    """게이트를 통과하면 운영(production)으로 올린다. OTA로 엣지에 내려갈 대상이 된다."""
    if registry.get(name, version) is None:
        raise _not_found(name, version)
    decision = gate.evaluate(name, version)
    if not decision["passed"]:
        if not force:
            raise HTTPException(409, {"message": "게이트 탈락", "gate": decision})
        decision["forced"] = True
        registry.update(name, version, gate=decision)
    return registry.promote(name, version)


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
