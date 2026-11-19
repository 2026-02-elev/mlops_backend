"""운영 승격. 저장소에서 운영(production)으로 올리고, 엣지 모델이면 Gateway OTA에도 등록·배포 지정한다.

승격하는 곳(학습 작업의 auto_promote, POST /models/{name}/{version}/promote, 모델 가져오기 promote)은 모두 이 함수를 쓴다.
Gateway에 못 올려도 승격 자체는 유지하고, 결과는 manifest의 gateway 칸에 남긴다.
나중에 POST /models/{name}/{version}/gateway-sync로 다시 올릴 수 있다.
예전 버전을 다시 승격하면 Gateway에서도 그 버전이 배포 대상이 된다 (롤백).
"""
from app.core import gateway_client, registry


def promote(name: str, version: str) -> dict | None:
    m = registry.promote(name, version)
    if m is None:
        return None
    return sync(name, version)


def sync(name: str, version: str) -> dict | None:
    result = gateway_client.sync_promoted(name, version)
    if gateway_client.enabled() or result.get("synced"):
        return registry.update(name, version, gateway=result)
    return registry.get(name, version)
