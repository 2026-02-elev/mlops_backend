"""API 명세 문서 만들기. FastAPI가 코드에서 만든 명세를 파일로 저장하고, 사람이 읽기 쉬운 표로도 만든다.

    실행: docker compose exec mlops python -m scripts.export_api
    결과: docs/openapi.json  Gateway 담당이 도구(Swagger, Postman 등)로 바로 불러올 수 있는 명세
          docs/API.md        팀 공유용 표

코드가 바뀌면 다시 실행한다. 문서를 손으로 고치지 않는다.
"""
import json
from pathlib import Path

from app.main import app

OUT = Path("docs")
SKIP_SCHEMAS = {"HTTPValidationError", "ValidationError"}


def _type(prop: dict) -> str:
    if "$ref" in prop:
        return prop["$ref"].split("/")[-1]
    if "anyOf" in prop:
        return " / ".join(_type(p) for p in prop["anyOf"])
    if "enum" in prop:
        return " / ".join(str(v) for v in prop["enum"])
    if prop.get("type") == "array":
        return f"list[{_type(prop.get('items', {}))}]"
    if "const" in prop:
        return str(prop["const"])
    return prop.get("type", "any")


def _cell(text: str) -> str:
    return (text or "").replace("|", "/").replace("\n", " ").strip()


def _query(op: dict) -> list[dict]:
    return [p for p in op.get("parameters", []) if p.get("in") in ("query", "header")]


def _param(p: dict) -> str:
    schema = p.get("schema", {})
    text = f"`{p['name']}`" + ("*" if p.get("required") else "")
    if "default" in schema and schema["default"] is not None:
        text += f"={schema['default']}"
    return text


def endpoint_tables(spec: dict) -> list[str]:
    by_tag: dict[str, list[str]] = {}
    details: list[str] = []
    for path, methods in spec["paths"].items():
        for method, op in methods.items():
            tag = (op.get("tags") or ["기타"])[0]
            schema = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
            body = _type(schema) if schema else "-"
            ok = next((code for code in op["responses"] if code.startswith("2")), "")
            others = ", ".join(code for code in op["responses"] if not code.startswith("2") and code != "422")
            if body == "-" and "requestBody" in op:
                body = next(iter(op["requestBody"].get("content", {})), "-")
            summary = (op.get("description") or op.get("summary") or "").splitlines()[0]
            params = _query(op)
            query = ", ".join(_param(p) for p in params) or "-"
            deprecated = " (사용 중단 예정)" if op.get("deprecated") else ""
            by_tag.setdefault(tag, []).append(
                f"| `{method.upper()}` | `{path}` | {_cell(summary)}{deprecated} | {query} | {body} | {ok} | {others or '-'} |")
            if params:
                details += [f"### `{method.upper()} {path}`", "", "| 파라미터 | 위치 | 형식 | 필수 | 기본값 | 설명 |",
                            "| --- | --- | --- | --- | --- | --- |"]
                for p in params:
                    sch = p.get("schema", {})
                    default = sch.get("default")
                    details.append(f"| `{p['name']}` | {p['in']} | {_type(sch)} | {'예' if p.get('required') else ''} | "
                                   f"{'' if default is None else default} | {_cell(p.get('description') or sch.get('description', ''))} |")
                details.append("")
    lines = []
    for tag, rows in by_tag.items():
        lines += [f"## {tag}", "", "| 메서드 | 경로 | 설명 | 쿼리 파라미터 (*필수, =기본값) | 요청 본문 | 성공 | 그 외 응답 |",
                  "| --- | --- | --- | --- | --- | --- | --- |", *rows, ""]
    if details:
        lines += ["## 쿼리 파라미터", "", "경로의 `{...}`는 경로 파라미터다. 시각은 ISO 8601 (예: `2026-11-18T00:00:00Z`).", "",
                  *details]
    return lines


def schema_tables(spec: dict) -> list[str]:
    lines = ["## 데이터 형식", ""]
    for name, schema in spec.get("components", {}).get("schemas", {}).items():
        if name in SKIP_SCHEMAS:
            continue
        required = set(schema.get("required", []))
        lines += [f"### {name}", ""]
        if schema.get("description"):
            lines += [_cell(schema["description"]), ""]
        lines += ["| 필드 | 형식 | 필수 | 설명 |", "| --- | --- | --- | --- |"]
        for field, prop in schema.get("properties", {}).items():
            lines.append(f"| `{field}` | {_type(prop)} | {'예' if field in required else ''} | {_cell(prop.get('description', ''))} |")
        lines.append("")
    return lines


def main():
    spec = app.openapi()
    OUT.mkdir(exist_ok=True)
    (OUT / "openapi.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    info = spec["info"]
    header = [f"# {info['title']} API 명세 (v{info['version']})", "", info.get("description", ""), "",
              "코드에서 자동 생성한 문서다. 손으로 고치지 말고 `python -m scripts.export_api`로 다시 만든다.", ""]
    (OUT / "API.md").write_text("\n".join(header + endpoint_tables(spec) + schema_tables(spec)), encoding="utf-8")
    n_ops = sum(len(m) for m in spec["paths"].values())
    print(f"docs/openapi.json, docs/API.md 생성 (엔드포인트 {n_ops}개)")


if __name__ == "__main__":
    main()
