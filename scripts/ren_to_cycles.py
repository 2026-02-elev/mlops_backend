"""Ren SCs 원본(xls) → ⑤ 잔여 수명 입력 cycles.csv (열: cell_id, cycle, capacitance_f, esr_ohm).

    python -m scripts.ren_to_cycles --raw data/ren/raw --out data/ren/cycles.csv
    (xlrd 필요: pip install -r requirements-train.txt)

데이터: figshare "SCs" (DOI 10.6084/m9.figshare.11522082, CC BY 4.0). raw.rar를 풀면 batch1~4 폴더에 셀마다 xls가 있다.
    batch1/1.xls ...                 셀 하나 = 파일 하나
    batch3/10.xls, 10__1.xls, ...   기록이 길어 파일이 나뉜 셀. 첫 파일(N.xls)에 step·cycle 시트가 있다
시트
    step      단계별 요약: cycle, step, status(1 충전 / 0 방전), record_time(h:min:s.ms), capacity(mAh), ...
              batch2~4에는 ini_voltage(V), end_voltage(V)가 있다. batch1에는 없어서 record에서 단계별 첫·끝 전압을 구한다
    record_N  원시 기록 (1초 또는 10초 간격): cycle, step, status, ..., voltage(V), current(mA), capacity(mAh)
시험: 1.0 V ~ 2.7 V 정전류 충방전 1만 사이클. 방전 20 mA. 충전은 batch1·3·4가 20 mA, batch2는 20 → 15 → 10 → 5 mA 단계 충전

사이클마다 (마지막 방전 단계 d, 바로 앞 충전 단계 p)
    정전용량 C = 방전 전하 Q_d / (방전 시작 전압 - 방전 끝 전압)                     [F]
    내부저항 R = (충전 끝 전압 - 방전 시작 전압) / (충전 끝 전류 + 방전 전류 크기)      [Ω]
               전류가 +I_p에서 -I_d로 바뀌는 순간의 전압 점프. 전류는 단계의 Q / 시간으로 구한다
첫 사이클(0 V에서 시작하는 초기 충전)과 값이 비정상인 사이클(전압 차 0.5 V 미만, 전류 1 mA 미만)은 뺀다.
셀 ID는 b{배치}_{번호:03d} (예: b3_010).
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

FILE_RE = re.compile(r"^(\d+)(?:__(\d+))?\.xls$")
MIN_DV = 0.5          # 방전 전압 차가 이보다 작으면 정상 사이클이 아니다 [V]
MIN_CURRENT_A = 1e-3
MIN_STEP_S = 0.5


def seconds(text) -> float:
    """'h:min:s.ms' → 초."""
    if isinstance(text, (int, float)):
        return float(text) * 86400.0      # Excel 시간 형식으로 저장된 경우 (하루 = 1)
    h, m, s = str(text).split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def cell_files(raw: Path) -> dict[str, list[Path]]:
    """셀 ID → 파일 목록 (N.xls, N__1.xls, N__2.xls 순)."""
    out = defaultdict(list)
    for bdir in sorted(p for p in raw.iterdir() if p.is_dir() and p.name.startswith("batch")):
        b = bdir.name.replace("batch", "")
        for f in bdir.iterdir():
            m = FILE_RE.match(f.name)
            if m:
                out[f"b{b}_{int(m.group(1)):03d}"].append((int(m.group(2) or 0), f))
    return {cid: [f for _, f in sorted(v)] for cid, v in sorted(out.items())}


def _columns(sheet) -> dict[str, int]:
    return {str(sheet.cell_value(0, c)).strip(): c for c in range(sheet.ncols)}


def read_steps(files: list[Path]) -> list[dict]:
    """단계 목록: {cycle, step, status, seconds, q_mah, v_ini, v_end}. 전압이 step 시트에 없으면 record에서 채운다."""
    import xlrd
    wb = xlrd.open_workbook(str(files[0]), on_demand=True)
    sh = wb.sheet_by_name("step")
    col = _columns(sh)
    steps = []
    for r in range(1, sh.nrows):
        row = {"cycle": int(sh.cell_value(r, col["cycle"])), "step": int(sh.cell_value(r, col["step"])),
               "status": int(sh.cell_value(r, col["status"])),
               "seconds": seconds(sh.cell_value(r, col["record_time(h:min:s.ms)"])),
               "q_mah": float(sh.cell_value(r, col["capacity(mAh)"]))}
        if "ini_voltage(V)" in col:
            row["v_ini"] = float(sh.cell_value(r, col["ini_voltage(V)"]))
            row["v_end"] = float(sh.cell_value(r, col["end_voltage(V)"]))
        steps.append(row)
    wb.release_resources()
    if steps and "v_ini" not in steps[0]:
        first, last = _record_voltages(files)
        for row in steps:
            row["v_ini"], row["v_end"] = first.get(row["step"]), last.get(row["step"])
    return steps


def _record_voltages(files: list[Path]):
    """record 시트들에서 단계별 첫·끝 전압."""
    import xlrd
    first, last = {}, {}
    for f in files:
        wb = xlrd.open_workbook(str(f), on_demand=True)
        for name in wb.sheet_names():
            if not name.startswith("record"):
                continue
            sh = wb.sheet_by_name(name)
            col = _columns(sh)
            steps = sh.col_values(col["step"], 1)
            volts = sh.col_values(col["voltage(V)"], 1)
            for s, v in zip(steps, volts):
                s = int(s)
                if s not in first:
                    first[s] = float(v)
                last[s] = float(v)
            wb.unload_sheet(name)
        wb.release_resources()
    return first, last


def cycles_from_steps(steps: list[dict]) -> list[tuple[int, float, float]]:
    """(cycle, 정전용량 F, 내부저항 Ω). 사이클마다 마지막 방전 단계와 바로 앞 충전 단계로 계산한다."""
    by_cycle = defaultdict(list)
    for s in steps:
        by_cycle[s["cycle"]].append(s)
    out = []
    for cyc in sorted(by_cycle):
        if cyc <= 1:
            continue
        rows = sorted(by_cycle[cyc], key=lambda s: s["step"])
        dis = [i for i, s in enumerate(rows) if s["status"] == 0]
        if not dis or dis[-1] == 0:
            continue
        d, p = rows[dis[-1]], rows[dis[-1] - 1]
        if p["status"] != 1 or None in (d["v_ini"], d["v_end"], p["v_end"]):
            continue
        if d["seconds"] < MIN_STEP_S or p["seconds"] < MIN_STEP_S:
            continue
        dv = d["v_ini"] - d["v_end"]
        i_d = d["q_mah"] * 3.6 / d["seconds"]          # 방전 전류 크기 [A]
        i_p = p["q_mah"] * 3.6 / p["seconds"]          # 충전 끝 단계 전류 [A]
        if dv < MIN_DV or i_d < MIN_CURRENT_A or i_p < MIN_CURRENT_A:
            continue
        cap = d["q_mah"] * 3.6 / dv
        esr = (p["v_end"] - d["v_ini"]) / (i_p + i_d)
        out.append((cyc, cap, esr))
    return out


def convert_cell(args) -> tuple[str, list, str | None]:
    cid, files = args
    try:
        return cid, cycles_from_steps(read_steps(files)), None
    except Exception as e:      # 깨진 파일 하나 때문에 전체가 멈추지 않게, 이유를 남기고 건너뛴다
        return cid, [], f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="raw.rar를 푼 폴더 (batch1~4가 들어 있음)")
    ap.add_argument("--out", required=True, help="cycles.csv 경로")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cells", default="", help="일부 셀만 (쉼표, 확인용)")
    a = ap.parse_args()
    cells = cell_files(Path(a.raw))
    if a.cells:
        keep = set(a.cells.split(","))
        cells = {k: v for k, v in cells.items() if k in keep}
    print(f"셀 {len(cells)}개 변환 (workers {a.workers})", flush=True)
    results = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for cid, rows, err in ex.map(convert_cell, cells.items()):
            results[cid] = rows
            print(f"  {cid}: {len(rows)} 사이클" + (f"  실패 {err}" if err else ""), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell_id", "cycle", "capacitance_f", "esr_ohm"])
        for cid in sorted(results):
            for cyc, cap, esr in results[cid]:
                w.writerow([cid, cyc, f"{cap:.6f}", f"{esr:.6f}"])
    failed = [c for c, r in results.items() if not r]
    print(f"저장: {out} (셀 {len(results) - len(failed)}개, 행 {sum(len(r) for r in results.values())})")
    if failed:
        print("변환 못 한 셀:", failed, file=sys.stderr)


if __name__ == "__main__":
    main()
