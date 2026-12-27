"""Collect or re-export per-launch Nsight Compute counters for labs 4 to 6."""

import argparse
import csv
from itertools import islice
import shutil
import subprocess
import tempfile
from pathlib import Path

from profile_nvprof import matrix, numbers


ROOT = Path(__file__).resolve().parent
PROGRAMS = {4: "lab4_determinant", 5: "lab5_odd_even", 6: "lab6_scene_test"}
STAGES = {
    4: ("selectPivot", "swapAndScale", "eliminate"),
    5: ("sortBlocks", "merge_even", "merge_odd"),
    6: ("integrate", "publish", "field"),
}
COUNTERS = (
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "smsp__sass_branch_targets_threads_divergent.sum",
    "sm__sass_inst_executed_op_local.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
)
TIME = "gpu__time_duration.sum"
PASSES = "profiler__replayer_passes"
LABELS = ("Секторы при чтении", "Секторы при записи", "Расходящиеся ветвления",
          "Инструкции локальной памяти", "Конфликты при чтении", "Конфликты при записи")


def parts(lab):
    """Keep local IDs reproducible across the two recorded Gaussian elimination ranges."""
    if lab == 4:
        return (("counters-1", 0, 3646), ("counters-2", 3646, 6142))
    return (("counters", 0, 513 if lab == 5 else 3),)


def collect(lab, build, report, start, stop):
    """Keep the profiler log separate from the program's binary or text output."""
    if lab == 6:
        data, expected = b"", None
    else:
        data, expected = matrix() if lab == 4 else numbers()
    log = report.with_suffix(".log")
    command = ["ncu", "--config-file", "off", "--metrics", ",".join((*COUNTERS, TIME)),
               "--disable-extra-suffixes", "--log-file", str(log), "--export", str(report)]
    if start:
        command.extend(["--launch-skip", str(start)])
    if lab == 4 and not start:
        command.extend(["--launch-count", str(stop - start)])
    command.append(str((build / PROGRAMS[lab]).resolve()))
    if lab == 4:
        command.append("--direct")
    if lab == 6:
        command.append("--profile")
    run = subprocess.run(command, input=data, stdout=subprocess.PIPE)
    if run.returncode:
        raise RuntimeError(log.read_text()[-1500:] if log.exists() else "ncu failed")
    if lab == 6:
        if b"VBO OK, max scaled field error vs double" not in run.stdout:
            raise ValueError("Missing frame validation")
    elif run.stdout != expected:
        raise ValueError(f"Incorrect result under ncu for lab {lab}")


def launches(lab):
    """Yield the expected kernel, stage, grid and block in submission order."""
    if lab == 4:
        n = 2048
        for k in range(n):
            yield "selectPivot", 0, (1, 1, 1), (64, 1, 1)
            m = n - k - 1
            if m:
                yield "swapAndScale", 1, ((m + 255) // 256, 1, 1), (256, 1, 1)
                start = (k + 1) // 2 * 2
                grid = ((n - start + 31) // 32, (m + 7) // 8, 1)
                yield "eliminate", 2, grid, (32, 8, 1)
    elif lab == 5:
        yield "sortBlocks<2048>", 0, (512, 1, 1), (512, 1, 1)
        for phase in range(512):
            parity = phase % 2
            yield "mergeNeighbors<2048>", 1 + parity, (256 - parity, 1, 1), (512, 1, 1)
    else:
        yield "integrate", 0, (5, 1, 1), (32, 1, 1)
        yield "publish", 1, (2, 1, 1), (128, 1, 1)
        yield "field", 2, (32, 32, 1), (16, 16, 1)


def extract(lab, report, start, stop):
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="") as raw:
        subprocess.run(["ncu", "--config-file", "off", "--import", str(report),
                        "--page", "raw", "--csv", "--print-units", "base"],
                       stdout=raw, check=True)
        raw.seek(0)
        reader = csv.DictReader(raw)
        units = next(reader)
        if [units[key] for key in (*COUNTERS, TIME)] != [
                "sector", "sector", "branches", "inst", "", "", "ns"]:
            raise ValueError("Unexpected counter units")
        rows = []
        expected = islice(launches(lab), start, stop)
        for index, (kernel, stage, grid, block) in enumerate(expected, start):
            row = next(reader, None)
            if row is None:
                raise ValueError(f"Incomplete profile at launch {index}")
            name = row["Kernel Name"].split("(")[0].split()[-1]
            actual = (int(row["ID"]), name, row["Grid Size"], row["Block Size"])
            if actual != (index - start, kernel, str(grid), str(block)):
                raise ValueError(f"Unexpected launch {index} in lab {lab}: {actual}")
            # Missing metrics and n/a must never be treated as measured zeros.
            counts = {key: int(row[key]) for key in (*COUNTERS, TIME, PASSES)}
            if min(counts.values()) < 0 or not counts[TIME] or not counts[PASSES]:
                raise ValueError(f"Invalid counters at launch {index}")
            rows.append(dict(launch=index, profile=report.stem, local_id=index - start,
                             stage=STAGES[lab][stage], kernel=kernel,
                             grid=str(grid), block=str(block), gpu=row["device__attribute_display_name"],
                             **counts))
        if next(reader, None) is not None:
            raise ValueError("Unexpected extra launches")
        return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def export(lab, rows, directory):
    if len(rows) != sum(1 for _ in launches(lab)) or any(
            row["launch"] != i for i, row in enumerate(rows)):
        raise ValueError(f"Unmatched launch sequence for lab {lab}")
    if len({row["gpu"] for row in rows}) != 1:
        raise ValueError("Profiles came from different GPUs")
    data = directory / "data"
    data.mkdir(parents=True, exist_ok=True)
    groups = []
    for stage in (*STAGES[lab], "total"):
        part = rows if stage == "total" else [row for row in rows if row["stage"] == stage]
        groups.append(dict(stage=stage, launches=len(part),
                           **{key: sum(r[key] for r in part) for key in (*COUNTERS, TIME)}))
    write_csv(data / "counters.csv", rows)
    write_csv(data / "counter_totals.csv", groups)
    with (data / "counter_names.tex").open("w", encoding="utf-8") as table:
        for label, key in zip(LABELS, COUNTERS):
            print(label, "&", r"\texttt{" + key.replace("_", r"\_") + r"} \\", file=table)
        print(r"\bottomrule", file=table)
    with (data / "counter_rows.tex").open("w", encoding="utf-8") as table:
        for label, key in zip(("Запуски", *LABELS), ("launches", *COUNTERS)):
            cells = [f"{group[key]:,}".replace(",", r"\,") for group in groups]
            print(" & ".join([label, *cells]), r"\\", file=table)
        print(r"\midrule", file=table)
        times = [f"{g[TIME] / 1_000_000:.6f}".replace(".", ",") for g in groups]
        print(" & ".join(["Время ядер, мс", *times]), r"\\", file=table)
        print(r"\bottomrule", file=table)
    print(f"Lab {lab}: verified {len(rows)} launches, {rows[0]['gpu']}", flush=True)


def process(lab, directory, build):
    profiles = directory / "profiles"
    rows = []
    summary = []
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary) if build else profiles
        for name, start, stop in parts(lab):
            report = source / f"{name}.ncu-repz"
            print(f"Lab {lab}, launches {start}..{stop - 1}: {report.name}", flush=True)
            if build:
                collect(lab, build, report, start, stop)
            rows.extend(extract(lab, report, start, stop))
            summary.append(f"{report.name} (launches {start}..{stop - 1})\n".encode())
            summary.append(subprocess.check_output(
                ["ncu", "--config-file", "off", "--import", str(report), "--page", "details",
                 "--print-metric-name", "name", "--print-units", "base", "--print-summary", "per-kernel"]))
        export(lab, rows, directory)
        profiles.mkdir(parents=True, exist_ok=True)
        if build:
            for report in source.glob("*.ncu-repz"):
                shutil.copyfile(report, profiles / report.name)
        (profiles / "counters.txt").write_bytes(b"\n".join(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=int, action="append", choices=PROGRAMS)
    parser.add_argument("--build", type=Path, help="run fresh profiles using this CMake build")
    parser.add_argument("--out", type=Path, default=ROOT, help="directory containing labN folders")
    args = parser.parse_args()
    for lab in args.lab or PROGRAMS:
        process(lab, args.out / f"lab{lab}", args.build)


if __name__ == "__main__":
    main()
