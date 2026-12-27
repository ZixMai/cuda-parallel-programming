"""Reproduce the lab 5 profile and extract the first three CUDA launches."""
import argparse
from array import array
import csv
import io
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PROFILES = ROOT / "profiles"
METRICS = {
    "ns": "gpu__time_duration.sum",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "barrier": "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
}


def collect(program, target):
    n = 1 << 20
    data = random.Random(0x2060).randbytes(4 * n)
    log = target.with_suffix(".log")
    run = subprocess.run(["ncu", "--set", "full", "--launch-count", "3",
                          "--import-source", "yes", "--log-file", str(log),
                          "--export", str(target), str(program.resolve())],
                         input=struct.pack("<i", n) + data, stdout=subprocess.PIPE)
    print(log.read_text())
    run.check_returncode()
    expected = array("i", sorted(array("i", data))).tobytes()
    if run.stdout != expected:
        raise ValueError("Unexpected binary output under Nsight Compute")


def extract(report):
    output = subprocess.check_output(["ncu", "--import", str(report), "--page", "raw",
                                      "--csv", "--print-units", "base"], text=True)
    data = csv.DictReader(io.StringIO(output))
    units = next(data)
    if units[METRICS["ns"]] != "ns":
        raise ValueError("Unexpected profiler time unit")
    rows = []
    for index, row in enumerate(data):
        metrics = {key: row[field] for key, field in METRICS.items()}
        kernel = row["Kernel Name"].split("(")[0].split()[-1]
        rows.append(dict(version=report.stem, kernel=kernel, launch=index, **metrics))
    if [r["kernel"] for r in rows] != ["sortBlocks<2048>", "mergeNeighbors<2048>",
                                     "mergeNeighbors<2048>"]:
        raise ValueError("Expected local sorting and two merge phases at B=2048")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, help="update the profile of the final checker")
    args = parser.parse_args()
    baseline = extract(PROFILES / "shared.ncu-repz")
    if args.program:
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "warp.ncu-repz"
            collect(args.program, report)
            final = extract(report)
            (PROFILES / report.name).write_bytes(report.read_bytes())
    else:
        final = extract(PROFILES / "warp.ncu-repz")
    with (ROOT / "data/profile.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=final[0].keys())
        writer.writeheader()
        writer.writerows(baseline + final)
    with (ROOT / "data/profile_rows.tex").open("w") as out:
        for name, row in zip(("Предварительная сортировка", "Чётная фаза", "Нечётная фаза"), final):
            print(name, "&", f'{int(row["ns"]) / 1000:.3f}', "&", row["dram_pct"],
                  "&", row["sm_pct"], "&", row["occupancy_pct"], r"\\", file=out)
        print(r"\bottomrule", file=out)
    with (ROOT / "data/comparison_rows.tex").open("w") as out:
        for index, label in ((1, "Чётная"), (2, "Нечётная")):
            for title, row in (("Shared", baseline[index]), ("Shuffle", final[index])):
                print(label, "&", title, "&", f'{int(row["ns"]) / 1000:.3f}', "&",
                      row["conflicts"], "&", row["barrier"], r"\\", file=out)
        print(r"\bottomrule", file=out)
