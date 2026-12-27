"""Profile one full step of the checker or extract metrics from an existing report."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "profiles" / "first-step.ncu-repz"
METRICS = {
    "ns": "gpu__time_duration.sum",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sectors": "memory_l2_theoretical_sectors_global",
    "ideal": "memory_l2_theoretical_sectors_global_ideal",
}


def collect(program, target):
    n = 2048
    # Reverse identity plus a constant rank-one update, determinant 1.5.
    offset = 1 / (2 * n)
    with tempfile.TemporaryFile(mode="w+") as matrix:
        print(n, file=matrix)
        for i in range(n):
            row = [str(offset)] * n
            row[n - 1 - i] = str(1 + offset)
            print(" ".join(row), file=matrix)
        matrix.seek(0)
        run = subprocess.run(["ncu", "--set", "full", "--launch-count", "3",
                              "--import-source", "yes", "--export", str(target),
                              str(program.resolve()), "--direct"], stdin=matrix, check=True,
                             text=True, stdout=subprocess.PIPE)
        print(run.stdout)
        if "1.5000000000e+00" not in run.stdout.splitlines():
            raise ValueError("Unexpected determinant while profiling")


def extract(report):
    output = subprocess.check_output(["ncu", "--import", str(report), "--page", "raw",
                                      "--csv", "--print-units", "base"], text=True)
    data = csv.DictReader(io.StringIO(output))
    units = next(data)
    if units[METRICS["ns"]] != "ns":
        raise ValueError("Unexpected profiler time unit")
    rows = []
    for row in data:
        metrics = {key: row[field] for key, field in METRICS.items()}
        kernel = row["Kernel Name"].split("(")[0]
        rows.append(dict(kernel=kernel, **metrics))
    if [r["kernel"] for r in rows] != ["selectPivot", "swapAndScale", "eliminate"]:
        raise ValueError("Expected the three kernels of the first step")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, help="run a fresh profile in a temporary directory")
    args = parser.parse_args()
    if args.program:
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / PROFILE.name
            collect(args.program, report)
            rows = extract(report)
            PROFILE.parent.mkdir(exist_ok=True)
            PROFILE.write_bytes(report.read_bytes())
    else:
        rows = extract(PROFILE)
    with (ROOT / "data/profile.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / "data/profile_rows.tex").open("w") as out:
        for row in rows:
            print(r"\texttt{" + row["kernel"] + "} &",
                  f'{int(row["ns"]) / 1000:.3f}', "&", row["dram_pct"], "&",
                  row["sm_pct"], "&", row["occupancy_pct"], r"\\", file=out)
        print(r"\bottomrule", file=out)
