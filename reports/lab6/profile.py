"""Extract the three kernels of one CUDA/OpenGL frame."""
import csv
import io
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
METRICS = {
    "ns": "gpu__time_duration.sum",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
}


def main():
    report = ROOT / "profiles/frame.ncu-repz"
    raw = subprocess.check_output(["ncu", "--import", str(report), "--page", "raw",
                                   "--csv", "--print-units", "base"], text=True)
    data = csv.DictReader(io.StringIO(raw))
    units = next(data)
    if units[METRICS["ns"]] != "ns":
        raise ValueError("Unexpected time unit")
    rows = []
    for row in data:
        name = row["Kernel Name"].split("(")[0].split()[-1]
        rows.append(dict(kernel=name, **{key: row[value] for key, value in METRICS.items()}))
    if [r["kernel"] for r in rows] != ["integrate", "publish", "field"]:
        raise ValueError("Expected one physics step, VBO update and field calculation")
    with (ROOT / "data/profile.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / "data/profile_rows.tex").open("w") as out:
        for row in rows:
            print(r"\texttt{" + row["kernel"] + "}", "&", f'{int(row["ns"]) / 1000:.3f}',
                  "&", row["dram_pct"], "&", row["sm_pct"], "&", row["occupancy_pct"], r"\\", file=out)
        print(r"\bottomrule", file=out)


if __name__ == "__main__":
    main()
