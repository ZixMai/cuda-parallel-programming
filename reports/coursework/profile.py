"""Read the hardware counters for one frame from the Nsight Compute export."""
import csv
import io
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
METRICS = {
    "ns": "gpu__time_duration.sum",
    "registers": "launch__registers_per_thread",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
}


def main():
    report=ROOT/"profiles/scene.ncu-repz"
    raw=subprocess.check_output(["ncu","--import",str(report),"--page","raw","--csv",
                                 "--print-units","base"],text=True)
    table=csv.DictReader(io.StringIO(raw))
    units=next(table)
    if units[METRICS["ns"]]!="ns":
        raise ValueError("Unexpected NCU units")
    rows=[]
    for row in table:
        kernel=row["Kernel Name"].split("(")[0].split()[-1]
        rows.append(dict(kernel=kernel,**{key:row[col] for key,col in METRICS.items()}))
    if [r["kernel"] for r in rows]!=["subsamples","resolve"]:
        raise ValueError("Expected two stages of SSAA")
    with (ROOT/"data/profile.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT/"data/profile_rows.tex").open("w") as out:
        for row in rows:
            cols = [r"\texttt{"+row["kernel"]+"}", f'{int(row["ns"])/1e6:.5f}',
                    row["registers"],row["sm_pct"],row["dram_pct"],row["occupancy_pct"]]
            print(" & ".join(cols).replace(".", ","),r"\\",file=out)
        print(r"\bottomrule",file=out)


if __name__=="__main__":
    main()
