"""Validate all measured series, then write the tables and PGFPlots inputs."""
import csv
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from prepare_data import CONFIGS_1D, config_table, save_csv

DATA = ROOT / "data"
SIZES = [(32,24),(64,48),(128,96),(257,129),(320,240),(480,360),(640,480),(960,720)]


def tex(name, records):
    with (DATA / f"{name}.tex").open("w") as out:
        for record in records:
            print(" & ".join(str(x).replace(".", ",") for x in record),r"\\",file=out)
        print(r"\bottomrule",file=out)


def validate(path):
    with path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    if len(raw)!=70:
        raise ValueError(f"{len(raw)} rows, expected 70")
    meta = ("cpu","gpu","sm","memory_bytes","driver","cuda_driver_api","cuda_runtime",
            "nvcc","gcc","flags")
    if len({tuple(row[col] for col in meta) for row in raw})!=1:
        raise ValueError("Hardware/software changed within the sweep")
    if any(raw[0][key] in ("","unknown") for key in meta):
        raise ValueError("Missing machine metadata")
    cases = {}
    baseline = {}
    for row in raw:
        w,h,n,d,s,g,b = (int(row[k]) for k in ("width","height","pixels","depth","ssaa","grid","block"))
        cpu, gpu = (float(row[k]) for k in ("cpu_ms","gpu_ms"))
        rays, shadows = (int(row[k]) for k in ("rays","shadows"))
        if (n!=w*h or not (0<cpu<math.inf and 0<gpu<math.inf) or rays<n*s*s or shadows<0 or
                int(row["mismatches"]) or float(row["max_error"]) or
                (int(row["cpu_reps"]),int(row["gpu_reps"]))!=(3,5)):
            raise ValueError(row)
        key=(w,h,d,s)
        if baseline.setdefault(key,(cpu,rays,shadows))!=(cpu,rays,shadows):
            raise ValueError(f"Different work at {key}")
        index=(row["series"],w,h,d,s,g,b)
        if index in cases:
            raise ValueError(f"Duplicate row {index}")
        cases[index]=(cpu,gpu)
    return cases


def prepare(path):
    cases=validate(path)
    timings,best,series,gains,large,stages=[],[],[],[],[],[]
    for i,(w,h) in enumerate(SIZES):
        results=[cases["fixed",w,h,4,1,g,b] for g,b in CONFIGS_1D]
        label=f"$ {w} "+r"\times "+f"{h}$"
        cpu=results[0][0]
        times=[r[1] for r in results]
        j=times.index(min(times))
        timings.append([label]+[f"{v:.5g}" for v in [cpu]+times])
        best.append([label,f"{cpu:.5g}",f"{times[j]:.5g}",f"{cpu/times[j]:.4g}",
                     *CONFIGS_1D[j]])
        series.append(dict(size=i,pixels=w*h,cpu_ms=cpu,
                           **{f"c{k}":t for k,t in enumerate(times,1)}))
        gains.append(dict(size=i,pixels=w*h,cpu_ref=1,
                          **{f"c{k}":cpu/t for k,t in enumerate(times,1)}))
    at_size=[dict(variant=i,ms=t) for i,t in enumerate([cpu]+times)]
    for grid in (512,1024,2048,4096,5400,8192):
        cpu,gpu=cases["large",960,720,4,1,grid,128]
        large.append([grid,128,grid*128,f"{gpu:.5f}",f"{cpu/gpu:.2f}"])
    for w,h,s in ((320,240,1),(320,240,2),(320,240,3),(960,720,3)):
        grid=min(2048,w*h//128)
        cpu,fused=cases["fused",w,h,10,s,grid,128]
        _,split=cases["split",w,h,10,s,grid,128]
        stages.append([f"$ {w} "+r"\times "+f"{h}$",s,grid,f"{cpu:.3f}",
                       f"{fused:.3f}",f"{split:.3f}",f"{fused/split:.2f}"])
    for name,rows in [("times",series),("speedups",gains),("configs",at_size)]:
        save_csv(DATA/f"{name}.csv",rows,list(rows[0]))
    (DATA/"pairs.tex").write_text(config_table(CONFIGS_1D, is_2d=False))
    for name,rows in [("timing",timings),("best",best),("large",large),("stages",stages)]:
        tex(name,rows)
    if path.resolve()!=(DATA/"sweep.csv").resolve():
        (DATA/"sweep.csv").write_bytes(path.read_bytes())


def film():
    rows=list(csv.reader((DATA/"film.tsv").read_text().splitlines(),delimiter="\t"))
    if len(rows)!=240 or any(int(r[0])!=i or not 0<float(r[1])<math.inf or
                            int(r[2])<1440*1080*9 for i,r in enumerate(rows)):
        raise ValueError("Film statistics are incomplete")
    times=[float(r[1]) for r in rows]
    print("Film min / median / max / sum, ms:",min(times),statistics.median(times),
          max(times),sum(times))
    print("Rays:",sum(int(r[2]) for r in rows))
    tex("film_rows",[[r[0], f"{float(r[1]):.3f}",f"{int(r[2]):,}".replace(",",r"\,")]
                     for r in rows[::60]])


if __name__=="__main__":
    prepare(Path(sys.argv[1]) if len(sys.argv)>1 else DATA/"sweep.csv")
    if (DATA/"film.tsv").exists():
        film()
