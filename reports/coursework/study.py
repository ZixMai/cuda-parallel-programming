"""Validate the one-factor experiments and generate report tables and plot data."""
import csv
from pathlib import Path
import sys
from prepare import CONFIGS_1D, DATA, save_csv

AXES = {
    "view": ("Номер кадра", range(0, 240, 30), 0),
    "depth": ("Глубина трассировки", (0, 1, 2, 4, 6, 8, 10, 12), 10),
    "lights": ("Число верхних источников", range(5), 2),
}


def prepare_study(path):
    with path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    baseline = next(csv.DictReader((DATA / "sweep.csv").read_text().splitlines()))
    groups = {}
    for row in raw:
        name = row["series"]
        pair = int(row["grid"]), int(row["block"])
        group = groups.setdefault(name, {})
        if pair not in CONFIGS_1D or pair in group:
            raise ValueError(f"Bad launch at {name}: {pair}")
        if any(row[key] != baseline[key] for key in ("cpu", "gpu", "driver", "nvcc", "gcc",
                                                   "sm", "flags", "cuda_runtime", "cuda_driver_api")):
            raise ValueError("Different execution environment from the original sweep")
        depth = int(name.split("_")[1]) if name.startswith("depth_") else 10
        params = ("width", "height", "pixels", "depth", "ssaa", "cpu_reps", "gpu_reps")
        if tuple(int(row[k]) for k in params) != (320, 240, 76800, depth, 1, 3, 5):
            raise ValueError(f"Unexpected parameters: {name}")
        if (float(row["max_error"]) or int(row["mismatches"]) or int(row["rays"])<76800
                or int(row["shadows"])<0 or any(not 0 < float(row[k]) < float("inf")
                                              for k in ("cpu_ms", "gpu_ms"))):
            raise ValueError(f"Invalid measurement: {row}")
        group[pair] = row
    expected = {"view_0"} | {f"{axis}_{x}" for axis, (_, values, base) in AXES.items()
                             for x in values if x != base}
    if set(groups) != expected:
        raise ValueError("Incomplete scene study")
    for group in groups.values():
        if set(group) != set(CONFIGS_1D) or len({(r["rays"],r["shadows"],r["cpu_ms"])
                                               for r in group.values()}) != 1:
            raise ValueError("Missing or unequal launches")
    out = []
    for axis, (caption, values, base) in AXES.items():
        if out:
            out.append(r"\multicolumn{9}{@{}l}{\textit{" + caption + r"}}\\")
        chart = []
        for x in values:
            key = "view_0" if x == base else f"{axis}_{x}"
            rows = [groups[key][pair] for pair in CONFIGS_1D]
            first = rows[0]
            times = [float(first["cpu_ms"])] + [float(row["gpu_ms"]) for row in rows]
            chart.append(dict(zip(["size", "cpu_ms"]+[f"c{i}" for i in range(1,8)], [x]+times)))
            out.append(str(x)+" & "+" & ".join(f"{n:.3f}".replace(".",",") for n in times)+r"\\")
        save_csv(DATA/f"scene_{axis}.csv", chart, list(chart[0]))
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    (DATA / "scene_rows.tex").write_text("\n".join(out)+"\n")
    dest = DATA / "scene_study.csv"
    if path.resolve() != dest.resolve():
        dest.write_bytes(path.read_bytes())
    print(f"{len(groups)} scenes, {len(raw)} launches checked")


if __name__ == "__main__":
    prepare_study(Path(sys.argv[1]) if len(sys.argv)>1 else DATA / "scene_study.csv")
