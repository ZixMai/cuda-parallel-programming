"""Measure and tabulate one frame of each coursework rendering mode."""
import argparse
import csv
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SCENES = ROOT.parents[1] / "coursework"
sys.path.insert(0, str(ROOT.parent))
from profile_counters import COUNTERS, LABELS, TIME, PASSES, write_csv

# The source counter has no suffix. Cross-check the lab counter on every launch.
BRANCH = "smsp__branch_targets_threads_divergent"
SASS = COUNTERS[2]
KEYS = (*COUNTERS[:2], BRANCH, *COUNTERS[3:], TIME)
CASES = (
    ("probe", "profile.txt", 320, 240, 10, 3, 600, ("subsamples", "resolve")),
    ("single", "preview.txt", 960, 720, 4, 1, 5400, ("render<512>",)),
    ("film", "film.txt", 1440, 1080, 10, 3, 3933, ("subsamples", "resolve") * 2),
)


def measure(program, case, report):
    name, preset, w, h, depth, samples, *_ = case
    lines = (SCENES / preset).read_text().splitlines()
    if lines[2].split()[:2] != [str(w), str(h)] or lines[8].split()[12] != "floor.data":
        raise ValueError(f"Unexpected scene for {name}")
    lines[0], lines[1], lines[-1] = "1", "frame_%d.data", f"{depth} {samples}"
    scene = "\n".join(lines) + "\n"
    command = ["ncu", "--config-file", "off", "--metrics", ",".join((*KEYS[:-1], SASS, TIME)),
               "--disable-extra-suffixes", "--log-file", "ncu.log", "--export", str(report),
               str(program), "--gpu"]
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        shutil.copyfile(SCENES / "floor.data", cwd / "floor.data")
        frame = cwd / "frame_0.data"
        def run(args):
            result = subprocess.run(args, cwd=cwd, input=scene, text=True, stdout=subprocess.PIPE)
            if result.returncode and (cwd / "ncu.log").exists():
                print((cwd / "ncu.log").read_text(), file=sys.stderr)
            result.check_returncode()
            index, _, rays = result.stdout.strip().split("\t")
            pixels = frame.read_bytes()
            frame.unlink()
            if index != "0" or int(rays) < w*h*samples*samples or len(pixels) != 8+4*w*h:
                raise ValueError(f"Invalid frame for {name}")
            return pixels, int(rays)
        gpu = run(command)
        if gpu != run([program, "--cpu"]):
            raise ValueError(f"CPU and GPU differ for {name}")
        print(f"{name}: CPU = GPU, {gpu[1]} rays", flush=True)


def extract(case, report):
    name, _, w, h, depth, samples, blocks, kernels = case
    cmd = ["ncu", "--config-file", "off", "--import", str(report), "--print-units", "base"]
    raw = subprocess.check_output(cmd + ["--page", "raw", "--csv"], text=True)
    table = csv.DictReader(io.StringIO(raw))
    units = next(table)
    if [units[k] for k in (*KEYS, SASS, PASSES)] != [
            "sector", "sector", "branches", "inst", "", "", "ns", "branches", "pass"]:
        raise ValueError(f"Unexpected metric units in {report}")
    rows = []
    for i, (kernel, row) in enumerate(zip(kernels, table, strict=True)):
        actual = (int(row["ID"]), row["Kernel Name"].split("(")[0].split()[-1],
                  row["Grid Size"], row["Block Size"])
        if actual != (i, kernel, f"({blocks}, 1, 1)", "(128, 1, 1)"):
            raise ValueError(f"Unexpected launch in {report}: {actual}")
        values = {k: int(row[k]) for k in (*KEYS, SASS, PASSES)}
        if (min(values.values()) < 0 or not values[TIME] or not values[PASSES]
                or values[BRANCH] != values[SASS]):
            raise ValueError(f"Check counters for {name} launch {i}")
        rows.append(dict(scene=name, width=w, height=h, depth=depth, ssaa=samples,
                         gpu=row["device__attribute_display_name"], launch=i, kernel=kernel,
                         blocks=blocks, threads=128, **values))
    details = subprocess.check_output(cmd + ["--page", "details", "--print-metric-name", "name"],
                                      text=True)
    return rows, f"{report.name}  {w}x{h}  D={depth}  s={samples}\n{details}"


def export(directory, rows):
    data = directory / "data"
    data.mkdir(exist_ok=True)
    write_csv(data / "counters.csv", rows)
    groups = []
    for name, _, w, h, depth, samples, _, kernels in CASES:
        for stage in [*dict.fromkeys(kernels), "total"]:
            part = [r for r in rows if r["scene"] == name and stage in ("total", r["kernel"])]
            groups.append(dict(scene=name, width=w, height=h, depth=depth, ssaa=samples,
                               stage=stage, launches=len(part),
                               **{k: sum(r[k] for r in part) for k in KEYS}))
    write_csv(data / "counter_totals.csv", groups)
    totals = [r for r in groups if r["stage"] == "total"]
    def fmt(x):
        return f"{x:,}".replace(",", r"\,")
    def table(name, records):
        with (data / name).open("w", encoding="utf-8") as out:
            for cells in records:
                print(" & ".join(cells), r"\\", file=out)
            print(r"\bottomrule", file=out)
    table("counter_rows.tex", [[label, *[fmt(r[k]) for r in totals]]
          for label, k in zip(("Запуски", *LABELS), ("launches", *KEYS[:-1]), strict=True)])
    table("counter_kernels.tex", [
        [rf"${r['width']}\times{r['height']}$", r"\texttt{" + r["stage"].split("<")[0] + "}",
         str(r["launches"]), *[fmt(r[k]) for k in KEYS[:3]],
         f"{r[TIME]/1e6:.6f}".replace(".", ",")]
        for r in groups if r["stage"] != "total"])
    table("counter_names.tex", [[label, r"\texttt{" + k.replace("_", r"\_") + "}"]
          for label, k in zip(LABELS, KEYS[:-1], strict=True)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, help="profile the compiled kp_raytracing")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    profiles = args.out.resolve() / "profiles"
    profiles.mkdir(parents=True, exist_ok=True)
    rows, logs = [], []
    for case in CASES:
        report = profiles / f"counters-{case[0]}.ncu-repz"
        if args.program:
            if report.exists():
                parser.error("Use a fresh --out directory for new measurements")
            measure(args.program.resolve(), case, report)
        launches, details = extract(case, report)
        rows.extend(launches)
        logs.append(details)
    if len({r["gpu"] for r in rows}) != 1:
        raise ValueError("Profiles came from different GPUs")
    export(args.out, rows)
    (profiles / "counters.txt").write_text("\n".join(logs), encoding="utf-8")
    print(f"{len(rows)} launches verified on {rows[0]['gpu']}")


if __name__ == "__main__":
    main()
