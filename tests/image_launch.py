"""Check the kernel launch dimensions for each image size."""
import argparse
import csv
import io
from pathlib import Path
import struct
import subprocess
import tempfile

WARP_METRICS = (
    "smsp__warps_launched.sum",
    "smsp__sass_inst_executed_op_global_st.sum",
    "smsp__average_thread_inst_executed_per_inst_executed.ratio",
)


def measure(program, lab, w, h, directory):
    src, dst = directory / "in.data", directory / "out.data"
    header = struct.pack("<ii", w, h)
    with src.open("wb") as stream:
        stream.write(header)
        row = bytes.fromhex("22CC88FF") * w
        for _ in range(h):
            stream.write(row)
    data = f"{src}\n{dst}\n"
    if lab == 3:
        data += "2\n1 0 0\n1 1 1\n"
    metrics = ["launch__grid_size", "launch__block_size"]
    if lab == 2:
        metrics.extend(WARP_METRICS)
    cmd = ["ncu", "--csv", "--page", "raw", "--print-units", "base",
           "--metrics", ",".join(metrics), str(program)]
    output = subprocess.check_output(cmd, input=data, text=True)
    records = csv.DictReader(io.StringIO(output[output.index('"ID"'):]))
    rows = [r for r in records if r["ID"]]
    if len(rows) != 1:
        raise ValueError(f"{w}x{h}: expected a single kernel launch")
    launch = rows[0]
    kernel = launch["Kernel Name"].split("(")[0]
    expected = "prewittKernel" if lab == 2 else "spectralAngleKernel"
    grid = "(8, 32, 1)" if lab == 2 else "(256, 1, 1)"
    block = "(32, 8, 1)" if lab == 2 else "(256, 1, 1)"
    if (kernel != expected or launch["Grid Size"] != grid or launch["Block Size"] != block
            or int(launch["launch__grid_size"]) != 256 or int(launch["launch__block_size"]) != 256):
        raise ValueError(f"{w}x{h}: unexpected {kernel} grid or block")
    result = [w, h, kernel, grid, block, int(launch["launch__thread_count"])]
    if lab == 2:
        warp_size = int(launch["device__attribute_warp_size"])
        warps, stores, active = (launch[name] for name in WARP_METRICS)
        if (warp_size != 32 or int(warps) != 2048 or int(stores) != (w * h + 31) // 32
                or not 0 < float(active) <= 32):
            raise ValueError(f"{w}x{h}: unexpected warp counters {warps}, {stores}, {active}")
        result.extend([warp_size, warps, stores, active])
    with dst.open("rb") as stream:
        row = (bytes(4) if lab == 2 else bytes.fromhex("22CC8800")) * w
        if stream.read(8) != header or any(stream.read(len(row)) != row for _ in range(h)) or stream.read(1):
            raise ValueError(f"{w}x{h}: incorrect uniform image")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=int, choices=(2, 3))
    parser.add_argument("program", type=Path)
    parser.add_argument("sweep", type=Path)
    args = parser.parse_args()
    series = args.sweep
    if args.lab == 2 and not series.stem.endswith("_checker"):
        series = series.with_name(series.stem + "_checker.csv")
    with series.open(newline="") as stream:
        sizes = [(int(r["width"]), int(r["height"])) for r in csv.DictReader(stream)
                 if r["series"] == "checker"]
    if len(sizes) != 11 or len(set(sizes)) != 11:
        raise ValueError("Check all 11 resolutions")
    with tempfile.TemporaryDirectory() as tmp:
        results = [measure(args.program.resolve(), args.lab, w, h, Path(tmp)) for w, h in sizes]
    with (args.sweep.parent / "launches.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = ["width", "height", "kernel", "grid", "block", "threads"]
        if args.lab == 2:
            columns.extend(["warp_size", "warps_launched", "warp_stores", "avg_active_threads"])
        writer.writerow(columns)
        writer.writerows(results)
    print(f"Lab {args.lab}: {len(results)} checker launches and outputs verified")
