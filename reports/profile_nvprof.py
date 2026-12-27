"""Measure full GPU kernel totals for the same inputs as the Nsight Compute profiles."""

import argparse
from array import array
import csv
import io
from pathlib import Path
import random
import struct
import subprocess


def matrix():
    n = 2048
    offset = 1 / (2 * n)
    base, diagonal = str(offset).encode(), str(1 + offset).encode()
    row = [base] * n
    data = io.BytesIO()
    data.write(f"{n}\n".encode())
    for i in reversed(range(n)):
        row[i] = diagonal
        data.write(b" ".join(row) + b"\n")
        row[i] = base
    return data.getvalue(), b"1.5000000000e+00\n"


def numbers():
    n = 1 << 20
    raw = random.Random(0x2060).randbytes(4 * n)
    return struct.pack("<i", n) + raw, array("i", sorted(array("i", raw))).tobytes()


def measure(profiler, program, problem, calls, options=()):
    data, expected = problem()
    result = subprocess.run(
        [profiler, "--csv", "--normalized-time-unit", "ms", "--profile-api-trace", "none",
         f"./{program.name}", *options], cwd=program.parent, input=data, capture_output=True)
    log = result.stderr.decode()
    if result.returncode or result.stdout != expected:
        raise RuntimeError(f"Failed under nvprof: {program.name}\n{log}")
    lines = [line for line in log.splitlines() if line.startswith('"GPU activities"')]
    rows = []
    for _, _, time, count, avg, low, high, name in csv.reader(lines):
        if name.startswith("["):
            continue
        kernel = name.split("(")[0].split("<")[0].split()[-1]
        rows.append((kernel, int(count), float(time), float(avg), float(low), float(high)))
    if (len(rows) != len(calls) or {r[0]: r[1] for r in rows} != calls
            or any(r[2] <= 0 for r in rows)):
        raise ValueError(f"Unexpected kernel profile\n{log}")
    return log, rows


def write_table(directory, rows):
    total = sum(row[2] for row in rows)
    lines = []
    for name, calls, elapsed, *_ in rows:
        values = f"{elapsed:.3f} & {elapsed / total * 100:.2f}".replace(".", ",")
        lines.append(rf"\texttt{{{name}}} & {calls} & {values} \\")
    (directory / "data/nvprof_rows.tex").write_text(
        "\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--nvprof", default="nvprof")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if Path(args.nvprof).is_file():
        args.nvprof = str(Path(args.nvprof).resolve())
    version = subprocess.check_output([args.nvprof, "--version"], text=True,
                                      stderr=subprocess.STDOUT).strip()
    for lab, program, problem, calls in [
            (4, "lab4_determinant", matrix, {"selectPivot": 2048, "swapAndScale": 2047, "eliminate": 2047}),
            (5, "lab5_odd_even", numbers, {"sortBlocks": 1, "mergeNeighbors": 512})]:
        options = ("--direct",) if lab == 4 else ()
        log, rows = measure(args.nvprof, args.build / program, problem, calls, options)
        directory = args.out / f"lab{lab}"
        (directory / "profiles").mkdir(parents=True, exist_ok=True)
        (directory / "data").mkdir(exist_ok=True)
        (directory / "profiles/nvprof.log").write_text(f"{version}\n{log}", encoding="utf-8")
        with (directory / "data/nvprof.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["kernel", "calls", "total_ms", "mean_ms", "min_ms", "max_ms"])
            writer.writerows(rows)
        write_table(directory, rows)
        print(f"Lab {lab}: output verified, {sum(r[1] for r in rows)} launches")
        print(log)


if __name__ == "__main__":
    main()
