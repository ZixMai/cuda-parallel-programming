"""Derive tables and chart input from verified CUDA-event measurements."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIGS_1D = ((1, 32), (4, 64), (16, 128), (64, 256),
              (256, 256), (512, 512), (1024, 1024))
CONFIGS_2D = (((1, 1), (8, 4)), ((2, 2), (8, 8)),
              ((4, 4), (16, 8)), ((8, 8), (16, 16)),
              ((16, 16), (16, 16)), ((32, 16), (32, 16)),
              ((32, 32), (32, 32)))
PREWITT_CHECKER = ((8, 32), (32, 8))
PREWITT_CONFIGS = CONFIGS_2D + (PREWITT_CHECKER,)


def read(lab, filename="sweep.csv"):
    with (ROOT / f"lab{lab}/data" / filename).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def save_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def config_key(row, lab):
    if lab in (2, 4):
        return ((int(row["grid_x"]), int(row["grid_y"])),
                (int(row["block_x"]), int(row["block_y"])))
    return int(row["grid"]), int(row["block"])


def config_table(configurations, is_2d):
    lines = []
    for index, (grid, block) in enumerate(configurations, start=1):
        if is_2d:
            grid_label = f"${grid[0]}\\times{grid[1]}$"
            block_label = f"${block[0]}\\times{block[1]}$"
            threads = grid[0] * grid[1] * block[0] * block[1]
        else:
            grid_label, block_label = str(grid), str(block)
            threads = grid * block
        lines.append(f"$C_{index}$ & {grid_label} & {block_label} & {threads:,} " + r"\\")
    return "\n".join(lines).replace(",", r"\,") + "\n\\bottomrule\n"


IMAGE_SIZES = ((64, 64), (257, 129), (512, 512), (1280, 720), (1024, 1024),
               (1920, 1080), (2560, 1440), (2048, 2048), (3840, 2160),
               (4096, 4096), (8192, 8192))


def image_tables(lab, grouped, large_rows):
    configs = PREWITT_CONFIGS if lab == 2 else CONFIGS_1D
    checker = PREWITT_CHECKER if lab == 2 else configs[4]
    extra = (tuple(((k, k), (16, 16)) for k in (64, 128, 256)) if lab == 2 else
             tuple((k, 256) for k in (2048, 4096, 8192)))
    sizes = {w*h: (w, h) for w, h in IMAGE_SIZES}
    large = defaultdict(dict)
    for row in large_rows:
        key, size = config_key(row, lab), int(row["pixels"])
        if key in large[size]:
            raise ValueError(f"Duplicate large grid {key} at {size}")
        large[size][key] = row
    if set(grouped) != set(sizes) or set(large) != set(sizes):
        raise ValueError("Missing or unexpected image size")
    machine = None
    fixed_rows, fixed_csv, large_table = [], [], []
    for n, (w, h) in sizes.items():
        if set(grouped[n]) != set(configs) or set(large[n]) != set(extra):
            raise ValueError(f"Incomplete launch set at {w}x{h}")
        ref = grouped[n][checker]
        cpu = float(ref["cpu_ms"])
        for key, row in (grouped[n] | large[n]).items():
            role = "checker" if key == checker else "large" if key in extra else "comparison"
            meta = tuple(row[k] for k in ("cpu", "gpu", "sm", "driver", "memory_bytes", "nvcc",
                                          "cuda_runtime", "cuda_driver_api", "host_compiler", "sm_arch"))
            if machine is None:
                machine = meta
            if (meta != machine or any(x in ("", "unknown") for x in meta)
                    or (int(row["width"]), int(row["height"])) != (w, h)
                    or row["series"] != role or int(row["seed"]) != 0x2060
                    or (int(row["cpu_reps"]), int(row["gpu_reps"])) != (5, 7)
                    or float(row["cpu_ms"]) != cpu or not 0 < cpu < math.inf
                    or not 0 < float(row["gpu_ms"]) < math.inf
                    or (lab == 2 and int(row["max_difference"]) not in (0, 1))
                    or (lab == 3 and (int(row["mismatches"]) != 0 or int(row["classes"]) != 8
                                      or int(row["samples_per_class"]) != 64))):
                raise ValueError(f"Invalid image experiment at {w}x{h} for {key}")
        gpu = float(ref["gpu_ms"])
        if lab == 2 and w % 32 == 0:
            active = min(256, w) * min(256, h)
            limit = ((w + 255) // 256) * ((h + 255) // 256)
        else:
            active = min(65536, n)
            limit = (n + 65535) // 65536
        fixed_csv.append(dict(ref, speedup=cpu/gpu, active_threads=active, max_pixels=limit))
        label = f"{w} " + r"$\times$ " + str(h)
        useful = f"{active:,}".replace(",", r"\,")
        fixed_rows.append(f"{label} & {useful} & {limit} & {cpu:.6g} & {gpu:.6g} & "
                          f"{cpu/gpu:.5g} " + r"\\")
        large_table.append(label + " & " + " & ".join(
            f"{float(large[n][key]['gpu_ms']):.5g}" for key in extra) + r"\\")
    return fixed_csv, fixed_rows, large_table


def check_image_launches(lab, fixed, launches):
    """Compare recorded launch dimensions with the measured checker series."""
    kernel = "prewittKernel" if lab == 2 else "spectralAngleKernel"
    expected = {}
    for row in fixed:
        grid, block = config_key(row, lab)
        grid = (*grid, 1) if lab == 2 else (grid, 1, 1)
        block = (*block, 1) if lab == 2 else (block, 1, 1)
        expected[row["width"], row["height"]] = (
            kernel, str(grid), str(block), math.prod(grid) * math.prod(block))
    for row in launches:
        size = row["width"], row["height"]
        actual = row["kernel"], row["grid"], row["block"], int(row["threads"])
        if expected.pop(size, None) != actual:
            raise ValueError(f"Unexpected checker launch at {size}: {actual}")
        if lab == 2:
            w, h = map(int, size)
            if (int(row["warp_size"]) != 32 or int(row["warps_launched"]) != 2048
                    or int(row["warp_stores"]) != (w * h + 31) // 32
                    or not 0 < float(row["avg_active_threads"]) <= 32):
                raise ValueError(f"Unexpected warp counters at {size}")
    if expected:
        raise ValueError(f"Missing checker launches at {list(expected)}")


def check_determinant(row):
    cpu, gpu = float(row["cpu_det"]), float(row["gpu_det"])
    error = float(row["relative_error"])
    if (not all(math.isfinite(x) for x in (cpu, gpu, error)) or cpu == 0
            or not math.isclose(abs((gpu - cpu) / cpu), error, rel_tol=1e-12)
            or error > 1e-10 or int(row["seed"]) != 0x2060 + int(row["n"])
            or any(int(row[x]) != 5 for x in ("cpu_reps", "gpu_reps"))
            or any(not 0 < float(row[x]) < math.inf for x in ("cpu_ms", "gpu_ms"))):
        raise ValueError(f"Invalid determinant measurement: {row}")
    return error


def extra_grids(grouped):
    times = defaultdict(dict)
    for row in read(4, "extra.csv"):
        check_determinant(row)
        n = int(row["n"])
        ref = next(iter(grouped[n].values()))
        if any(row[key] != ref[key] for key in ("seed", "cpu_det", "gpu_det", "gpu", "driver")):
            raise ValueError(f"Inconsistent extra measurement: {row}")
        grid, block = config_key(row, 4)
        key = (row["grid_mode"], grid, block)
        if key in times[n]:
            raise ValueError(f"Duplicate extra configuration: {row}")
        times[n][key] = float(row["gpu_ms"])
    if set(times) != {1024, 1536, 2048}:
        raise ValueError("Incomplete large-grid experiment")
    lines = []
    for n, data in sorted(times.items()):
        keys = [("fixed", (64, 64), (32, 8)), ("fixed", (128, 128), (16, 16)),
                ("covering", (n // 32, n // 8), (32, 8))]
        if set(data) != set(keys):
            raise ValueError(f"Unexpected extra configurations at n={n}")
        lines.append(str(n) + " & " + " & ".join(f"{data[k]:.3f}" for k in keys) + r"\\")
    return "\n".join(lines) + "\n\\bottomrule\n"


def check_sorting(row):
    n = int(row["n"])
    repetitions = 5 if n <= 262144 else 3
    if (int(row["mismatches"]) != 0 or int(row["seed"]) != 0x2060 + n
            or int(row["gpu_reps"]) != repetitions or not 0 < float(row["gpu_ms"]) < math.inf):
        raise ValueError(f"Invalid sorting measurement: {row}")
    if row["series"] == "main":
        if (row["grid_mode"] != "fixed" or int(row["tile"]) != 2048
                or int(row["cpu_reps"]) != repetitions
                or not 0 < float(row["cpu_ms"]) < math.inf):
            raise ValueError(f"Invalid CPU comparison: {row}")


def sorting_experiments(grouped):
    expected = {1024, 2048, 4097, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576}
    if set(grouped) != expected:
        raise ValueError("Incomplete sorting sweep")
    for n, configs in grouped.items():
        if (len({r["cpu_ms"] for r in configs.values()}) != 1
                or any(r["series"] != "main" for r in configs.values())):
            raise ValueError(f"Inconsistent sorting measurements at n={n}")
    rows = read(5, "extra.csv")
    all_rows = rows + [r for configs in grouped.values() for r in configs.values()]
    for name in ("cpu", "gpu", "sm", "driver", "cuda_runtime", "nvcc", "gcc"):
        if len({r[name] for r in all_rows}) != 1:
            raise ValueError(f"Inconsistent metadata: {name}")
    tiles, grids = {}, {}
    for row in rows:
        check_sorting(row)
        n, tile = int(row["n"]), int(row["tile"])
        grid, block = config_key(row, 5)
        if (row["series"] == "tile" and row["grid_mode"] == "covering"
                and block == 512 and grid * tile == n):
            tiles[n, tile] = float(row["gpu_ms"])
        elif (row["series"] == "grid" and row["grid_mode"] == "fixed"
              and n == 1048576 and tile == 256 and block == 128):
            grids[grid] = float(row["gpu_ms"])
        else:
            raise ValueError(f"Unexpected sorting experiment: {row}")
    sizes = (65536, 262144, 1048576, 4194304)
    lengths = (512, 1024, 2048, 4096)
    if (set(tiles) != {(n, b) for n in sizes for b in lengths}
            or set(grids) != {512, 1024, 2048, 4096, 8192} or len(rows) != len(tiles) + len(grids)):
        raise ValueError("Incomplete or duplicate sorting experiments")
    lines = []
    for n in sizes:
        label = f"{n:,}".replace(",", r"\,")
        lines.append(label + " & " + " & ".join(f"{tiles[n, b]:.3f}" for b in lengths) + r"\\")
    grid_line = " & ".join(f"{grids[g]:.3f}" for g in sorted(grids)) + r"\\"
    return "\n".join(lines) + "\n\\bottomrule\n", grid_line + "\n\\bottomrule\n"


def write_series(directory, grouped, lab, representative, prefix=""):
    is_2d = lab in (2, 4) or prefix == "field_"
    configurations = PREWITT_CONFIGS if lab == 2 else CONFIGS_2D if is_2d else CONFIGS_1D
    gpu_columns = [f"c{i}" for i in range(1, len(configurations) + 1)]
    if representative not in grouped:
        raise ValueError(f"Missing representative size {representative}")
    best_rows, best_csv, sizes_csv, timing_rows, speedups_csv = [], [], [], [], []
    for size, by_config in sorted(grouped.items()):
        if set(by_config) != set(configurations):
            raise ValueError(f"Incomplete configuration sweep at size {size}")
        best = min(by_config.values(), key=lambda row: float(row["gpu_ms"]))
        cpu, gpu = float(best["cpu_ms"]), float(best["gpu_ms"])
        speedup = cpu / gpu
        if lab in (1, 4, 5, 6):
            size_label = f"{size:,}".replace(",", r"\,")
        else:
            size_label = f"{best['width']} $\\times$ {best['height']}"
        if is_2d:
            grid_label = f"${best['grid_x']}\\times{best['grid_y']}$"
            block_label = f"${best['block_x']}\\times{best['block_y']}$"
        else:
            grid_label, block_label = ((best["grid_x"], best["block_x"]) if lab == 6 else
                                       (best["grid"], best["block"]))
        precision = ".5g" if lab in (2, 3, 4, 5, 6) else ".4f"
        cpu_label = f"{cpu:.6f}" if lab == 6 and cpu < 1e-4 else f"{cpu:{precision}}"
        best_rows.append(f"{size_label} & {cpu_label} & {gpu:{precision}} & {speedup:.4g} & "
                         f"{grid_label} & {block_label} " + r"\\")
        best_csv.append(dict(size=size, cpu_ms=cpu, gpu_ms=gpu, speedup=speedup))
        measured = dict(size=size, cpu_ms=cpu, **{
            f"c{i}": float(by_config[config]["gpu_ms"])
            for i, config in enumerate(configurations, start=1)
        })
        sizes_csv.append(measured)
        timing_rows.append(
            f"{size_label} & " + " & ".join(
                cpu_label if lab == 6 and column == "cpu_ms" else
                f"{measured[column]:.5g}" if lab in (2, 3, 4, 5, 6) else f"{measured[column]:.6g}"
                for column in ("cpu_ms", *gpu_columns)
            ) + r"\\"
        )
        if cpu <= 0 or any(measured[column] <= 0 for column in gpu_columns):
            raise ValueError(f"Nonpositive timing at size {size}")
        speedups_csv.append(dict(size=size, cpu_ref=1, **{
            column: cpu / measured[column] for column in gpu_columns
        }))

    save_csv(directory / f"{prefix}best.csv", best_csv, ["size", "cpu_ms", "gpu_ms", "speedup"])
    (directory / f"{prefix}best_rows.tex").write_text(
        "\n".join(best_rows) + "\n\\bottomrule\n", encoding="utf-8")
    (directory / f"{prefix}configuration_rows.tex").write_text(
        config_table(configurations, is_2d), encoding="utf-8")
    save_csv(directory / f"{prefix}configs_by_size.csv", sizes_csv,
             ["size", "cpu_ms", *gpu_columns])
    (directory / f"{prefix}timing_rows.tex").write_text(
        "\n".join(timing_rows) + "\n\\bottomrule\n", encoding="utf-8")
    save_csv(directory / f"{prefix}speedups_by_size.csv", speedups_csv,
             ["size", "cpu_ref", *gpu_columns])
    reference = grouped[representative]
    configs = [dict(variant=0, ms=float(next(iter(reference.values()))["cpu_ms"]))]
    configs.extend(dict(variant=i, ms=float(reference[config]["gpu_ms"]))
                   for i, config in enumerate(configurations, start=1))
    save_csv(directory / f"{prefix}configs.csv", configs, ["variant", "ms"])

def prepare_scene(directory):
    series = {"physics": defaultdict(dict), "field": defaultdict(dict)}
    sizes = {"physics": {1, 32, 64, 150, 257, 512, 1024, 2048, 4096},
             "field": {2, 32, 64, 127, 256, 384, 512, 768, 1024}}
    extra = {}
    rows = read(6)
    for key in ("cpu", "gpu", "driver", "memory_bytes", "sm", "cuda_driver_api",
                "cuda_runtime", "nvcc", "gcc"):
        if len({r[key] for r in rows}) != 1 or rows[0][key] in ("", "unknown"):
            raise ValueError(f"Inconsistent scene metadata for {key}")
    for row in rows:
        kind = row["series"]
        n, width = int(row["n"]), int(row["width"])
        size = width if kind == "field" else n
        grid, block = config_key(row, 2)
        if (row["mode"] not in ("fixed", "extra") or
                (kind == "physics" and (width or grid[1] != 1 or block[1] != 1)) or
                (kind == "field" and n != 150) or
                size not in sizes[kind] or int(row["seed"]) != 0x2060 or
                int(row["cpu_reps"]) != 7 or int(row["gpu_reps"]) != 11 or
                any(not 0 < float(row[key]) < math.inf for key in ("cpu_ms", "gpu_ms")) or
                not 0 <= float(row["max_scaled_error"]) <= 5e-5 or
                not 0 <= float(row["max_abs_error"]) < math.inf or int(row["mismatches"])):
            raise ValueError(f"Invalid scene row: {row}")
        key = (grid[0], block[0]) if kind == "physics" else (grid, block)
        if row["mode"] == "extra":
            target = extra
            key = (kind, size, key)
        else:
            target = series[kind][size]
        if key in target:
            raise ValueError(f"Duplicate measurement: {key}")
        target[key] = row
    expected = [("physics", 150, (5, 32)), ("field", 512, ((32, 32), (16, 16)))]
    expected += [("field", 1024, (grid, (16, 16)))
                 for grid in ((32, 32), (64, 32), (64, 64), (128, 64))]
    if set(expected) != set(extra):
        raise ValueError("Missing or unexpected extra grids")
    for kind, by_size in series.items():
        if set(by_size) != sizes[kind]:
            raise ValueError(f"Incomplete size sweep for {kind}")
        for size, data in by_size.items():
            others = [r for (s, n, _), r in extra.items() if s == kind and n == size]
            if len({r["cpu_ms"] for r in [*data.values(), *others]}) != 1:
                raise ValueError(f"Inconsistent CPU baseline at {size}")
        write_series(directory, by_size, 6, 150 if kind == "physics" else 512, kind + "_")
    lines = []
    for key in expected:
        kind, size, config = key
        kind_label = "Шаг" if kind == "physics" else "Поле"
        grid, block = (str(v) if isinstance(v, int) else "$" + rf"{v[0]}\times{v[1]}$" for v in config)
        row = extra[key]
        ms = float(row["gpu_ms"])
        lines.append(f"{kind_label} & {size} & {grid} & {block} & {ms:.5g} & "
                     f"{float(row['cpu_ms']) / ms:.4g} " + r"\\")
    (directory / "extra_rows.tex").write_text(
        "\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")


def prepare(lab):
    directory = ROOT / f"lab{lab}/data"
    if lab == 6:
        return prepare_scene(directory)
    grouped = defaultdict(dict)
    rows = read(lab)
    if lab == 2:
        checker_rows = read(lab, "sweep_checker.csv")
        if (len(checker_rows) != len(IMAGE_SIZES)
                or any(row["series"] != "checker" for row in checker_rows)):
            raise ValueError("Expected one checker launch per image size")
        rows.extend(checker_rows)
    for row in rows:
        if lab == 5:
            check_sorting(row)
        error = (float(row["max_abs_error"]) if lab == 1 else
                 int(row["max_difference"]) if lab == 2 else
                 check_determinant(row) if lab == 4 else int(row["mismatches"]))
        if error > (1 if lab == 2 else 1e-10):
            raise ValueError(f"Invalid lab {lab} row: {row}")
        size = int(row["n"] if lab in (1, 4, 5) else row["pixels"])
        config = config_key(row, lab)
        if config in grouped[size]:
            raise ValueError(f"Duplicate configuration at size {size}: {config}")
        grouped[size][config] = row

    if lab in (2, 3):
        fixed, fixed_rows, large_rows = image_tables(lab, grouped, read(lab, "sweep_large.csv"))
        if (directory / "launches.csv").exists():
            check_image_launches(lab, fixed, read(lab, "launches.csv"))
        save_csv(directory / "fixed.csv", fixed, list(fixed[0]))
        for name, rows in (("fixed", fixed_rows), ("large", large_rows)):
            (directory / f"{name}_rows.tex").write_text(
                "\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")
    if lab == 4:
        if set(grouped) != {16, 32, 64, 127, 256, 512, 768, 1024, 1536, 2048}:
            raise ValueError("Incomplete matrix size sweep")
        for size, by_config in grouped.items():
            if (any(row["grid_mode"] != "fixed" for row in by_config.values()) or
                    any(len({row[key] for row in by_config.values()}) != 1
                        for key in ("cpu_ms", "cpu_det", "gpu", "driver", "cuda_runtime"))):
                raise ValueError(f"Inconsistent measurements at n={size}")
        extra_rows = extra_grids(grouped)
    if lab == 5:
        tile_rows, grid_row = sorting_experiments(grouped)
    representative = {4: 2048, 5: 1_048_576}.get(lab, 4_194_304)
    write_series(directory, grouped, lab, representative)

    if lab == 4:
        (directory / "extra_rows.tex").write_text(extra_rows, encoding="utf-8")
    if lab == 5:
        (directory / "tile_rows.tex").write_text(tile_rows, encoding="utf-8")
        (directory / "grid_row.tex").write_text(grid_row, encoding="utf-8")

    if lab in (2, 3):
        for table in ("fixed", "large", "timing", "best"):
            path = directory / f"{table}_rows.tex"
            path.write_text(path.read_text(encoding="utf-8").replace(".", ","), encoding="utf-8")
        formats = {"hd": (1280, 720), "fhd": (1920, 1080),
                   "qhd": (2560, 1440), "uhd": (3840, 2160)}
        screen_rows = []
        configs = PREWITT_CONFIGS if lab == 2 else CONFIGS_1D
        for variant in range(len(configs) + 1):
            values = {"variant": variant}
            for name, (width, height) in formats.items():
                samples = grouped[width * height]
                values[name] = (float(samples[configs[0]]["cpu_ms"]) if variant == 0 else
                                float(samples[configs[variant - 1]]["gpu_ms"]))
            screen_rows.append(values)
        save_csv(directory / "screen_configs.csv", screen_rows,
                 ["variant", *formats])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=int, action="append", choices=(1, 2, 3, 4, 5, 6))
    for number in parser.parse_args().lab or (1, 2, 3, 4, 5, 6):
        prepare(number)
