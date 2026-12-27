"""Binary checker tests for lab 5. Add --large for the full 16 million integers."""
import argparse
from array import array
from pathlib import Path
import random
import struct
import subprocess

LOW, HIGH = -(1 << 31), (1 << 31) - 1
SAMPLE = bytes.fromhex(
    "0A000000 00000000 09000000 08000000 07000000 06000000 "
    "05000000 04000000 03000000 02000000 01000000"
)
ANSWER = bytes.fromhex(
    "00000000 01000000 02000000 03000000 04000000 "
    "05000000 06000000 07000000 08000000 09000000"
)


def verify(program, raw, expected):
    run = subprocess.run([program], input=raw, capture_output=True, timeout=180)
    if run.returncode or run.stdout != expected:
        raise AssertionError(f"n={len(expected)//4}, exit {run.returncode}, "
                             f"wrote {len(run.stdout)} bytes, stderr={run.stderr!r}")
    return run.stdout


def check(program, data):
    raw = struct.pack("<i", len(data)) + array("i", data).tobytes()
    verify(program, raw, array("i", sorted(data)).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--large", action="store_true")
    mode.add_argument("--example", action="store_true")
    args = parser.parse_args()
    program = args.program.resolve()
    sample = verify(program, SAMPLE, ANSWER)
    if args.example:
        print("Input  ", *struct.unpack("<10i", SAMPLE[4:]))
        print("Output ", *struct.unpack("<10i", sample))
        print("All 40 bytes match the assignment.")
        return
    cases = [[], [LOW], [HIGH, LOW], [2, -1, 0, -1, 2],
             [LOW, HIGH, HIGH, 0, -1, LOW, HIGH], [42] * 9001,
             range(-5000, 5000), range(11001, -1, -1),
             [HIGH] * 2048 + [LOW] * 2049,
             [0] * 1024 + [3] * 1024 + [-2] * 1024 + [1] * 1024,
             [LOW, HIGH] * 3501]
    for values in cases:
        check(program, values)
    rng = random.Random(0x2060)
    sizes = [31, 32, 33, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049,
             3072, 3073, 4095, 4096, 4097, 8193, 65537, 131071, 131072, 131073,
             133121, 1048575, 1048576, 1048577]
    for n in sizes:
        a = array("i", rng.randbytes(4 * n))
        a[0], a[-1] = HIGH, LOW
        check(program, a)
    print(f"{1 + len(cases) + len(sizes)} binary comparisons passed")
    malformed = [b"", struct.pack("<i", -1), struct.pack("<i", 16_000_001),
                 struct.pack("<ii", 2, HIGH)]
    for raw in malformed:
        run = subprocess.run([program], input=raw, capture_output=True, timeout=10)
        if run.returncode != 1 or run.stdout:
            raise AssertionError("Invalid input accepted")
    print("4 malformed inputs rejected")
    if args.large:
        n = 16_000_000
        a = array("i", rng.randbytes(4 * n))
        a[0], a[-1] = HIGH, LOW
        check(program, a)
        print(f"n={n} passed, all {4*n} bytes match")


if __name__ == "__main__":
    main()
