"""Run checker I/O tests. Optional --large streams the maximum order matrix."""
import argparse
from decimal import Decimal
import random
import re
import subprocess


def determinant(matrix):
    """Exact fraction-free elimination for nonsingular or singular integer inputs."""
    a = [row.copy() for row in matrix]
    n = len(a)
    sign, previous = 1, 1
    for k in range(n - 1):
        p = next((i for i in range(k, n) if a[i][k]), None)
        if p is None:
            return 0
        if p != k:
            a[p], a[k] = a[k], a[p]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[k][k] * a[i][j] - a[i][k] * a[k][j]) // previous
        previous = a[k][k]
    return sign * a[-1][-1]


def verify(stdout, expected):
    if not re.fullmatch(rb"-?\d\.\d{10}e[+-]\d{2,}\n", stdout):
        raise AssertionError(f"Bad stdout: {stdout!r}")
    actual = Decimal(stdout.decode().strip())
    expected = Decimal(expected)
    if abs(expected - actual) > Decimal("1e-10") * abs(expected):
        raise AssertionError(f"{actual} != {expected}")


def check_input(program, data, expected):
    result = subprocess.run([program], input=data, capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    verify(result.stdout, expected)


def check(program, matrix, expected=None):
    rows = [" ".join(map(str, row)) for row in matrix]
    data = "\n".join([str(len(rows)), *rows, ""]).encode()
    check_input(program, data, determinant(matrix) if expected is None else expected)


def check_blocked(program):
    # Embed a small exact problem in the identity, permuting rows and columns
    # alike. This tests swaps across panel boundaries without a large CPU solve.
    def embedded(n, indices, block):
        rows = [f"{n}\n".encode()]
        positions = {i: k for k, i in enumerate(indices)}
        for i in range(n):
            if i in positions:
                row = [b"0"] * n
                for j, value in zip(indices, block[positions[i]]):
                    row[j] = str(value).encode()
                rows.append(b" ".join(row) + b"\n")
            else:
                rows.append(b"0 " * i + b"1 " + b"0 " * (n-i-1) + b"\n")
        check_input(program, b"".join(rows), determinant(block))

    embedded(1025, [1023, 1024], [[1000000, 999999], [999999, 999998]])
    embedded(2065, [14, 15, 16], [[3, 1, 1], [1, 10000, 9999], [1, 9999, 9998]])
    embedded(2080, [0, 79, 2079], [[1, 2, 1], [0, 5, 1], [1, 7, 2]])
    rng = random.Random(741)
    indices = rng.sample(range(2113), 49)
    embedded(2113, indices, [[rng.randint(-8, 8) for _ in indices] for _ in indices])

    # All entries are nonzero. J reverses rows, so Jv = -v for v_i = (-1)^i.
    n = 2112
    rows = [f"{n}\n".encode()]
    for i in range(n):
        row = [b"0.015625", b"-0.015625"] * (n//2)
        if i % 2:
            row.reverse()
        row[n-1-i] = b"0.984375"
        rows.append(b" ".join(row) + b"\n")
    check_input(program, b"".join(rows), 1 - n//64)
    print("5 blocked checker cases passed")


def diagonal(values):
    return [[x if i == j else 0 for j in range(len(values))] for i, x in enumerate(values)]


def check_large(program):
    # Anti-identity tests all steps, with 5000 row swaps and determinant +1.
    n = 10000
    with subprocess.Popen([program], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as run:
        run.stdin.write(f"{n}\n".encode())
        for i in range(n):
            run.stdin.write(b"0 " * (n - 1 - i) + b"1 " + b"0 " * i + b"\n")
        run.stdin.close()
        if run.wait(timeout=300):
            raise RuntimeError("Large test failed")
        verify(run.stdout.read(), 1)
    print("Anti-identity n=10000 passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    cases = [
        ([[1, 2, 3], [4, 5, 6], [7, 8, 7]], 6),
        ([[0]], 0), ([[-3]], -3), ([["1e-7"]], "1e-7"),
        ([["-9.99e-8"]], 0), ([["-1.01e-7"]], "-1.01e-7"),
        ([[0, 1], [1, 0]], -1), ([[0, 0, 1], [1, 0, 0], [0, 1, 0]], 1),
        ([[1, 7], [-8, 2]], 58), ([[1, 1], [1, 1]], 0),
        ([[0, 2, 1], [0, 5, 1], [0, 2, -1]], 0),
        ([[1, 1], [1, "1.00000005"]], 0),
        (diagonal(["1e-6", "1e-6"]), "1e-12"),
        (diagonal(["1e200", "1e200"]), "1e400"),
        (diagonal(["1e200", "1e160"] + ["1e-6"] * 60), 1),
        (diagonal(["1e-6"] * 60 + ["1e160", "1e200"]), 1),
        (diagonal([1] * 65), 1),
        ([[1, 3, 5], [0, -4, 9], [0, 0, 2]], -8),
    ]
    rng = random.Random(0x2060)
    for n in (2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97):
        a = [[rng.randrange(-9, 10) for _ in range(n)] for _ in range(n)]
        cases.append((a, None))
    # Consecutive rows differ by one. The second pivot is -1/m, above
    # the zero threshold, even though its relative rounding error can be large.
    for m in (2500, 5000, 10000, 100000, 1000000):
        a = [[m, m - 1], [m - 1, m - 2]]
        cases.extend([(a, -1), (a[::-1], 1)])
        # A previous elimination step creates non-integral matrix entries.
        cases.append(([[3, 1, 1], [1, *a[0]], [1, *a[1]]], None))
    for n in (33, 65, 257, 1024):
        a = diagonal([1] * n)
        a[0][:2], a[1][:2] = [10000, 9999], [9999, 9998]
        cases.append((a, -1))
    for matrix, expected in cases:
        check(args.program, matrix, expected)
    check_input(args.program, b"2\r\n +1.25e+1\t.5\n\n-1  2", "25.5")
    print(f"{len(cases) + 1} direct checker cases passed")
    check_blocked(args.program)
    if args.large:
        check_large(args.program)


if __name__ == "__main__":
    main()
