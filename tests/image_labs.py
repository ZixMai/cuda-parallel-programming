"""Check the two image programs on the assignment examples and grid-stride tails."""
from pathlib import Path
from fractions import Fraction
import math
import random
import struct
import subprocess
import sys
import tempfile


def process(w, h, rgba, training=""):
    header = struct.pack("<ii", w, h)
    assert len(rgba) == 4*w*h
    src.write_bytes(header + rgba)
    if dst.exists():
        dst.unlink()
    params = f"{src}\r\n{dst}\r\n{training}"
    run = subprocess.run([exe], input=params.encode(), capture_output=True,
                         check=True, timeout=30)
    assert not run.stdout
    result = dst.read_bytes()
    assert result[:8] == header and len(result) == len(rgba)+8
    return result[8:]


def prewitt():
    examples = [
        ("01020300 04050600 07080900 09080700 06050400 03020100 00000000 14141400 00000000",
         [13, 6, 11, 23, 5, 20, 37, 7, 44]),
        ("00000000 "*4 + "80808000" + " 00000000"*4,
         [181, 128, 181, 128, 0, 128, 181, 128, 181])
    ]
    for data, values in examples:
        actual = process(3, 3, bytes.fromhex(data))
        assert actual == bytes(v for y in values for v in (y, y, y, 0)), actual.hex()
    print("Both Prewitt examples match exactly")
    for w, h in [(1, 1), (1, 37), (31, 17), (32, 8), (33, 9),
                 (33, 32), (255, 255), (256, 256), (257, 129), (288, 265), (513, 517)]:
        data = bytes((i*73 + i//29) % 256 for i in range(4*w*h))
        actual = process(w, h, data)
        lum = [0.299*r + 0.587*g + 0.114*b for r,g,b,_ in struct.iter_unpack("4B",data)]
        worst = 0
        for y in range(h):
            top, mid, bottom = max(0,y-1)*w, y*w, min(h-1,y+1)*w
            for x in range(w):
                l, r = max(0,x-1), min(w-1,x+1)
                gx = sum(lum[row+r]-lum[row+l] for row in (top,mid,bottom))
                gy = sum(lum[bottom+col]-lum[top+col] for col in (l,x,r))
                j = 4*(mid+x)
                gray = actual[j]
                assert actual[j:j+4] == bytes((gray,gray,gray,0))
                worst = max(worst, abs(gray - min(255, int(math.hypot(gx,gy)))))
        assert worst <= 1
        print(f"{w}x{h}: Prewitt max error {worst}")


def spectral_precision():
    # Reversed RGB coordinates make the two true angles equal for every grey.
    grey = b"".join(bytes((v, v, v, 255)) for v in range(256))
    colors = bytes.fromhex("010203ff 030201ff") + grey
    labels = process(258, 1, colors, "2\n1 0 0\n1 1 0\n")[3::4]
    assert labels == bytes([0, 1]) + bytes(256)

    # Exact scores can differ even when both normalized colors round to white.
    n = 1 << 19
    colors = bytes.fromhex("ffffffff fffffeff")
    almost = f"{n}" + " 0 0" * (n - 1) + " 1 0\n"
    white = f"{n}" + " 0 0" * n + "\n"
    assert process(2, 1, colors, "2\n" + almost + white)[3::4] == bytes([1, 0])

    # Independent reference with unbounded integer numerators and denominators.
    rng = random.Random(0x2060)
    colors = rng.randbytes(4096 * 4)
    pixels = [p[:3] for p in struct.iter_unpack("4B", colors)]
    training = "8\n"
    classes = []
    for label in range(8):
        indices = list(range(17 * label, 17 * (label + 1)))
        training += "17" + "".join(f" {i % 64} {i // 64}" for i in indices) + "\n"
        sums = tuple(map(sum, zip(*(pixels[i] for i in indices))))
        classes.append((sums, sum(x*x for x in sums)))
    def exact(pixel):
        scores = [Fraction(sum(x*y for x, y in zip(pixel, rgb))**2, norm)
                  for rgb, norm in classes]
        return scores.index(max(scores))
    expected = bytearray(colors)
    expected[3::4] = bytes(map(exact, pixels))
    assert process(64, 64, colors, training) == expected
    print("256 exact ties, maximum-size samples and 4096 rational scores verified")


def spectral():
    small = bytes.fromhex("A2DF4C00 F7C9FE00 9ED84500 B4E85300 99D14D00 92DD5600 "
                          "A9E04C00 F7D1FA00 D4D0E900")
    actual = process(3, 3, small, "2\n4 1 2 1 0 2 2 2 1\n4 0 0 0 1 1 1 2 0\n")
    assert actual == bytes.fromhex("A2DF4C01 F7C9FE00 9ED84501 B4E85301 99D14D01 "
                                   "92DD5601 A9E04C01 F7D1FA00 D4D0E900")
    # The second example gives only the output. RGB is unchanged by classification.
    expected = bytes.fromhex("""
        D2E27502 CFF65201 D3ED5701 D6E76902 C8F35B01 8E168200 CFF45001 AE977604
        D3DC7102 7D1E7B00 AB9A8004 D9E58602 AB967E04 AE9D8004 87058200 D0F95B01
        74148000 D0F55901 86136C00 85077400 D6E27702 D3609F03 D1609F03 CC5EA103
        CC739D03 7C127F00 AA988804 AFA07D04 D0E37702 7D117A00 D6EB5901 D6E37C02
        C9F85701 D655A103 D7EA7402 93127D00 D35BA403 D4DD7902 B0A18404 D6DE7502
        D765A903 AD928404 D0D87C02 D7E97F02 CD509E03 CAF85201 CFF75601 CEF45E01
        D0E86902 D1D17F02 AD928104 AFA18304 D4DB5C02 88077D00 C6F75701 7D127D00
        A99A8E04 C8609E03 D15DA503 AB957E04 AE9A8004 79218100 D065A103 A99E9A04""")
    rgba = bytearray(expected)
    rgba[3::4] = b'\xff'*64
    training = ("5\n4 5 0 0 2 6 1 1 1\n6 2 0 7 1 1 0 1 2 6 0 4 0\n4 3 0 3 1 0 1 0 0\n"
                "4 0 3 6 2 5 2 7 2\n9 6 4 5 1 7 0 2 1 2 3 4 1 1 5 3 3 2 6\n")
    assert process(8, 8, rgba, training) == expected
    print("Both spectral angle examples match exactly")
    spectral_precision()
    assert process(2, 1, bytes.fromhex("000000FF FF0000AB"), "2\n1 0 0\n1 1 0\n") == (
        bytes.fromhex("00000000 FF000001"))
    for w,h in [(257, 129), (256, 256), (257, 256), (513, 517)]:
        colors = bytes.fromhex("FF0000FE 00FF00FD 0000FFFC FFFF00FB 000000FA")
        data = (colors*(w*h//5+1))[:4*w*h]
        params = "32\n1 0 0\n1 1 0\n1 2 0\n" + "1 0 0\n"*29
        expected = bytearray(data)
        expected[3::4] = (bytes([0,1,2,0,0])*(w*h//5+1))[:w*h]
        assert process(w,h,data,params) == expected
        print(f"{w}x{h}: RGB and labels match for 32 classes, including ties")


if __name__ == "__main__":
    exe = Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as folder:
        src, dst = Path(folder)/"in file.data", Path(folder)/"out file.data"
        {"2":prewitt, "3":spectral}[sys.argv[1]]()
