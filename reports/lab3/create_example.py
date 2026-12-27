"""Verify the assignment's 3x3 example and make preview images for the report."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

SOURCE = bytes.fromhex(
    "A2DF4C00 F7C9FE00 9ED84500 "
    "B4E85300 99D14D00 92DD5600 "
    "A9E04C00 F7D1FA00 D4D0E900"
)
EXPECTED = bytes.fromhex(
    "A2DF4C01 F7C9FE00 9ED84501 "
    "B4E85301 99D14D01 92DD5601 "
    "A9E04C01 F7D1FA00 D4D0E900"
)


def png(path: Path, pixels: bytes) -> None:
    # Enlarge the tiny assignment example with nearest-neighbor pixels.
    image = Image.frombytes("RGBA", (3, 3), pixels)
    image.putalpha(255)
    image.resize((240, 240), Image.Resampling.NEAREST).save(path)


def main() -> None:
    source = FIGURES / "input.data"
    target = FIGURES / "output.data"
    source.write_bytes(struct.pack("<ii", 3, 3) + SOURCE)
    program = (Path(sys.argv[1]).resolve() if len(sys.argv)>1 else
               ROOT.parents[1] / "build-labs-release" / "lab3_spectral_angle.exe")
    task = f"{source}\n{target}\n2\n4 1 2 1 0 2 2 2 1\n4 0 0 0 1 1 1 2 0\n"
    subprocess.run([program], input=task, text=True, check=True)
    actual = target.read_bytes()
    if actual != struct.pack("<ii", 3, 3) + EXPECTED:
        raise AssertionError(f"Assignment example mismatch: {actual[8:].hex(' ')}")
    png(FIGURES / "input.png", SOURCE)
    # Contrasting colors make both labels visible on the report's white page.
    labels = b"".join(bytes((235, 150, 40)) if EXPECTED[i + 3] else bytes((50, 80, 170))
                      for i in range(0, len(EXPECTED), 4))
    Image.frombytes("RGB", (3, 3), labels).resize(
        (240, 240), Image.Resampling.NEAREST
    ).save(FIGURES / "classes.png")
    with tempfile.TemporaryDirectory() as temporary:
        edge_input = Path(temporary) / "input.data"
        edge_output = Path(temporary) / "output.data"
        edge_input.write_bytes(struct.pack("<ii", 2, 1) + bytes.fromhex("000000FF FF0000AB"))
        edge_task = f"{edge_input}\n{edge_output}\n2\n1 0 0\n1 1 0\n"
        subprocess.run([program], input=edge_task, text=True, check=True)
        assert edge_output.read_bytes() == (
            struct.pack("<ii", 2, 1) + bytes.fromhex("00000000 FF000001")
        )
    print("The assignment's 3x3 binary output matches byte-for-byte.")
    print("Black mean, black pixel and unequal classes handle zero and tie correctly.")


if __name__ == "__main__":
    main()
