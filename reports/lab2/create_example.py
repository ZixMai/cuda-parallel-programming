"""Create a reproducible colored input and a Prewitt output for the report."""

import struct
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

width, height = 320, 192
picture = Image.new("RGBA", (width, height))
pixels = picture.load()
for y in range(height):
    for x in range(width):
        pixels[x, y] = (x * 255 // (width - 1), y * 255 // (height - 1),
                        (x + y) * 255 // (width + height - 2), 255)
draw = ImageDraw.Draw(picture)
draw.rectangle((38, 35, 155, 151), fill=(240, 40, 35, 255))
draw.ellipse((185, 35, 290, 145), fill=(20, 220, 100, 255))
picture.save(FIGURES / "input.png")

source = FIGURES / "input.data"
destination = FIGURES / "output.data"
source.write_bytes(struct.pack("<ii", width, height) + picture.tobytes())
program = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else PROJECT / "build-labs-release/lab2_prewitt.exe"
subprocess.run([program], input=f"{source}\n{destination}\n", text=True, check=True)
binary = destination.read_bytes()
assert binary[:8] == struct.pack("<ii", width, height)
preview = Image.frombytes("RGBA", (width, height), binary[8:])
# The checker output requires alpha=0; make only the report preview opaque.
preview.putalpha(255)
preview.save(FIGURES / "output.png")
