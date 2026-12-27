"""Integration tests for the standalone renderer. Run against a Release build."""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()


def invoke(args=(), data="", ok=True, hide_gpu=False):
    env = os.environ.copy()
    env["HOME"] = str(root)
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run([exe, *args], input=data, text=True, cwd=root,
                            capture_output=True, timeout=90, env=env)
    if ok:
        assert result.returncode == 0, (args, result.stderr)
    else:
        assert result.returncode and not result.stdout and result.stderr, result
    return result.stdout


def render(lines, args):
    w, h = map(int, lines[2].split()[:2])
    count = int(lines[0])
    raw = invoke(args, "\n".join(lines)+"\n", hide_gpu=args == ["--cpu"])
    frames, rays = [], []
    assert raw.endswith("\n") and len(raw.splitlines()) == count
    for i, line in enumerate(raw.splitlines()):
        num, ms, nrays = line.split("\t")
        assert int(num) == i and math.isfinite(float(ms)) and float(ms) > 0
        assert int(nrays) >= w*h*int(lines[-1].split()[1])**2
        path = root / lines[1].replace("%d", str(i))
        blob = path.read_bytes()
        assert len(blob) == 8+4*w*h and struct.unpack_from("<ii", blob) == (w, h)
        assert blob[11::4] == b'\xff'*(w*h)
        frames.append(blob[8:])
        rays.append(int(nrays))
        path.unlink()
    return frames, rays


def compare(name, source, options=("--gpu",)):
    frames, count = render(source, ["--cpu"])
    other, actual = render(source, options)
    assert count == actual, (name, count, actual)
    assert frames == other, (name, "pixel mismatch")
    print(f"{name}: {len(count)} frame(s), {sum(count)} rays, CPU == GPU")
    return frames, count


def test():
    data = invoke(["--default"], hide_gpu=True)
    presets = Path(__file__).resolve().parents[1] / "coursework"
    assert data == (presets / "scene.txt").read_text()
    lines = data.splitlines()
    assert len(lines) == 13 and lines[1].count("%d") == 1
    assert (presets / "preview.txt").read_text().splitlines() == ["1", *lines[1:]]
    film = (presets / "film.txt").read_text().splitlines()
    assert film == [*lines[:2], "1440 1080 50", *lines[3:]]
    assert [len(row.split()) for row in lines] == [1,1,3,10,10,10,10,10,17,1,6,6,2]
    # Exercise the embedded floor on a fresh machine.
    lines[0], lines[2], lines[-1] = '1', '257 129 54', '5 2'
    compare('embedded texture and implicit GPU', lines, ())
    colors = [(245,15,12), (14,235,11), (11,20,225), (234,230,12)]
    texture = struct.pack("<ii",2,2)+b''.join(bytes((*c,255)) for c in colors)
    (root/"floor.data").write_bytes(texture)
    lines[2], lines[-1] = "80 60 50", "7 1"
    lines[8] = lines[8].replace("floor.data","~/floor.data")
    frames, _ = compare('reflection and transmission', lines)
    original = frames[0]
    for name, col in [('mirror only',8), ('transmission only',7), ('no lamps',9)]:
        scene = lines.copy()
        for i in [5,6,7]:
            body = scene[i].split()
            body[col] = '0'
            scene[i] = ' '.join(body)
        frames, _ = compare(name,scene)
        assert frames[0] != original
    scene = lines.copy()
    scene[0],scene[2],scene[-1] = "4","81 61 54","4 2"
    scene[9] = '4'
    scene[-1:-1] = ["-1 0 3 0.2 0.4 1","0 2 5 1 1 0.5"]
    frames, _ = compare('moving camera, four lights',scene)
    assert len(set(frames)) == 4
    scene = lines[:10]+['0 1']
    scene[9] = "0"
    scene[2] = "61 41 70"
    scene[3] = "0 2 0 0 0 0 0 0 0 0"
    scene[4] = "0 0 0 0 0 0 0 0 0 0"
    for i in (5,6,7):
        scene[i] = f"{20*i} 0 1 1 1 1 1 0 0 0"
    scene[8] = "-1.6 -1 -.2 -1.6 1 .2 1.6 1 .2 1.6 -1 -.2 ~/floor.data 1 1 1 0"
    frames, rays = compare('tilted rectangular floor, zero depth',scene)
    assert rays == [61*41]
    def rgb(x,y):
        pos = 4*(y*61+x)
        return frames[0][pos:pos+3]
    for i, (x,y) in enumerate(((3,2),(57,2),(3,38),(57,38))):
        c = rgb(x,y)
        if i<3:
            assert max(c)==c[i] and min(c)<max(c)/2, c
        else:
            assert min(c[:2]) > 2*c[2], c
    scene[2],scene[-1] = "1 1 70","20 16"
    _, rays = compare('1x1, SSAA 16',scene)
    assert rays == [256]
    # 32,895 pixels exceed the 32,768-pixel buffer by a partial row.
    scene[2],scene[-1] = "255 129 70","0 16"
    _, rays = compare('two sample batches with a short tail',scene)
    assert rays == [255*129*256]
    scene = lines.copy()
    scene[3] = "2.12 0 1.570796327 0 0 0 0 0 0 0"
    scene[4] = "0 0 0 0 0 0 0 0 0 0"
    scene[2],scene[-1] = "16 12 60","14 1"
    compare("inside cube",scene)
    invoke(["--other"],ok=False)
    invoke(["--cpu"],"1\n",ok=False)
    for i, replacement in ((0,"0"),(1,"no_index.data"),(2,"100 0 80"),
                           (8,lines[8].replace("~/floor.data","missing.data")),
                           (9,"5"),(-1,"1 0"),(-1,"-2 2")):
        bad = lines.copy()
        bad[i] = replacement
        invoke(["--cpu"],"\n".join(bad),ok=False)
    (root/"floor.data").write_bytes(texture[:-1])
    invoke(["--cpu"],"\n".join(lines),ok=False)
    print("10 invalid inputs/modes rejected")


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    test()
