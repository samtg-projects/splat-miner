"""Look at a splat: draw it from inside, pick the busiest direction, and measure the picture."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path(__file__).with_name("splat-look.cpp")
FOV = 60


def binary(work: Path) -> Path:
    exe = work.resolve() / "bin" / "splat-look"
    if not exe.exists() or exe.stat().st_mtime < SRC.stat().st_mtime:
        exe.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-march=native", "-ffast-math", "-pthread",
                        "-o", str(exe), str(SRC)], check=True)
    return exe


def draw(exe: Path, ply: Path, w: int, h: int, yaw: float = 0, views: int = 1, step: float = 0) -> Image.Image:
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "v.ppm"
        subprocess.run([str(a) for a in (exe, ply, out, w, h, FOV, 0, 0, 0, yaw, 0, views, step)], check=True)
        with Image.open(out) as im:
            return im.convert("RGB")


def measure(im: Image.Image) -> dict:
    """sharpness: mean absolute Laplacian over every second pixel of the grey 600 x 400 JPEG.
    coverage: the share of the frame that isn't empty (the renderer's background is black)."""
    g = np.asarray(im.convert("L"), dtype=np.int32)
    c = g[1:-1:2, 1:-1:2]
    lap = np.abs(4 * c - g[1:-1:2, :-2:2] - g[1:-1:2, 2::2] - g[:-2:2, 1:-1:2] - g[2::2, 1:-1:2])
    return {"sharpness": round(float(lap.mean()), 3), "coverage": round(float((g > 10).mean()), 4)}


def look(ply: Path, work: Path) -> dict:
    """Writes still.jpg and look.json beside the PLY and returns the figures."""
    exe = binary(work)
    strip, sizes = draw(exe, ply, 240, 160, views=16, step=22.5), []
    for i in range(16):                                  # the view with the most detail makes the largest JPEG
        b = io.BytesIO()
        strip.crop((i * 240, 0, i * 240 + 240, 160)).save(b, "JPEG", quality=80)
        sizes.append(b.tell())
    yaw = sizes.index(max(sizes)) * 22.5
    still = ply.with_name("still.jpg")
    draw(exe, ply, 600, 400, yaw).save(still, quality=88)
    with Image.open(still) as im:
        out = {"yaw": yaw, **measure(im)}
    ply.with_name("look.json").write_text(json.dumps(out))
    return out
