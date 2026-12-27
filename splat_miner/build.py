"""One run of pictures to one splat: COLMAP finds the cameras, Brush trains the splat."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

from PIL import Image, ImageOps

COLMAP = os.environ.get("COLMAP", "colmap")
BRUSH = os.environ.get("BRUSH", "brush_app")
MIN_PLACED = 3


class NoScene(Exception):
    """The pictures don't make a scene. Normal, and most of what a photo library answers."""


def sh(log: Path, *cmd):
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        return subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT).returncode


def _use_gpu(command: str) -> list[str]:
    """COLMAP renamed its GPU switches between versions, so ask it. COLMAP_GPU=1 turns the GPU on."""
    text = subprocess.run([COLMAP, command, "-h"], capture_output=True, text=True)
    names = [w for w in (text.stdout + text.stderr).split() if w.startswith("--") and w.endswith(".use_gpu")]
    return [names[0], os.environ.get("COLMAP_GPU", "0")] if names else []


def placed(model: Path) -> int:
    """How many pictures COLMAP placed: the count at the head of images.bin."""
    try:
        return struct.unpack("<Q", (model / "images.bin").read_bytes()[:8])[0]
    except (OSError, struct.error):
        return 0


def prepare(files: list[str], out: Path):
    out.mkdir(parents=True)
    for i, f in enumerate(files):                        # copies, upright and at most 1600 px: sources stay untouched
        with Image.open(f) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1600, 1600))
            im.save(out / f"{i:05d}.jpg", quality=95)


def cameras(files: list[str], job: Path) -> dict:
    """COLMAP on the run. Leaves job/scene (undistorted pictures plus sparse/0) and cameras.json."""
    done = job / "cameras.json"
    if done.exists():
        return json.loads(done.read_text())
    shutil.rmtree(job, ignore_errors=True)
    job.mkdir(parents=True)
    log, raw, db, sparse = job / "colmap.log", job / "pictures", job / "db.sqlite", job / "sparse"
    prepare(files, raw)
    sparse.mkdir()
    if sh(log, COLMAP, "feature_extractor", "--database_path", db, "--image_path", raw, *_use_gpu("feature_extractor")):
        raise RuntimeError(f"COLMAP could not read the pictures: see {log}")
    if sh(log, COLMAP, "exhaustive_matcher", "--database_path", db, *_use_gpu("exhaustive_matcher")):
        raise RuntimeError(f"COLMAP matching failed: see {log}")
    sh(log, COLMAP, "mapper", "--database_path", db, "--image_path", raw, "--output_path", sparse)
    best = max((d for d in sparse.iterdir() if d.is_dir()), key=placed, default=None)      # it may make several
    n = placed(best) if best else 0
    if n < MIN_PLACED:
        raise NoScene(f"placed {n} of {len(files)} pictures")
    if sh(log, COLMAP, "image_undistorter", "--image_path", raw, "--input_path", best, "--output_path", job / "scene"):
        raise RuntimeError(f"COLMAP undistortion failed: see {log}")
    zero = job / "scene" / "sparse" / "0"
    if not zero.exists():
        zero.mkdir()
        for f in (job / "scene" / "sparse").glob("*.bin"):
            f.rename(zero / f.name)
    shutil.rmtree(raw)
    out = {"used": len(files), "placed": n}
    done.write_text(json.dumps(out))
    return out


def train(job: Path, steps: int) -> Path:
    out = job / f"{steps}"
    ply = out / "splat.ply"
    if ply.exists():
        return ply
    out.mkdir(exist_ok=True)
    code = sh(out / "brush.log", BRUSH, (job / "scene").resolve(), "--total-steps", steps, "--export-every", steps,
              "--export-path", out.resolve(), "--export-name", "splat.part.ply")
    part = out / "splat.part.ply"
    if not part.exists():
        raise RuntimeError(f"Brush made no splat (exit {code}): see {out / 'brush.log'}")
    part.rename(ply)
    return ply
