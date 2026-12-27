"""Find the places in a pile of photos and video: walk, embed, split into runs, rank.

A "run" is one person moving through one place: photos from one folder with no long gap between them,
or one video clip. Source folders are only ever read; everything made goes in the work folder.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
VIDEOS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
GAP_S = 15 * 60        # a longer pause than this starts a new run
MIN_ITEMS = 30         # fewer views are rarely worth the camera solve
MAX_ITEMS = 200        # longer runs are thinned evenly over their length

# CLIP text prompts, grouped. The first five describe footage that never becomes a place.
GROUPS = {
    "on_water": ["a photo taken from a boat on the sea", "a view of the ocean from a boat", "people on a sailing boat"],
    "in_water": ["an underwater photo", "a photo in a swimming pool"],
    "in_vehicle": ["a view through a car windscreen", "the inside of a car", "a view from a moving scooter"],
    "close_or_crowded": ["a person close to the camera", "a crowd of people", "a selfie"],
    "dark": ["a dark photo at night"],
    "path": ["a forest path", "a garden path", "stone steps outdoors"],
    "place": ["a street with buildings", "a courtyard", "a temple", "a rocky stream"],
}
SWAP = ("on_water", "in_water", "in_vehicle", "close_or_crowded", "dark")


def content_key(p: Path) -> str:
    """Cheap identity, so a file reached through two folders counts once: size, plus both ends."""
    n = p.stat().st_size
    h = hashlib.sha256(str(n).encode())
    with open(p, "rb") as f:
        h.update(f.read(1 << 16))
        if n > 1 << 17:
            f.seek(-(1 << 16), 2)
            h.update(f.read())
    return h.hexdigest()[:20]


def photo_time(p: Path) -> float:
    try:
        with Image.open(p) as im:
            ex = im.getexif()
            t = ex.get_ifd(0x8769).get(0x9003) or ex.get(0x0132)
        return dt.datetime.strptime(str(t).strip("\0 "), "%Y:%m:%d %H:%M:%S").timestamp()
    except (OSError, ValueError, SyntaxError):
        return p.stat().st_mtime


def frames_of(video: Path, key: str, cache: Path) -> list[Path]:
    """One frame a second, at most 1600 px wide. The folder appears only once it is complete."""
    out = cache / "frames" / key
    if not out.exists():
        tmp = out.with_name(key + ".part")
        tmp.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video), "-vf",
                            "fps=1,scale='min(1600,iw)':-2", "-q:v", "2", str(tmp / "%05d.jpg")],
                           capture_output=True, text=True)
        if r.returncode and not any(tmp.iterdir()):
            print(f"  skipped {video.name}: ffmpeg could not read it")
        tmp.rename(out)
    return sorted(out.glob("*.jpg"))


def split(items: list[tuple[float, Path]], gap_s: float = GAP_S) -> list[list[tuple[float, Path]]]:
    runs: list[list] = []
    for it in sorted(items):
        if runs and it[0] - runs[-1][-1][0] <= gap_s:
            runs[-1].append(it)
        else:
            runs.append([it])
    return runs


def spread(items: list, n: int = MAX_ITEMS) -> list:
    return items if len(items) <= n else [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def find_runs(root: Path, work: Path, gap_s: float = GAP_S, min_items: int = MIN_ITEMS) -> list[dict]:
    root, work = root.resolve(), work.resolve()
    seen, folders, runs = set(), {}, []

    def add(kind, source, items):
        if len(items) >= min_items:
            files = [str(p) for _, p in spread(items)]
            rid = hashlib.sha256("\n".join(files).encode()).hexdigest()[:10]
            runs.append({"id": rid, "kind": kind, "source": source, "files": files,
                         "span_min": round((items[-1][0] - items[0][0]) / 60, 1)})

    for p in sorted(root.rglob("*")):
        ext = p.suffix.lower()
        if ext not in PHOTOS | VIDEOS or p.name.startswith(".") or work in p.parents or not p.is_file():
            continue
        key = content_key(p)
        if key in seen:
            continue
        seen.add(key)
        if ext in PHOTOS:
            folders.setdefault(p.parent, []).append((photo_time(p), p))
        else:
            add("video", str(p.relative_to(root)), [(float(i), f) for i, f in enumerate(frames_of(p, key, work))])
    for folder, items in folders.items():
        for run in split(items, gap_s):
            add("photos", str(folder.relative_to(root)), run)
    return runs


class Clip:
    """OpenAI's CLIP ViT-B/32 through open_clip. Vectors are cached by content."""

    def __init__(self, work: Path):
        import open_clip
        import torch
        self.torch, self.dir = torch, work / "clip"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.prep = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai", force_quick_gelu=True, device=self.dev)
        self.model.eval()
        self.tok = open_clip.get_tokenizer("ViT-B-32")

    def images(self, files: list[str]) -> np.ndarray:
        paths = [self.dir / (content_key(Path(f)) + ".npy") for f in files]
        todo = [(f, p) for f, p in zip(files, paths) if not p.exists()]
        for i in range(0, len(todo), 32):
            chunk = todo[i:i + 32]
            ims = []
            for f, _ in chunk:
                with Image.open(f) as im:
                    im.draft("RGB", (448, 448))          # decode a JPEG small: it is about to be 224 px
                    ims.append(self.prep(im.convert("RGB")))
            with self.torch.no_grad():
                v = self.model.encode_image(self.torch.stack(ims).to(self.dev)).float().cpu().numpy()
            for (_, p), e in zip(chunk, unit(v)):
                np.save(p, e)
        return np.stack([np.load(p) for p in paths])

    def groups(self) -> dict[str, np.ndarray]:
        out = {}
        with self.torch.no_grad():
            for g, prompts in GROUPS.items():
                v = self.model.encode_text(self.tok(prompts).to(self.dev)).float().cpu().numpy()
                out[g] = unit(unit(v).mean(axis=0))
        return out


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def features(emb: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    """seq_sim: how much each picture looks like the next one, a cheap stand-in for overlap.
    swap: how much the run looks like footage a person would throw out (boats, cars, crowds, night)."""
    names = list(groups)
    logits = 100.0 * emb @ np.stack([groups[g] for g in names]).T
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    share = dict(zip(names, (p / p.sum(axis=1, keepdims=True)).mean(axis=0)))
    seq = (emb[:-1] * emb[1:]).sum(axis=1) if len(emb) > 1 else np.array([0.0])
    return {"seq_sim": round(float(np.median(seq)), 4), "swap": round(float(sum(share[g] for g in SWAP)), 4),
            "close_or_crowded": round(float(share["close_or_crowded"]), 4)}


def promise(f: dict) -> float:
    """What to try first. It orders the queue and never drops anything."""
    return round(f["seq_sim"] * max(0.0, 1.0 - f["swap"] - f["close_or_crowded"]), 4)


def scan(root: Path, work: Path, gap_s: float = GAP_S, min_items: int = MIN_ITEMS, clip=None) -> list[dict]:
    work.mkdir(parents=True, exist_ok=True)
    print(f"looking through {root}")
    runs = find_runs(root, work, gap_s, min_items)
    print(f"{len(runs)} runs of {min_items} pictures or more")
    good = []
    if runs:
        clip = clip or Clip(work)
        groups = clip.groups()
        for r in runs:
            try:
                r["features"] = features(clip.images(r["files"]), groups)
            except OSError as e:                          # one broken picture must not stop the rest
                print(f"  skipped {r['source']}: {e}")
                continue
            r["promise"] = promise(r["features"])
            good.append(r)
    good.sort(key=lambda r: -r["promise"])
    tmp = work / "runs.json.part"
    tmp.write_text(json.dumps(good, indent=1))
    tmp.rename(work / "runs.json")
    return good
