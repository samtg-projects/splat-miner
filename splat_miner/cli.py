from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from . import cook as c


def gallery(work: Path) -> Path:
    runs = {r["id"]: r for r in json.loads((work / "runs.json").read_text())}
    rows = [(b[1]["sharpness"], i, b[0], v) for i, v in c.load(work).items() if (b := c.best(v))]
    cards = "".join(
        f'<a href="jobs/{i}/{s}/splat.ply" download><img src="jobs/{i}/{s}/still.jpg" loading="lazy" alt="">'
        f'<span>{html.escape(runs.get(i, {}).get("source", i))}<small>sharpness {q:.1f} · {s:,} steps · '
        f'{v.get("placed")} of {v.get("used")} pictures placed</small></span></a>'
        for q, i, s, v in sorted(rows, reverse=True))
    out = work / "index.html"
    out.write_text(
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        "<title>Splat miner</title><style>body{margin:0;background:#0b0b0c;color:#eee;font:16px system-ui}"
        "main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,420px),1fr));gap:4px}"
        "a{position:relative;color:inherit}img{display:block;width:100%;aspect-ratio:3/2;object-fit:cover}"
        "span{position:absolute;inset:auto 0 0;padding:40px 16px 12px;background:linear-gradient(#0000,#000c)}"
        f"small{{display:block;opacity:.75}}</style><main>{cards or '<p>Nothing cooked yet.'}</main>")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="splat-miner", description="Find the places in your photos and turn them into 3D.")
    ap.add_argument("--work", type=Path, default=Path("splat-work"), help="where everything it makes goes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="look through a folder and rank what it finds")
    s.add_argument("folder", type=Path)
    s.add_argument("--min", type=int, default=30, help="fewest pictures in a run")
    s.add_argument("--gap", type=float, default=15, help="minutes without a picture that end a run")
    k = sub.add_parser("cook", help="build splats, best first, until there is nothing left")
    k.add_argument("-n", type=int, help="stop after this many")
    k.add_argument("--bar", type=float, default=c.BAR, help="sharpness that earns a longer training")
    sub.add_parser("gallery", help="write index.html with the results")
    a = ap.parse_args(argv)
    if a.cmd == "scan":
        from .find import scan
        if not a.folder.is_dir():
            ap.error(f"{a.folder} is not a folder")
        for r in scan(a.folder, a.work, a.gap * 60, a.min)[:20]:
            print(f"{r['promise']:.2f}  {r['id']}  {len(r['files']):>3} {r['kind']:<6}  {r['source']}")
        return
    if not (a.work / "runs.json").exists():
        ap.error("scan a folder first")
    if a.cmd == "cook":
        c.cook(a.work, a.n, a.bar)
    print(gallery(a.work))


if __name__ == "__main__":
    main()
