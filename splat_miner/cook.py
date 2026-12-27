"""The loop. Try the most promising run quickly; if the picture that comes back is sharp, train it for longer.

    explore   the next untried run, 3,000 steps
    climb     the sharpest quick result over the bar, 10,000 steps

It alternates the two until neither has work. Every result is kept, so stopping and starting is free.
"""
from __future__ import annotations

import json
from pathlib import Path

from .build import NoScene, cameras, train
from .look import look

QUICK, LONG = 3000, 10000
BAR = 3.0              # sharpness a quick result needs before it is worth a long one
COVERAGE = 0.6         # below this the frame is mostly empty, and a few hard streaks can score as sharp


def load(work: Path) -> dict:
    p = work / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(work: Path, res: dict):
    tmp = work / "results.json.part"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(work / "results.json")


def decide(runs: list[dict], res: dict, last: str | None, bar: float = BAR) -> tuple[str, str] | None:
    explore = next((r["id"] for r in runs if not res.get(r["id"], {}).keys() & {"error", str(QUICK)}), None)
    ready = [(v[str(QUICK)]["sharpness"], i) for i, v in res.items()
             if str(QUICK) in v and str(LONG) not in v and "error" not in v
             and v[str(QUICK)]["sharpness"] >= bar and v[str(QUICK)]["coverage"] >= COVERAGE]
    climb = max(ready)[1] if ready else None
    if climb and (last != "climb" or not explore):
        return "climb", climb
    return ("explore", explore) if explore else None


def best(v: dict) -> tuple[int, dict] | None:
    """The version to show: the long one only if it came out sharper. Longer is not always better."""
    got = [(s, v[str(s)]) for s in (QUICK, LONG) if str(s) in v and v[str(s)]["coverage"] >= COVERAGE]
    return max(got, key=lambda x: x[1]["sharpness"]) if got else None


def cook(work: Path, limit: int | None = None, bar: float = BAR):
    runs = json.loads((work / "runs.json").read_text())
    by_id, res, last, n = {r["id"]: r for r in runs}, load(work), None, 0
    while (limit is None or n < limit) and (todo := decide(runs, res, last, bar)):
        kind, rid = todo
        steps, v, job = (LONG if kind == "climb" else QUICK), res.setdefault(rid, {}), work / "jobs" / rid
        print(f"{kind} {rid}  {by_id[rid]['source'] if rid in by_id else ''}  {steps} steps", flush=True)
        try:
            v.update(cameras(by_id[rid]["files"], job) if rid in by_id else {})
            v[str(steps)] = look(train(job, steps), work)
            print(f"  placed {v.get('placed')}/{v.get('used')}, sharpness {v[str(steps)]['sharpness']}", flush=True)
        except NoScene as e:
            v["error"] = str(e)
            print(f"  no scene: {e}", flush=True)
        except (RuntimeError, OSError) as e:             # a broken tool, not a bad scene: stop, don't burn the queue
            save(work, res)
            raise SystemExit(f"stopped: {e}")
        save(work, res)
        last, n = kind, n + 1
    print("nothing left to cook" if limit is None or n < limit else f"did {n}")
