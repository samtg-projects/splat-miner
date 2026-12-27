import json, os, stat, struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from splat_miner import build, cli, cook, find, look


def photo(p: Path, when: str | None = None, shade: int = 0):
    p.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.random.default_rng(shade).integers(0, 255, (48, 64, 3), dtype=np.uint8))
    ex = Image.Exif()
    if when:
        ex[0x0132] = when
    im.save(p, exif=ex)


def test_a_long_gap_starts_a_new_run_and_copies_count_once(tmp_path):
    for i in range(5):
        photo(tmp_path / "in/trip" / f"a{i}.jpg", f"2020:01:01 10:0{i}:00", i)
        photo(tmp_path / "in/trip" / f"b{i}.jpg", f"2020:01:01 11:0{i}:00", 10 + i)
    (tmp_path / "in/copy").mkdir()
    (tmp_path / "in/copy/a0.jpg").write_bytes((tmp_path / "in/trip/a0.jpg").read_bytes())
    runs = find.find_runs(tmp_path / "in", tmp_path / "work", min_items=4)
    assert sorted(len(r["files"]) for r in runs) in ([4, 5], [5, 5])
    assert all(r["span_min"] <= 4 for r in runs)


def test_long_runs_are_thinned_evenly_and_keep_both_ends():
    got = find.spread(list(range(1000)), 200)
    assert len(got) == 200 and got[0] == 0 and got[-1] == 999 and len(set(got)) == 200


def test_boats_and_crowds_go_to_the_back_of_the_queue():
    e = np.eye(7)
    groups = dict(zip(find.GROUPS, e))
    place = find.features(np.repeat(e[6:7], 3, 0), groups)
    boat = find.features(np.repeat(e[0:1], 3, 0), groups)
    assert find.promise(place) > 0.99 and find.promise(boat) < 0.01


def test_measure_tells_detail_from_blur_and_sees_empty_frames():
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (400, 600), dtype=np.uint8))
    flat = Image.new("L", (600, 400), 128)
    assert look.measure(noise)["sharpness"] > 50 > look.measure(flat)["sharpness"] == 0
    assert look.measure(Image.new("L", (600, 400)))["coverage"] == 0


def test_the_loop_alternates_and_respects_bar_and_coverage():
    runs = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    q = lambda s, cov=1.0: {"3000": {"sharpness": s, "coverage": cov}}
    assert cook.decide(runs, {}, None) == ("explore", "a")
    assert cook.decide(runs, {"a": q(5)}, "explore") == ("climb", "a")
    assert cook.decide(runs, {"a": q(5), "b": q(9)}, "climb") == ("explore", "c")
    assert cook.decide(runs[:2], {"a": q(2), "b": q(9, 0.2)}, None) is None


def test_the_sharper_version_is_shown_even_if_it_is_the_short_one():
    v = {"3000": {"sharpness": 6.8, "coverage": 1}, "10000": {"sharpness": 3.6, "coverage": 1}}
    assert cook.best(v)[0] == 3000


def write_ply(path: Path, n=4000):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    r = np.random.default_rng(1)
    a = np.zeros((n, len(names)), "<f4")
    a[:, :3] = r.uniform(-2, 2, (n, 3)) + [0, 0, 4]
    a[:, 3:6] = r.uniform(-1, 1.5, (n, 3))
    a[:, 6], a[:, 7:10], a[:, 10] = 4, -3, 1
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + "".join(f"property float {x}\n" for x in names)
    path.write_bytes((head + "end_header\n").encode() + a.tobytes())


def test_look_faces_the_splat(tmp_path):
    write_ply(tmp_path / "splat.ply")
    got = look.look(tmp_path / "splat.ply", tmp_path)
    assert got["sharpness"] > 1 and got["coverage"] > 0.3 and got["yaw"] in (0, 22.5, 337.5)


def script(p: Path, body: str) -> str:
    p.write_text("#!/usr/bin/env python3\nimport sys, os, struct, shutil, pathlib\na=sys.argv\n"
                 "g=lambda k: a[a.index(k)+1]\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """Stand-ins for COLMAP and Brush: they check the commands and the files passed between the steps."""
    write_ply(tmp_path / "made.ply")
    monkeypatch.setattr(build, "COLMAP", script(tmp_path / "colmap", """
if '-h' in a: print('--FeatureExtraction.use_gpu arg (=1)' if 'extractor' in a[1] else '--FeatureMatching.use_gpu arg (=1)')
elif a[1]=='mapper':
    for i,n in ((0,3),(1,8)):
        d=pathlib.Path(g('--output_path'))/str(i); d.mkdir(); (d/'images.bin').write_bytes(struct.pack('<Q',int(os.environ.get('PLACED',n))))
elif a[1]=='image_undistorter':
    assert g('--input_path').endswith('1')
    d=pathlib.Path(g('--output_path')); (d/'sparse').mkdir(parents=True); shutil.copy(g('--input_path')+'/images.bin', d/'sparse')
"""))
    monkeypatch.setattr(build, "BRUSH", script(tmp_path / "brush", f"""
assert (pathlib.Path(a[1])/'sparse/0/images.bin').exists()
shutil.copy({str(tmp_path / 'made.ply')!r}, pathlib.Path(g('--export-path'))/g('--export-name'))
"""))


class FakeClip:
    def images(self, files): return np.repeat(np.eye(7)[6:7], len(files), 0)
    def groups(self): return dict(zip(find.GROUPS, np.eye(7)))


def test_folder_to_gallery(tmp_path, stand_ins):
    for i in range(8):
        photo(tmp_path / "in/<walk>" / f"{i}.jpg", f"2020:01:01 10:0{i}:00", i)
    before = {p: p.read_bytes() for p in (tmp_path / "in").rglob("*.jpg")}
    work = tmp_path / "work"
    find.scan(tmp_path / "in", work, min_items=5, clip=FakeClip())
    cli.main(["--work", str(work), "cook", "--bar", "0.5"])
    (res,) = cook.load(work).values()
    assert res["placed"] == 8 and {"3000", "10000"} <= set(res)
    assert "&lt;walk&gt;" in (work / "index.html").read_text()
    assert before == {p: p.read_bytes() for p in (tmp_path / "in").rglob("*.jpg")}


def test_pictures_that_make_no_scene_are_recorded_and_not_tried_again(tmp_path, stand_ins, monkeypatch):
    monkeypatch.setenv("PLACED", "0")
    for i in range(6):
        photo(tmp_path / "in" / f"{i}.jpg", f"2020:01:01 10:0{i}:00", i)
    find.scan(tmp_path / "in", tmp_path / "w", min_items=5, clip=FakeClip())
    cook.cook(tmp_path / "w")
    (res,) = cook.load(tmp_path / "w").values()
    assert res["error"].startswith("placed 0 of 6")


def test_a_broken_tool_stops_the_loop_and_the_run_is_tried_again(tmp_path, stand_ins, monkeypatch):
    for i in range(6):
        photo(tmp_path / "in" / f"{i}.jpg", f"2020:01:01 10:0{i}:00", i)
    find.scan(tmp_path / "in", tmp_path / "w", min_items=5, clip=FakeClip())
    monkeypatch.setattr(build, "BRUSH", script(tmp_path / "bad", "sys.exit(1)"))
    with pytest.raises(SystemExit, match="Brush made no splat"):
        cook.cook(tmp_path / "w")
    runs = json.loads((tmp_path / "w/runs.json").read_text())
    assert cook.decide(runs, cook.load(tmp_path / "w"), None) == ("explore", runs[0]["id"])
