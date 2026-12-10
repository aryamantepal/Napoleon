import copy
import json
import re
import shutil
import subprocess

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from napoleon.agents import GreedyAgent  # noqa: E402
from napoleon.cli import main  # noqa: E402
from napoleon.clip import (  # noqa: E402
    HEADER_H,
    Layout,
    Renderer,
    caption,
    parse_turns,
    render_clip,
    select_frames,
    wrap_two_lines,
    write_clip,
)
from napoleon.env import CivEnv  # noqa: E402
from napoleon.fake import FakeCivGame  # noqa: E402
from napoleon.recording import load_run  # noqa: E402
from napoleon.replay import build_replay  # noqa: E402
from napoleon.runner import run_game  # noqa: E402

TURNS = 10


@pytest.fixture(scope="module")
def run_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "g.jsonl"
    run_game(CivEnv(FakeCivGame(max_turns=TURNS)), GreedyAgent(), path, backend="fake")
    return path


def frames_of(gif):
    with Image.open(gif) as im:
        out = []
        for i in range(im.n_frames):
            im.seek(i)
            out.append(im.convert("RGB").copy())
        return out


def map_rows(img, layout):
    """Just the map: the header and caption strips change every turn."""
    return img.crop((0, HEADER_H, layout.width, HEADER_H + layout.map_h)).tobytes()


def test_one_frame_per_turn_at_a_fixed_size(run_path, tmp_path):
    out = tmp_path / "c.gif"
    info = write_clip(run_path, out)
    replay = build_replay(load_run(run_path))
    turns = len(replay["frames"])
    assert info["frames"] == turns
    with Image.open(out) as im:
        assert im.n_frames == turns
        assert im.size == tuple(info["size"])
    assert {f.size for f in frames_of(out)} == {tuple(info["size"])}
    assert info["size"][0] % 2 == 0 and info["size"][1] % 2 == 0


def test_last_frame_score_is_the_final_score(run_path, tmp_path):
    info = write_clip(run_path, tmp_path / "c.gif")
    assert info["last_score"] == build_replay(load_run(run_path))["totals"]["final_score"]


def test_units_moving_changes_the_map_pixels(run_path):
    replay = build_replay(load_run(run_path))
    frames = replay["frames"]
    moved = next(
        (a, b) for a, b in zip(frames, frames[1:], strict=False) if a["units"] != b["units"]
    )
    layout = Layout.fit(frames)
    r = Renderer(layout)
    a, b = (r.render(f, "") for f in moved)
    assert map_rows(a, layout) != map_rows(b, layout)
    # Control: the same units on another turn draw the same map.
    same = copy.deepcopy(moved[0]) | {"turn": moved[0]["turn"] + 1}
    assert map_rows(r.render(same, ""), layout) == map_rows(a, layout)
    assert r.render(same, "").tobytes() != a.tobytes()  # the header still says the new turn


def test_consecutive_clip_frames_differ(run_path, tmp_path):
    out = tmp_path / "c.gif"
    write_clip(run_path, out)
    imgs = frames_of(out)
    assert all(a.tobytes() != b.tobytes() for a, b in zip(imgs, imgs[1:], strict=False))


def test_turn_range(run_path, tmp_path):
    out = tmp_path / "c.gif"
    info = write_clip(run_path, out, parse_turns("3-6"))
    assert info["turns"] == [3, 6] and len(frames_of(out)) == 4
    assert parse_turns("5") == (5, 5)
    assert parse_turns("5-") == (5, None) and parse_turns("-5") == (None, 5)
    assert write_clip(run_path, out, parse_turns("8-"))["turns"] == [8, TURNS + 1]
    for bad in ("", "x-y", "-", "1-2-3"):
        with pytest.raises(ValueError, match="--turns"):
            parse_turns(bad)
    with pytest.raises(ValueError, match="no frames"):
        write_clip(run_path, out, (500, 600))


def real_civ6_frame():
    """What a live Civ VI frame has that the fake game's does not."""
    tiles = [
        [0, 0, "grass", 0, 1, "forest", "farm"],
        [1, 0, "plains_hills", 0, 1, None, None],
        [2, 0, "ocean", None, 0, None, None],  # remembered under fog
        [0, 1, "snow_mountain", 3, 0, None, None],  # a rival's, fogged
        [1, 1, "desert", 63, 1, "marsh", None],  # barbarian territory
        [2, 1, "jungle_hills", 6, 0, "jungle", None],  # not a known terrain class
        [-1, 2, "coast", None, 1, None, None],
    ]
    units = [
        [327681, 0, "builder", 0, 0, 100],
        [-280048, -1, "crossbowman", 1, 1, 50],  # foreign units have negative ids
        [-250043, 63, "barbarian_horseman", 1, 0, 80],
        [-1, 3, "trader", 0, 1, 100],
        [-7, 3, "trader", 0, 1, 100],  # two on one tile
    ]
    cities = [
        [65536, 0, "Tenochtitlan", 0, 0, 5, "builder"],
        [131072, 3, "A very long city name indeed", 0, 1, 3, "settler"],
    ]
    return {
        "turn": 12,
        "player": 0,
        "score": 40,
        "gold": 1.0,
        "tiles": tiles,
        "units": units,
        "cities": cities,
    }


def test_real_civ6_quirks_render():
    frame = real_civ6_frame()
    layout = Layout.fit([frame])
    img = Renderer(layout, "greedy / default").render(frame, "x " * 500)
    assert img.size == (layout.width, layout.height)
    # Fog darkens: the fogged ocean tile is not the colour a visible ocean tile would be.
    assert img.getpixel(layout.px(2, 0)) != Renderer(layout).palette.fill[("ocean", True, "none")]


def test_empty_frame_renders():
    frame = {"turn": 1, "player": 0, "score": 0, "tiles": [], "units": [], "cities": []}
    assert Renderer(Layout.fit([frame])).render(frame).size[0] >= 480


def test_standard_size_map_stays_inside_the_frame_budget():
    tiles = [[q, r, "grass", None, 1, None, None] for r in range(54) for q in range(-(r // 2), 84)]
    layout = Layout.fit([{"tiles": tiles, "units": [], "cities": []}])
    assert layout.width <= 640 and layout.height <= 480
    assert layout.size >= 3


def test_caption_is_cut_to_two_lines():
    measure = len
    lines = wrap_two_lines("word " * 100, 40, measure)
    assert len(lines) == 2 and lines[1].endswith("...") and all(len(x) <= 43 for x in lines)
    assert wrap_two_lines("short text", 40, measure) == ["short text"]
    assert wrap_two_lines("", 40, measure) == []
    assert len(wrap_two_lines("x" * 200, 40, measure)) == 1  # one unbreakable word


def test_caption_comes_from_the_last_step_or_the_turn_plan():
    plain = [{"reasoning": "first"}, {"reasoning": "second\n  one"}, {"reasoning": None}]
    assert caption(plain) == "second one"
    planned = [
        {"reasoning": "[plan] grow", "agent_events": [{"type": "turn_plan", "goal": "grow east"}]},
        {"reasoning": "[plan] grow", "agent_events": []},
    ]
    assert caption(planned) == "Plan: grow east"
    assert caption([]) == ""


def test_turn_plan_goal_reaches_the_frame(run_path):
    replay = build_replay(load_run(run_path))
    replay["steps"][0]["agent_events"] = [{"type": "turn_plan", "goal": "build a monument"}]
    turn = replay["steps"][0]["turn"]
    layout, images = render_clip(replay, (turn, turn))
    (planned,) = list(images)
    replay["steps"][0]["agent_events"] = []
    _, images = render_clip(replay, (turn, turn))
    assert planned.tobytes() != next(images).tobytes()


def test_select_frames_keeps_the_range(run_path):
    replay = build_replay(load_run(run_path))
    assert [f["turn"] for f in select_frames(replay, (2, 4))] == [2, 3, 4]


def test_cli(run_path, tmp_path, capsys):
    out = tmp_path / "x.gif"
    assert main(["clip", str(run_path), "--out", str(out), "--turns", "2-5", "--fps", "4"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["frames"] == 4 and info["out"] == str(out)
    with Image.open(out) as im:
        assert im.n_frames == 4 and im.info["duration"] == 250
    assert main(["clip", str(run_path), "--out", str(tmp_path / "x.png")]) == 2
    assert main(["clip", str(run_path), "--out", str(out), "--turns", "99-100"]) == 2
    assert "no frames" in capsys.readouterr().err
    assert main(["clip", str(run_path), "--out", str(out), "--fps", "0"]) == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_mp4_with_ffmpeg(run_path, tmp_path):
    out = tmp_path / "c.mp4"
    info = write_clip(run_path, out)
    assert info["bytes"] > 0
    probe = subprocess.run(
        ["ffmpeg", "-i", str(out), "-f", "null", "-"], capture_output=True, text=True, check=False
    )
    counted = re.findall(r"frame=\s*(\d+)", probe.stderr)
    assert probe.returncode == 0 and int(counted[-1]) == info["frames"]


def test_mp4_without_ffmpeg_says_so(run_path, tmp_path, monkeypatch):
    monkeypatch.setattr("napoleon.clip.shutil.which", lambda name: None)
    with pytest.raises(ValueError, match="ffmpeg"):
        write_clip(run_path, tmp_path / "c.mp4")
