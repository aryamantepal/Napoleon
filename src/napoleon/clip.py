"""Short clips of a run: one frame per turn, as a GIF or an MP4.

Each frame draws a replay frame (``napoleon.replay._frame``: hex map, units, cities), a header
strip with the turn and score, and the agent's reasoning for the last step of the turn cut to
two lines. A GIF needs only Pillow (the optional ``clip`` extra, imported here on first use);
an MP4 also needs ``ffmpeg`` on PATH.

Frames are drawn in palette mode with one fixed palette, so the GIF writer stores only what
changed between turns. Measured: a synthetic 330-turn 84x54 map with 35% of tiles' fog
flipping at random each turn came to 14.3 MB, and the 69-turn live run
``runs/overnight/greedy-dist-24.jsonl`` to 0.8 MB. No full-length live game has been clipped.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from napoleon.hexgrid import DIRECTIONS
from napoleon.recording import load_run
from napoleon.replay import build_replay

BARBARIAN = 63
MAP_MAX = (640, 400)  # the map fits in this many pixels
MIN_WIDTH = 480  # wide enough for two lines of reasoning
HEADER_H, CAPTION_H = 28, 46
MIN_SIZE, MAX_SIZE = 2.0, 14.0
SQ3 = math.sqrt(3)

BG = (22, 22, 20)
PANEL = (32, 31, 29)
TEXT = (236, 235, 230)
MUTED = (176, 174, 167)

TERRAIN = {
    "ocean": (156, 195, 230),
    "coast": (185, 215, 239),
    "mountain": (154, 149, 140),
    "snow": (241, 241, 239),
    "tundra": (197, 201, 180),
    "desert": (234, 217, 166),
    "plains": (217, 207, 138),
    "grass": (169, 207, 138),
    "other": (207, 202, 192),
}
LAND = ("snow", "tundra", "desert", "plains", "grass")
FEATURES = {"forest": (38, 94, 48), "jungle": (20, 110, 80), "marsh": (86, 110, 130)}
ME_COLOR, BARB_COLOR = (47, 95, 208), (40, 40, 40)
OTHERS = [
    (192, 57, 43),
    (142, 68, 173),
    (230, 126, 34),
    (22, 160, 133),
    (214, 51, 132),
    (120, 85, 45),
]
TINT = 0.28  # how far an owned tile's fill moves toward its owner's colour
FOG = 0.55  # how far a remembered tile moves toward the background

Color = tuple[int, int, int]


def _mix(a: Color, b: Color, t: float) -> Color:
    return (
        round(a[0] + (b[0] - a[0]) * t),
        round(a[1] + (b[1] - a[1]) * t),
        round(a[2] + (b[2] - a[2]) * t),
    )


def _terrain_class(terrain: str) -> str:
    t = terrain.lower()
    if "ocean" in t:
        return "ocean"
    if "coast" in t or "lake" in t:
        return "coast"
    if "mountain" in t:
        return "mountain"
    for base in LAND:
        if base in t:
            return f"{base}_hills" if "hills" in t else base
    return "other"


class Palette:
    """Every colour a frame uses, fixed up front so all frames share one GIF palette."""

    def __init__(self) -> None:
        self.colors: list[Color] = []
        self._index: dict[Color, int] = {}
        self.fill: dict[tuple[str, bool, str], int] = {}
        classes = dict(TERRAIN) | {f"{b}_hills": _mix(TERRAIN[b], (90, 80, 60), 0.35) for b in LAND}
        tints: dict[str, Color | None] = {
            "none": None,
            "me": ME_COLOR,
            "other": OTHERS[0],
            "barb": BARB_COLOR,
        }
        for cls, base in classes.items():
            for tint, tc in tints.items():
                lit = base if tc is None else _mix(base, tc, TINT)
                self.fill[(cls, True, tint)] = self.add(lit)
                self.fill[(cls, False, tint)] = self.add(_mix(lit, BG, FOG))
        self.bg, self.panel, self.text, self.muted = (self.add(c) for c in (BG, PANEL, TEXT, MUTED))
        self.white = self.add((255, 255, 255))
        self.black = self.add((0, 0, 0))
        self.owner = {c: self.add(c) for c in [ME_COLOR, BARB_COLOR, *OTHERS]}
        self.feature = {name: self.add(c) for name, c in FEATURES.items()}
        assert len(self.colors) <= 256

    def add(self, c: Color) -> int:
        if c not in self._index:
            self._index[c] = len(self.colors)
            self.colors.append(c)
        return self._index[c]

    def flat(self) -> list[int]:
        flat = [v for c in self.colors for v in c]
        return flat + [0] * (768 - len(flat))


def owner_color(owner: int | None, me: int) -> Color:
    if owner == me:
        return ME_COLOR
    if owner == BARBARIAN:
        return BARB_COLOR
    # Real Civ VI gives units of other civs owner -1 or their player id; either way a stable colour.
    return OTHERS[(owner or 0) % len(OTHERS)]


def _tint(owner: int | None, me: int) -> str:
    if owner is None:
        return "none"
    return "me" if owner == me else "barb" if owner == BARBARIAN else "other"


def _xy(q: float, r: float, size: float) -> tuple[float, float]:
    return size * SQ3 * (q + r / 2), size * 1.5 * r


def parse_turns(spec: str) -> tuple[int | None, int | None]:
    """``50-80``, ``50-`` (from 50), ``-80`` (up to 80) or ``50`` (that turn only)."""
    m = re.fullmatch(r"\s*(\d+)?\s*(-)?\s*(\d+)?\s*", spec)
    if not m or (m.group(1) is None and m.group(3) is None):
        raise ValueError(f"bad --turns {spec!r}: use A-B, A- or -B")
    a, dash, b = m.groups()
    if dash is None:
        return int(a), int(a)
    return (int(a) if a else None), (int(b) if b else None)


def _pillow() -> tuple[Any, Any, Any, Any]:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ValueError(
            "napoleon clip needs Pillow: pip install 'napoleon[clip]' (or: pip install pillow)"
        ) from exc
    import PIL

    return Image, ImageDraw, ImageFont, PIL


def _font(ImageFont: Any, size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1 has only the bitmap font
        return ImageFont.load_default()


@dataclass
class Layout:
    """Where the map goes. Computed once over every frame, so the camera never jumps."""

    size: float
    x0: float
    y0: float
    map_w: int
    map_h: int
    width: int
    height: int

    @classmethod
    def fit(cls, frames: Sequence[dict[str, Any]]) -> Layout:
        pts: list[tuple[int, int]] = []
        for f in frames:
            pts += [(t[0], t[1]) for t in f["tiles"]]
            pts += [(u[3], u[4]) for u in f["units"]]
            pts += [(c[3], c[4]) for c in f["cities"]]
        if not pts:
            pts = [(0, 0)]
        unit = [_xy(q, r, 1.0) for q, r in pts]
        lo_x, hi_x = min(x for x, _ in unit), max(x for x, _ in unit)
        lo_y, hi_y = min(y for _, y in unit), max(y for _, y in unit)
        # A hex spans SQ3 by 2 around its centre.
        span_x, span_y = hi_x - lo_x + SQ3, hi_y - lo_y + 2.0
        size = max(MIN_SIZE, min(MAX_SIZE, MAP_MAX[0] / span_x, MAP_MAX[1] / span_y))
        map_w, map_h = math.ceil(span_x * size), math.ceil(span_y * size)
        width = max(MIN_WIDTH, map_w) + (max(MIN_WIDTH, map_w) % 2)
        height = HEADER_H + map_h + CAPTION_H + (map_h % 2)
        off_x = (width - map_w) / 2 + SQ3 * size / 2 - lo_x * size
        return cls(size, off_x, HEADER_H + size - lo_y * size, map_w, map_h, width, height)

    def px(self, q: float, r: float) -> tuple[float, float]:
        x, y = _xy(q, r, self.size)
        return x + self.x0, y + self.y0


def wrap_two_lines(text: str, width: float, measure: Any) -> list[str]:
    """Greedy word wrap into at most two lines, ending the second with ``...`` if text is cut."""

    def cut(line: str) -> str:
        while len(line) > 1 and measure(line + "...") > width:
            line = line[:-1]
        return line + "..."

    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if measure(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    if len(lines) > 2:
        return [lines[0], cut(lines[1])]
    # A single word wider than the strip is cut as well.
    return [line if measure(line) <= width else cut(line) for line in lines]


def caption(steps: Sequence[dict[str, Any]]) -> str:
    """The agent's reasoning for the last step of a turn.

    A turnplan run records the turn's plan as a ``turn_plan`` agent event; its goal is the
    reasoning (the steps only repeat it behind a ``[plan]`` tag). Other agents: the last step
    that has any reasoning.
    """
    for s in steps:
        for e in s.get("agent_events") or []:
            if e.get("type") == "turn_plan" and e.get("goal"):
                return f"Plan: {e['goal']}"
    for s in reversed(steps):
        if s.get("reasoning"):
            return " ".join(str(s["reasoning"]).split())
    return ""


class Renderer:
    def __init__(self, layout: Layout, title: str = "") -> None:
        self.Image, self.ImageDraw, ImageFont, _ = _pillow()
        self.layout = layout
        self.title = title
        self.palette = Palette()
        self.big, self.small, self.tiny = (_font(ImageFont, n) for n in (15, 12, 10))
        s = layout.size
        self.hex = [
            (s * math.cos(math.radians(60 * i - 30)), s * math.sin(math.radians(60 * i - 30)))
            for i in range(6)
        ]
        # The two hex vertices that make up the edge shared with each neighbour direction.
        self.edges = []
        for dq, dr in DIRECTIONS:
            mx, my = _xy(dq, dr, s)
            ranked = sorted(range(6), key=lambda i: math.dist(self.hex[i], (mx / 2, my / 2)))
            self.edges.append((self.hex[ranked[0]], self.hex[ranked[1]]))

    def _label(self, d: Any, x: float, y: float, text: str) -> None:
        """City name, centred on x, with a white halo so it reads on any terrain."""
        p = self.palette
        w = d.textlength(text, font=self.tiny)
        x = min(max(x - w / 2, 1), self.layout.width - w - 1)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            d.text((x + dx, y + dy), text, fill=p.white, font=self.tiny)
        d.text((x, y), text, fill=p.black, font=self.tiny)

    def render(self, frame: dict[str, Any], text: str = "") -> Any:
        lay, p, s = self.layout, self.palette, self.layout.size
        me = frame["player"]
        img = self.Image.new("P", (lay.width, lay.height), p.bg)
        img.putpalette(p.flat())
        d = self.ImageDraw.Draw(img)

        owners = {(t[0], t[1]): t[3] for t in frame["tiles"]}
        for q, r, terrain, owner, visible, _feature, _impr in frame["tiles"]:
            cx, cy = lay.px(q, r)
            idx = p.fill[(_terrain_class(terrain), bool(visible), _tint(owner, me))]
            d.polygon([(cx + hx, cy + hy) for hx, hy in self.hex], fill=idx, outline=idx)
        width = 2 if s >= 6 else 1
        for q, r, _t, owner, _v, feature, _i in frame["tiles"]:
            cx, cy = lay.px(q, r)
            if owner is not None:
                color = p.owner[owner_color(owner, me)]
                for (dq, dr), (a, b) in zip(DIRECTIONS, self.edges, strict=True):
                    if owners.get((q + dq, r + dr)) != owner:
                        d.line([(cx + a[0], cy + a[1]), (cx + b[0], cy + b[1])], color, width)
            if s >= 5 and feature in p.feature:
                k = max(1.0, s * 0.2)
                d.ellipse([cx - k, cy - k, cx + k, cy + k], fill=p.feature[feature])

        half = max(2.5, s * 0.7)
        city_at = {(c[3], c[4]) for c in frame["cities"]}
        for _id, owner, name, q, r, _pop, _prod in frame["cities"]:
            cx, cy = lay.px(q, r)
            color = p.owner[owner_color(owner, me)]
            d.rectangle(
                [cx - half, cy - half, cx + half, cy + half],
                fill=color,
                outline=p.white if s >= 4 else None,
            )
            self._label(d, cx, cy - half - 11, str(name))
        rad = max(1.8, s * 0.45)
        for _id, owner, utype, q, r, _hp in frame["units"]:
            cx, cy = lay.px(q, r)
            if (q, r) in city_at:
                cx, cy = cx + half, cy + half
            d.ellipse(
                [cx - rad, cy - rad, cx + rad, cy + rad],
                fill=p.owner[owner_color(owner, me)],
                outline=p.white if s >= 4 else None,
            )
            if rad >= 5:
                d.text((cx, cy), str(utype)[:1].upper(), fill=p.white, font=self.tiny, anchor="mm")

        d.rectangle([0, 0, lay.width, HEADER_H - 1], fill=p.panel)
        head = f"Turn {frame['turn']}"
        d.text((8, 5), head, fill=p.text, font=self.big)
        x = 8 + d.textlength(head, font=self.big) + 16
        stats = f"Score {frame['score']}   Cities {sum(c[1] == me for c in frame['cities'])}"
        d.text((x, 7), stats, fill=p.text, font=self.small)
        if self.title:
            w = d.textlength(self.title, font=self.small)
            d.text((lay.width - w - 8, 7), self.title, fill=p.muted, font=self.small)
        top = lay.height - CAPTION_H
        d.rectangle([0, top, lay.width, lay.height], fill=p.panel)
        lines = wrap_two_lines(text, lay.width - 16, lambda t: d.textlength(t, font=self.small))
        for n, line in enumerate(lines):
            d.text((8, top + 5 + n * 17), line, fill=p.text, font=self.small)
        return img


def select_frames(
    replay: dict[str, Any], turns: tuple[int | None, int | None] = (None, None)
) -> list[dict[str, Any]]:
    lo, hi = turns
    frames = [
        f
        for f in replay["frames"]
        if (lo is None or f["turn"] >= lo) and (hi is None or f["turn"] <= hi)
    ]
    if not frames:
        have = [f["turn"] for f in replay["frames"]]
        raise ValueError(
            f"no frames in turns {lo}-{hi}: the run has turns {have[0]}-{have[-1]}"
            if have
            else "the run has no frames"
        )
    return frames


def render_clip(
    replay: dict[str, Any], turns: tuple[int | None, int | None] = (None, None)
) -> tuple[Layout, Iterator[Any]]:
    """The layout and a lazy stream of frame images (one per turn, in turn order)."""
    frames = select_frames(replay, turns)
    by_turn: dict[int, list[dict[str, Any]]] = {}
    for s in replay["steps"]:
        by_turn.setdefault(s["turn"], []).append(s)
    run = replay["run"]
    layout = Layout.fit(frames)
    renderer = Renderer(layout, f"{run['agent']} / {run['scenario']}")
    return layout, (renderer.render(f, caption(by_turn.get(f["turn"], []))) for f in frames)


def _write_gif(images: Iterator[Any], out: Path, n: int, fps: float) -> None:
    first = next(images)
    ms = max(20, round(1000 / fps))
    # Hold the last turn a little so the final score can be read.
    durations = [ms] * (n - 1) + [max(ms, 1500)]
    first.save(
        out,
        save_all=True,
        append_images=images,
        duration=durations,
        loop=0,
        optimize=False,
    )


def _write_mp4(images: Iterator[Any], out: Path, fps: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("MP4 output needs ffmpeg on PATH; write a .gif instead")
    with tempfile.TemporaryDirectory(prefix="napoleon-clip-") as tmp:
        for n, img in enumerate(images):
            img.convert("RGB").save(Path(tmp) / f"{n:05d}.png")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps)]
        cmd += ["-i", str(Path(tmp) / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        cmd += ["-crf", "23", str(out)]
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise ValueError(f"ffmpeg failed: {done.stderr.strip()[-300:]}")


def write_clip(
    run_path: str | Path,
    out: str | Path,
    turns: tuple[int | None, int | None] = (None, None),
    fps: float = 8.0,
) -> dict[str, Any]:
    """Write a GIF (``.gif``) or MP4 (``.mp4``) of the run, one frame per turn."""
    out = Path(out)
    kind = out.suffix.lower()
    if kind not in (".gif", ".mp4"):
        raise ValueError(f"--out must end in .gif or .mp4, not {out.suffix!r}")
    if fps <= 0:
        raise ValueError("--fps must be positive")
    if kind == ".mp4" and shutil.which("ffmpeg") is None:
        raise ValueError("MP4 output needs ffmpeg on PATH; write a .gif instead")
    _pillow()
    replay = build_replay(load_run(run_path))
    frames = select_frames(replay, turns)
    layout, images = render_clip(replay, turns)
    if kind == ".gif":
        _write_gif(images, out, len(frames), fps)
    else:
        _write_mp4(images, out, fps)
    return {
        "frames": len(frames),
        "turns": [frames[0]["turn"], frames[-1]["turn"]],
        "size": [layout.width, layout.height],
        "last_score": frames[-1]["score"],
        "out": str(out),
        "bytes": out.stat().st_size,
    }
