"""A versioned library of lessons on disk, and the hook that puts them in a prompt.

Layout under the library directory (``skills/`` by default)::

    lessons/<lesson id>.json   one lesson, never edited; it names the run it came from
    versions/v0001.json        one version: its parent and the ids of the lessons it holds
    CURRENT                    the version agents use now
    scores.jsonl               one line per game played with a version (``scores.py``)

``v0000`` is the empty library: games played before any lesson are logged against it, so
the first real version has a baseline. Versions are never rewritten. Rolling back a version
adds a new one that holds its parent's lessons, so the history keeps every step.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from napoleon.agents.base import Agent, Decision
from napoleon.lessons.review import Lesson
from napoleon.schema import Snapshot
from napoleon.skills import tokens

DEFAULT_DIR = Path("skills")
EMPTY = "v0000"
MAX_LESSONS = 40


class LibraryError(ValueError):
    pass


class Version(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    parent: str | None
    lessons: tuple[str, ...]
    note: str = ""
    run_id: str | None = None  # the run whose review added this version's new lessons
    reverts: str | None = None  # set on a rollback: the version it undoes
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def version_number(name: str) -> int:
    if len(name) != 5 or name[0] != "v" or not name[1:].isdigit():
        raise LibraryError(f"{name!r} is not a version name like v0003")
    return int(name[1:])


class LessonLibrary:
    def __init__(self, root: str | Path = DEFAULT_DIR, max_lessons: int = MAX_LESSONS) -> None:
        self.root = Path(root)
        self.max_lessons = max_lessons

    # Reading ----------------------------------------------------------------------

    @property
    def current(self) -> str:
        path = self.root / "CURRENT"
        return path.read_text(encoding="utf-8").strip() if path.exists() else EMPTY

    def versions(self) -> list[Version]:
        """Every version, oldest first, starting with the empty ``v0000``."""
        out = [Version(version=EMPTY, parent=None, lessons=(), note="empty library")]
        folder = self.root / "versions"
        if folder.exists():
            for p in sorted(folder.glob("v*.json")):
                out.append(Version.model_validate_json(p.read_text(encoding="utf-8")))
        return out

    def version(self, name: str) -> Version:
        version_number(name)
        if name == EMPTY:
            return self.versions()[0]
        path = self.root / "versions" / f"{name}.json"
        if not path.exists():
            raise LibraryError(f"no version {name} in {self.root}")
        return Version.model_validate_json(path.read_text(encoding="utf-8"))

    def lesson(self, lesson_id: str) -> Lesson:
        path = self.root / "lessons" / f"{lesson_id}.json"
        return Lesson.model_validate_json(path.read_text(encoding="utf-8"))

    def lessons(self, version: str | None = None) -> list[Lesson]:
        return [self.lesson(i) for i in self.version(version or self.current).lessons]

    # Writing ----------------------------------------------------------------------

    def _next_name(self) -> str:
        return f"v{version_number(self.versions()[-1].version) + 1:04d}"

    def _publish(self, v: Version) -> Version:
        _write_atomic(self.root / "versions" / f"{v.version}.json", v.model_dump_json(indent=1))
        _write_atomic(self.root / "CURRENT", v.version + "\n")
        return v

    def add(self, lessons: Iterable[Lesson], note: str = "") -> Version:
        """Store ``lessons`` and publish a new version: the current one plus these.

        All new lessons must come from one run. A lesson whose id is already stored is
        refused, so reviewing the same run twice cannot add its lessons twice."""
        new = list(lessons)
        if not new:
            raise LibraryError("no lessons to add")
        runs = {lesson.run_id for lesson in new}
        if len(runs) != 1:
            raise LibraryError(f"one version takes lessons from one run, got {sorted(runs)}")
        base = self.version(self.current)
        for lesson in new:
            if (self.root / "lessons" / f"{lesson.id}.json").exists():
                raise LibraryError(f"lesson {lesson.id} is already in the library")
        if len(base.lessons) + len(new) > self.max_lessons:
            raise LibraryError(
                f"the library would hold more than {self.max_lessons} lessons; roll back or prune"
            )
        for lesson in new:
            _write_atomic(
                self.root / "lessons" / f"{lesson.id}.json", lesson.model_dump_json(indent=1)
            )
        return self._publish(
            Version(
                version=self._next_name(),
                parent=base.version,
                lessons=(*base.lessons, *(lesson.id for lesson in new)),
                note=note,
                run_id=next(iter(runs)),
            )
        )

    def rollback(self, bad: str, reason: str = "") -> Version:
        """Publish a new version holding the lessons ``bad`` started from (its parent's)."""
        target = self.version(bad)
        if target.parent is None:
            raise LibraryError(f"{bad} has no parent to roll back to")
        parent = self.version(target.parent)
        return self._publish(
            Version(
                version=self._next_name(),
                parent=self.current,
                lessons=parent.lessons,
                note=reason or f"roll back {bad} to {parent.version}'s lessons",
                reverts=bad,
            )
        )


# Retrieval --------------------------------------------------------------------------


def snapshot_query(snap: Snapshot) -> str:
    """Words describing the situation, matched against lesson text and tags."""
    phase = snap.turn / max(1, snap.max_turns)
    words = ["early" if phase < 0.25 else "mid" if phase < 0.6 else "late"]
    n = len(snap.cities)
    words += ["capital", "expansion", "settle"] if n < 3 else ["cities"]
    mine = [u for u in snap.units if u.owner == snap.player.id]
    words += sorted({u.type for u in mine})
    words += sorted({b.kind.replace("_", " ") for b in snap.blockers})
    if any(c.at_war for c in snap.contacts):
        words += ["war", "defend", "military"]
    if any(u.owner != snap.player.id for u in snap.units):
        words += ["barbarian", "enemy", "threat"]
    if snap.tech.current is None:
        words += ["research", "tech"]
    return " ".join(words)


def rank(lessons: list[Lesson], query: str, k: int) -> list[Lesson]:
    """The ``k`` lessons best matching ``query`` by TF-IDF over text and tags. Ties go to the
    newer lesson. A lesson with no word in common still ranks, after all those with one."""
    if not lessons:
        return []
    docs = [tokens(" ".join([lesson.text, *lesson.tags, *lesson.tags])) for lesson in lessons]
    df = Counter(w for words in docs for w in set(words))
    n = len(docs)

    def vec(words: list[str]) -> dict[str, float]:
        tf = Counter(words)
        return {w: c * (math.log((1 + n) / (1 + df.get(w, 0))) + 1) for w, c in tf.items()}

    q = vec(tokens(query))
    qn = math.sqrt(sum(v * v for v in q.values())) or 1.0
    scored = []
    for i, words in enumerate(docs):
        d = vec(words)
        dn = math.sqrt(sum(v * v for v in d.values())) or 1.0
        scored.append((sum(q[w] * d.get(w, 0.0) for w in q) / (qn * dn), i))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    return [lessons[i] for _, i in scored[:k]]


@dataclass
class LessonHook:
    """Policy-agnostic retrieval: ``hook(snapshot)`` returns a prompt section with the
    relevant lessons of the library's current version, or ``""`` when there are none.

    Any policy can call it on each turn and put the text in its prompt. The version is read
    once, when the hook is made, so one game uses one version throughout."""

    library: LessonLibrary
    k: int = 3

    def __post_init__(self) -> None:
        self.version = self.library.current
        self.pool = self.library.lessons(self.version)

    def retrieve(self, snap: Snapshot) -> list[Lesson]:
        live = [lesson for lesson in self.pool if lesson.applies(snap.turn)]
        return rank(live, snapshot_query(snap), self.k)

    def __call__(self, snap: Snapshot) -> str:
        return self.render(self.retrieve(snap))

    @staticmethod
    def render(found: list[Lesson]) -> str:
        if not found:
            return ""
        body = "\n".join(f"- {lesson.text}" for lesson in found)
        return f"\n\n# Lessons from your past games\n{body}"

    def config(self) -> dict[str, Any]:
        return {"dir": str(self.library.root), "version": self.version, "k": self.k}


class LessonAgent:
    """Wraps an agent whose prompt takes extra system text (its ``lessons`` attribute) and
    sets that text from a ``LessonHook`` before every decision. Everything else is passed
    through, and the run header's config records the library version the game used."""

    def __init__(self, inner: Agent, hook: LessonHook) -> None:
        if not isinstance(getattr(inner, "lessons", None), str):
            raise LibraryError(
                f"the {inner.name} agent has no prompt slot for lessons; "
                "call LessonHook directly from its policy"
            )
        self.inner = inner
        self.hook = hook
        self.name = inner.name
        self._shown: tuple[str, ...] = ()

    def __getattr__(self, attr: str) -> Any:
        if attr == "inner":  # not set yet (copying, unpickling): don't recurse
            raise AttributeError(attr)
        return getattr(self.inner, attr)

    def config(self) -> dict[str, Any]:
        base = self.inner.config() if hasattr(self.inner, "config") else {}
        return {**base, "lessons": self.hook.config()}

    def reset(self, seed: int) -> None:
        self._shown = ()
        self.inner.reset(seed)

    def act(self, snapshot: Snapshot) -> Decision:
        found = self.hook.retrieve(snapshot)
        self.inner.lessons = self.hook.render(found)  # type: ignore[attr-defined]
        decision = self.inner.act(snapshot)
        ids = tuple(lesson.id for lesson in found)
        if ids == self._shown:
            return decision
        self._shown = ids
        event = {
            "type": "lessons",
            "version": self.hook.version,
            "ids": list(ids),
            "text": self.inner.lessons,  # type: ignore[attr-defined]
        }
        return Decision(
            decision.action, decision.reasoning, decision.usage, (*decision.events, event)
        )
