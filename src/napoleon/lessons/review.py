"""Post-game review: read a finished run and turn it into one to three concrete lessons.

``digest_run`` boils a run file down to what a reviewer needs: the score curve at fixed
turns, the turns where the score fell or trailed the best rival, the orders the game refused,
a sample of the agent's plans, and how the game ended. ``review_run`` shows that digest to an
LLM and parses its reply into ``Lesson`` objects, each tagged with the run it came from.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from napoleon.llm import LLMClient, extract_json
from napoleon.recording import Run
from napoleon.schema import Snapshot
from napoleon.usage import Usage

# Turns at which the score is read, for the review and for the per-version score log.
SCORE_TURNS = (10, 25, 50, 75, 100, 150, 200, 250, 300, 330)
MAX_LESSONS = 3
CLIP = 240


def clip(text: str | None, n: int = CLIP) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


class ReviewError(ValueError):
    """The reviewer gave no usable lesson."""


class Lesson(BaseModel):
    """One lesson from one game. Immutable once stored; ``run_id`` is the game it came from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    text: str
    run_id: str
    tags: tuple[str, ...] = ()
    turn_from: int | None = None
    turn_to: int | None = None
    evidence: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @field_validator("text")
    @classmethod
    def _text(cls, v: str) -> str:
        v = " ".join(v.split())
        if not 10 <= len(v) <= 300:
            raise ValueError("a lesson is 10 to 300 characters")
        return v

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(t.strip().lower() for t in v if t.strip())[:8]

    def applies(self, turn: int) -> bool:
        return (self.turn_from is None or turn >= self.turn_from) and (
            self.turn_to is None or turn <= self.turn_to
        )


# The digest -------------------------------------------------------------------------


def score_at(snaps: list[Snapshot], turns: tuple[int, ...] = SCORE_TURNS) -> dict[int, int]:
    """The player's score at each of ``turns`` the run reached: the last snapshot at or
    before that turn, so a turn the recording skipped still reads the score the game had."""
    by_turn = {s.turn: s.player.score for s in snaps}
    if not by_turn:
        return {}
    last = max(by_turn)
    out: dict[int, int] = {}
    for t in turns:
        if t > last:
            break
        seen = [k for k in by_turn if k <= t]
        if seen:
            out[t] = by_turn[max(seen)]
    return out


def _rival_best(snap: Snapshot) -> int | None:
    scores = [c.score for c in snap.contacts if c.score is not None]
    return max(scores) if scores else None


def _spans(turns: list[int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for t in turns:
        if spans and t - spans[-1][1] <= 1:
            spans[-1] = (spans[-1][0], t)
        else:
            spans.append((t, t))
    return spans


@dataclass
class RunDigest:
    run_id: str
    agent: str
    backend: str
    scenario: str
    first_turn: int
    last_turn: int
    end_reason: str
    final_score: int
    score_at: dict[int, int]
    score_drops: list[tuple[int, int, int]]  # (turn, before, after)
    behind: list[tuple[int, int]]  # spans of turns where a rival led
    cities_at: dict[int, int]
    steps: int
    refused: int
    refusals: list[tuple[str, int, str]]  # (error, count, an example "turn N: action")
    plans: list[tuple[int, str]]  # (turn, the reasoning behind the turn's first action)
    lessons_version: str | None = None


def digest_run(run: Run, max_plans: int = 12) -> RunDigest:
    snaps = run.turn_snapshots()
    if not snaps:
        raise ReviewError("the run has no snapshots to review")
    by_turn = {s.turn: s for s in snaps}
    turns = sorted(by_turn)
    drops = [
        (t, by_turn[p].player.score, by_turn[t].player.score)
        for p, t in zip(turns, turns[1:], strict=False)
        if by_turn[t].player.score < by_turn[p].player.score
    ]
    behind = [
        t
        for t in turns
        if (best := _rival_best(by_turn[t])) is not None and best > by_turn[t].player.score
    ]
    errors: Counter[str] = Counter()
    example: dict[str, str] = {}
    for s in run.steps:
        if s.result.ok:
            continue
        err = clip(s.result.error or "refused", 120)
        errors[err] += 1
        act = s.action.model_dump_json() if s.action is not None else json.dumps(s.raw_action)
        example.setdefault(err, f"turn {s.turn}: {clip(act, 120)}")
    first_reason: dict[int, str] = {}
    for s in run.steps:
        if s.reasoning and s.turn not in first_reason:
            first_reason[s.turn] = s.reasoning
    plan_turns = sorted(first_reason)
    if len(plan_turns) > max_plans:  # spread the sample over the whole game
        stride = len(plan_turns) / max_plans
        plan_turns = [plan_turns[int(i * stride)] for i in range(max_plans)]
    config = run.header.config.get("lessons") if isinstance(run.header.config, dict) else None
    footer = run.footer
    return RunDigest(
        run_id=run.header.run_id,
        agent=run.header.agent,
        backend=run.header.backend,
        scenario=run.header.scenario,
        first_turn=turns[0],
        last_turn=turns[-1],
        end_reason=footer.reason if footer is not None else "cut off (no footer)",
        final_score=snaps[-1].player.score,
        score_at=score_at(snaps),
        score_drops=drops,
        behind=_spans(behind),
        cities_at={t: len(by_turn[t].cities) for t in score_at(snaps)},
        steps=len(run.steps),
        refused=sum(errors.values()),
        refusals=[(e, n, example[e]) for e, n in errors.most_common(6)],
        plans=[(t, clip(first_reason[t])) for t in plan_turns],
        lessons_version=config.get("version") if isinstance(config, dict) else None,
    )


def render_digest(d: RunDigest) -> str:
    lines = [
        f"Run {d.run_id}: agent {d.agent} on {d.backend}, scenario {d.scenario}.",
        f"Turns {d.first_turn}-{d.last_turn}; ended: {d.end_reason}; final score {d.final_score}.",
        "Score (cities) at fixed turns: "
        + (
            ", ".join(f"T{t} {s} ({d.cities_at.get(t, '?')})" for t, s in d.score_at.items())
            or "none reached"
        ),
    ]
    if d.score_drops:
        lines.append(
            "Score fell on: "
            + ", ".join(f"T{t} {a}->{b}" for t, a, b in d.score_drops[:10])
            + (f" (+{len(d.score_drops) - 10} more)" if len(d.score_drops) > 10 else "")
        )
    if d.behind:
        lines.append(
            "A rival led on turns: "
            + ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in d.behind)
        )
    lines.append(f"Orders: {d.steps}, refused by the game: {d.refused}.")
    for err, n, ex in d.refusals:
        lines.append(f"- {n}x {err} (e.g. {ex})")
    if d.plans:
        lines.append("The agent's plans (reasoning behind its first order of a turn):")
        lines += [f"- T{t}: {p}" for t, p in d.plans]
    return "\n".join(lines)


# The review -------------------------------------------------------------------------

REVIEW_PROMPT = f"""\
You review one finished game of Civilization VI played by an AI agent, and write lessons
that will be shown to the agent in its next games.

Write 1 to {MAX_LESSONS} lessons. Each must be:
- concrete and actionable: what to do, by when ("settle the second city before turn 30"),
  not a platitude ("expand more");
- backed by this game's evidence: a score fall, a turn a rival pulled ahead, refused orders,
  or a plan that did not work;
- at most 300 characters.

Reply with one JSON object and nothing else:
{{"lessons": [{{"text": "...", "tags": ["expansion", "settler"], "turns": [1, 40],
  "evidence": "why this game shows it"}}]}}
"turns" is the turn range the lesson applies to; omit it if it applies all game. "tags" are a
few lowercase words used to find the lesson when it is relevant.
"""


@dataclass
class Review:
    lessons: list[Lesson]
    usage: Usage
    digest: RunDigest
    raw: list[str]


def parse_lessons(text: str, run_id: str) -> tuple[list[Lesson], list[str]]:
    """Lessons from a reviewer reply, plus the problems with entries that were dropped."""
    obj = extract_json(text)
    if obj is None or not isinstance(obj.get("lessons"), list):
        return [], ['the reply must be a JSON object with a "lessons" list']
    lessons: list[Lesson] = []
    problems: list[str] = []
    for i, item in enumerate(obj["lessons"][:MAX_LESSONS]):
        if not isinstance(item, dict):
            problems.append(f"lesson {i} is not an object")
            continue
        turns = item.get("turns")
        lo = hi = None
        if isinstance(turns, list) and len(turns) == 2 and all(isinstance(t, int) for t in turns):
            lo, hi = sorted(turns)
        tags = item.get("tags")
        try:
            lessons.append(
                Lesson(
                    id=f"{run_id}-{len(lessons) + 1}",
                    text=str(item.get("text", "")),
                    run_id=run_id,
                    tags=tuple(str(t) for t in tags) if isinstance(tags, list) else (),
                    turn_from=lo,
                    turn_to=hi,
                    evidence=clip(str(item.get("evidence", "")), 300),
                )
            )
        except ValidationError as exc:
            problems.append(f"lesson {i}: {exc.errors()[0]['msg']}")
    return lessons, problems


def review_run(run: Run, client: LLMClient, *, max_tokens: int = 1024, retries: int = 1) -> Review:
    """Ask ``client`` for lessons from ``run``. Retries once with the problems pointed out.

    Raises ``ReviewError`` when no usable lesson comes back."""
    digest = digest_run(run)
    messages = [
        {"role": "system", "content": REVIEW_PROMPT},
        {"role": "user", "content": render_digest(digest)},
    ]
    usage = Usage()
    raw: list[str] = []
    problems: list[str] = []
    for _ in range(retries + 1):
        reply = client.complete(messages, max_tokens=max_tokens)
        usage = usage + reply.usage
        raw.append(reply.text)
        lessons, problems = parse_lessons(reply.text, digest.run_id)
        if lessons:
            return Review(lessons, usage, digest, raw)
        messages += [
            {"role": "assistant", "content": reply.text},
            {
                "role": "user",
                "content": "No usable lesson: " + "; ".join(problems) + ". Try again.",
            },
        ]
    raise ReviewError("no usable lesson from the reviewer: " + "; ".join(problems))
