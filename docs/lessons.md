# Learning from live games: lessons, versions, scores

Issue #99. A few live Civ VI games a day are too few for RL, but enough for the agent to
write itself notes after each game. This is the plumbing for that; nothing here trains a
model, and nothing here has run on live Civ VI yet.

## The loop

```sh
# 0. Baseline games with the empty library (v0000).
napoleon run --backend civ6 --attach --agent direct --lessons skills/ --out runs/lessons/g1.jsonl
napoleon lessons log runs/lessons/g1.jsonl            # version comes from the run header

# 1. Review a finished game: an LLM writes 1-3 lessons; they become a new version.
napoleon lessons review runs/lessons/g1.jsonl         # --dry-run to only print them
napoleon lessons review runs/lessons/g1.jsonl --digest  # what the reviewer is shown

# 2. Play the next games with the new version and log them.
napoleon run ... --lessons skills/ --out runs/lessons/g2.jsonl
napoleon lessons log runs/lessons/g2.jsonl

# 3. Keep or revert.
napoleon lessons status --turn 100                    # every version, every game, a verdict
napoleon lessons rollback v0003 --reason "T100 score fell"

# 4. Later: training data.
napoleon lessons export runs/lessons/*.jsonl --out runs/lessons/sft.jsonl --format sft
```

A run played without `--lessons` can still be logged: `napoleon lessons log RUN --version v0000`.

## Review (`napoleon.lessons.review`)

`digest_run` reduces a run file to: the score and city count at fixed turns
(10, 25, 50, 75, 100, 150, 200, 250, 300, 330), the turns the score fell, the turns a rival
led (from contact scores, when the backend has them), the refused orders grouped by error
with an example each, a sample of the agent's plans (the reasoning behind each turn's first
order), and how the game ended. `review_run` sends that digest to an LLM, asks for 1-3
concrete lessons as JSON (text, tags, an optional turn range, evidence), drops malformed
ones, and retries once if none are usable. Each lesson's id is `<run id>-<n>`.

## Library (`napoleon.lessons.library`)

See `skills/README.md` for the layout. Versions are append-only: a review adds a version
holding the current lessons plus the new ones, and a rollback adds a version holding the
lessons the bad version started from. Lessons are never edited or deleted, so each stays
linked to its game. The library holds at most 40 lessons; past that, roll back or prune.

## Retrieval (`LessonHook`, `LessonAgent`)

`LessonHook(library, k)` is policy-agnostic: call it with a snapshot and it returns a prompt
section with up to `k` lessons, or `""`. It keeps lessons whose turn range covers the turn
and ranks them by TF-IDF between the lesson's text and tags and words describing the
snapshot (game phase, city count, unit types, blockers, war, enemies nearby). It reads the
library version once, so a game uses one version throughout.

`LessonAgent` wraps any agent with a `lessons` prompt slot (`direct`, `react`) and fills it
before each decision; `napoleon run --lessons DIR` does this. The run header's config gets
`lessons: {dir, version, k}`, and a step's agent events get `{"type": "lessons", "version", "ids", "text"}` when
the shown lessons change (`text` is what the prompt got). `TurnPlanPolicy` takes the hook
itself (`--agent turnplan --lessons skills/`): each turn it puts the lessons in the plan
prompt and logs the same `lessons` event.

## Keep or revert (`napoleon.lessons.scores`)

`scores.jsonl` holds one line per game: version, run id and file, scenario, final turn and
score, and the score at the fixed turns. `judge` compares a version's mean score at a turn
with its parent's (a rollback: with the version it undid). It says:

- `undecided` until both sides have `--min-games` (default 3) games that reached the turn;
- `revert` when the mean is lower by more than one standard error of the difference;
- `keep` otherwise.

One standard error is a loose bar on purpose: with a handful of games a strict test never
fires, and a wrongly reverted lesson costs little. `status` prints n, mean and SD next to
every verdict, and lists every game, so the noise is in plain view. Rollbacks are a manual
call (`napoleon lessons rollback`); nothing reverts automatically. Fake-game and live scores
are not comparable, so only games on one backend (read from the run header) enter a mean: by
default the backend of the latest logged game, or choose with `--backend fake|civ6`
(`--backend all` pools them, which you rarely want). `--scenario` narrows further; compare
games on the same scenario.

## Export (`napoleon.lessons.export`)

One raw record per turn: the turn-start snapshot, the plan (every order of the turn with its
reasoning and whether the game took it), the lessons text shown at the turn's first decision
(`lessons`, when the run logged it), and the outcome (score now, `--horizon` turns later,
the gain, the final score and how the game ended), plus the run id and library version.
Formats:

- `raw`: the record itself.
- `sft`: chat messages, paired so the reply answers the prompt. A turn played by the turnplan
  agent is one example: its plan prompt (with the lessons shown) and its plan (goal and
  orders) as the reply. For other agents the prompt asks for one action, so an example pairs
  the prompt for a step's own snapshot with that step's action. Run files store a full
  snapshot only on a turn's first step, so later steps are not exported.
- `kto`: the same prompt and reply, labelled desirable when the turn's gain is above the
  median gain of the turns in the same 25-turn bucket of the export. Score gain rises with
  game phase, so a single median would mostly separate early turns from late ones. The label
  is experimental: the gain belongs to the whole turn, not one action, and a small bucket's
  median is noisy. Two plans from the same state are rare in real games, so unpaired labels
  (KTO-style) fit better than DPO pairs.

## Tests

`tests/test_lessons.py` runs the whole loop on fake-game runs with a stub LLM: digest,
review, versioning and rollback, retrieval, the wrapped agent's prompt and header, the
score log and verdicts, the three export formats, and the CLI end to end. Improvement is
claimed only from live games.
