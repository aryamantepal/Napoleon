# Prompting conditions: zero-shot vs few-shot, with and without reasoning

Every LLM agent (`direct`, `react`, `reflexion`, `voyager`, `continual`) takes three options:

- `--shots K` (default 0): K demonstrations before the real prompt.
- `--cot` / `--no-cot` (default `--cot`): `--cot` asks for a short reasoning field before the action, as the agents always did. `--no-cot` asks for the action alone. It is unrelated to `--no-think`, which only appends Qwen3's `/no_think` switch.
- `--demos FILE`: a curated demonstration file instead of the built-in one.

The condition (`shots`, `cot`, `demos`, `demo_pool`) is stored in the run header's `config`. `napoleon sweep --shots 0 3` runs both, writing `<scenario>-seed<N>-shots3.jsonl` for the few-shot cells (zero-shot file names are unchanged, so old sweeps still resume). Non-LLM agents run once. `sweep` and `report` group by agent, shots, cot and scenario, and `runs.csv` and `summary.csv` have `shots` and `cot` columns.

## Strategy stances

`--stance {none,aggressive,science,expansion}` (default `none`) adds a short stated strategy to the prompt, to measure whether telling the model what to aim for changes how it plays. The texts live in `napoleon.stance` and only mention what the fake game supports: warriors fighting barbarians by moving onto them, settlers and new cities, research, and the production items.

`direct`, `react` and `voyager` append a `# Stance` section to the system prompt; `reflexion` passes the option to its base agent. `continual` instead starts its editable strategy prompt from the default text plus the stance, so the refiner may later rewrite it. The stance is stored in the run header's `config` (runs without one read as `none`). `napoleon sweep --stances none aggressive` runs both for LLM agents, writing `<scenario>-seed<N>-stance-aggressive.jsonl` for the non-default cells, and `sweep` and `report` split results by it, with a `stance` column in `runs.csv`, `summary.csv` and `summary.md`.

## A per-turn diary

> The `--diary`, `--rival-check` and `--board-check` agent flags (and the sweep axes that compare them) are not on `main` yet: they are a separate draft PR that waits for real-model ablation SPRTs. The metrics, the report columns and the `snowball` scenario described here are on `main` and read any run file that carries the events.

`--diary` (direct and voyager) gives a stateless agent an external memory, after CivBench
(Wilkinson, [arXiv:2609.02459](https://arxiv.org/abs/2609.02459)). There, without a per-turn
on-disk diary only 21% of games reached an ending. After each turn ends, the agent's next
decision first asks the model for one entry about that turn, with CivBench's five fields:

- **tactical**: what happened, with specific units, tiles and outcomes
- **strategic**: standings against rivals, with yields, city count and how viable the path to a victory is, in numbers
- **tooling**: tool or action issues observed, or "No issues"
- **planning**: concrete actions for the next 5 to 10 turns, with turn estimates
- **hypothesis**: specific predictions, such as attack timing, milestone turns and the biggest risks

These are the meanings in CivBench's `AGENTS.md`, as the task brief gave them to us. We did not read the repository itself.

An entry may also list up to three typed `intents`: an action type, a target (a unit or city
id, a tile, or a tech, civic or item name) and the turn it commits to. `napoleon report` checks
them against what the agent then did.

The last K entries (`--diary-window K`, default 5) go into every later prompt under `# Diary`.
Each field is cut to 300 characters, so the section stays small. The entry costs one model call
per turn, counted on the step that made it. Entries are recorded as agent events in the run
file, so `napoleon replay` shows them. A reply with no usable entry is recorded as an error and
skipped, and the turn still plays. The last turn of a game gets no entry, because nothing would
read it.

The condition is stored in the run header (`diary`, `diary_window`). `napoleon sweep
--diaries off on` runs both, writing `<scenario>-seed<N>-diary.jsonl` for the diary cells, and
`sweep` and `report` split results by it with a `diary` column. It sits next to `--turn-log`:
the turn log shows the moves of the current turn, and the diary carries what the agent made of
earlier turns.

## CivBench metrics

CivBench (Wilkinson, [arXiv:2609.02459](https://arxiv.org/abs/2609.02459); code
[lmwilki/civ6-mcp](https://github.com/lmwilki/civ6-mcp)) reports three behaviour metrics beside
the score. Napoleon computes each of them, with the changes below that a fake game with pushed
snapshots and no LLM judge needs. `napoleon metrics`, `report` and `sweep` print them, pooled per
agent and condition in the sweep. Runs that did not record what a metric needs show `-`, never
zero.

| Metric | Formula | Paper's numbers |
| --- | --- | --- |
| RAG@K, the Reflection-Action Gap | `(Y + 0.5 P) / commitments`, K = 10 turns | RAG@10: Opus 4.6 48.2%, GPT-5.4 63.2%, Gemini 3.1 Pro 65.8%. Pooled RAG@5 / @10 / @20: 40.8% / 57.7% / 63.4% |
| PMR, the Proactive Monitoring Rate | `strategic monitoring calls / non-infrastructure calls` | 0.96% to 2.13% |
| Victory checks | `victory_check_count`, `victory_check_freq = checks / turns_played` | 3.7 to 10.0 per game |
| Missed warning (Table 2) | no check in the last 20 turns before the game ends | in 8 of 20 detectable defeats, the agent never checked |

### RAG@K: how much of the plan happens

A commitment is a concrete plan with a target: a unit, a city or a research item. In CivBench an
LLM rubric reads the planning reflection and labels each commitment executed (Y), partly executed
(P) or not executed within K turns. Napoleon labels them deterministically from the diary's typed
`intents`, the companion of the `planning` field: an action type, a target (a unit or city id, a
tile, or a tech, civic or item name) and a turn. No free text is read and no model judges.

An intent stated in the entry for turn `t` is:

- **Y, fulfilled**, when an accepted action of the same type on the same target is taken in turns `t+1` to `t+K`. Same target means the unit id (or a move's destination tile), the city id or item name for production, and the tech or civic name. A `unit_command` intent that names a command needs that command.
- **P, partial**, when the window passes unmatched but an action of its type went to another target meanwhile (a different tech researched, a different unit moved).
- **Not executed**, when the window passes with no action of its type.

`RAG@K = (Y + 0.5 P) / (Y + P + not executed)`. A rejected action fulfils nothing.

Two choices are ours, since the paper does not define them. First, an intent whose window outlasts
the game is **censored** and left out of the denominator: there was no time to judge it. Second,
every statement is its own commitment. An agent that restates a plan every turn is judged on each
restatement, and one action fulfils all the open restatements. Merging restatements into one open
intent would let a longer window lower the score, so RAG@K would not grow with K. With the
game over, `0 <= RAG <= 1`, `RAG >= fulfilled / judged`, and RAG@K never falls as K grows. Near
the game's end a larger K censors more intents, which can lower the mean (the tests state this
precisely).

K is one knob: `--rag-k K` on `metrics`, `report` and `sweep` (default 10; `--followthrough-window`
is the old name for it on `metrics` and `report`). `--rag-k 5` and `--rag-k 20` give the other two
values the paper reports. The summary names K (`rag_k`, and the `RAG@K` column of `summary.md`),
and keeps `stated` (the intents RAG is over), `followthrough` (the share fulfilled outright) and
`followthrough_delay` (median turns to fulfil) columns beside `rag_at_k`.

### PMR: how much the agent watches the rivals

CivBench divides the calls to strategic monitoring tools (`get_victory_progress`,
`get_diplomacy`) by all calls except infrastructure ones such as `end_turn`. Napoleon pushes the
whole snapshot, so the monitoring call is a filled-in `board_check` in the agent's reply (see
[Board checks](#board-checks)). We define

`PMR = board checks / (decisions that are not end_turn + board checks)`

where a decision is any step whose action is not `end_turn`, accepted or rejected, and the checks
are counted among the calls, as CivBench counts its monitoring calls among its tool calls. A
`board_check` can be given on any turn, asked for or not, and each one given counts.

**Not CivBench's PMR.** CivBench's PMR counts monitoring tool calls (`get_victory_progress`,
`get_diplomacy`) that the agent made on its own. Ours counts a `board_check` field the agent
reports in its reply, so it is a self-reported analogue and its values are not comparable to
CivBench's 0.96% to 2.13%. With `--board-check` the agent is told the field exists and never
reminded, so every check is its own initiative. With `--rival-check N` the prompt also demands a
check every N turns, so PMR (and the checks done column) then measures compliance with a
reminder, not initiative.

`victory_check_count` is the number of checks in a run, and `victory_check_freq` is
`checks / turns_played`, as in civ6-mcp's `evals/metrics.py`. `queried_last_20` is Table 2's
missed-warning flag turned around: true when at least one check came in the last 20 turns
played. It is not conditioned on a rival's victory being visible, which CivBench did by hand
over its losses. `report` and `sweep` pool PMR as the ratio of summed counts, show checks per
game, the frequency, and the share of runs with `queried_last_20`.

### How these differ from the paper

- Our commitments come from typed intents and are labelled by a rule, not by an LLM rubric. That makes RAG exact and repeatable, and it misses plans that are real but not expressible as one of the five intent types.
- Censored intents are excluded (above).
- PMR counts a self-reported `board_check` in one step's reply, not a monitoring tool call (the fake game has no victory tools), so it is an analogue of CivBench's PMR, not comparable to it.
- Our agents act on a small fake game, so the paper's numbers are a reference point and not a target.

## Rival checks

CivBench found that in 8 of 20 detectable defeats (losses where a rival's victory was visible in
advance), the agent never checked for it in the 20 turns before losing. Its agents did 4 to 10 of about 16
scheduled checks per game. Napoleon pushes the whole snapshot, so here a check is something the
agent must state.

Two options (direct and voyager) ask for one. `--board-check` tells the agent that its JSON reply
may carry a `board_check` on any turn. `--rival-check N` also adds a `# Board check` section to the
prompt every N turns until the agent answers it that turn, and accepts a check on any other turn
too. The answer is an optional field in the same JSON reply, so no extra model call is made:

```
"board_check": {"threat_level": "low" | "medium" | "high", "leader": "...", "note": "..."}
```

Each check given is recorded as an agent event, with `prompted` true when it answered a
reminder. It holds the leader the agent named, read from its words by fixed word lists (our civ,
leader, "you" or "I" against a contact's civ, "rival", "opponent"). It also holds the actual
leader on score among the players the agent has met, from the snapshot it saw. Before contact the
leader is unknown, and ties are not judged. `napoleon metrics` and the reports give checks
requested (reminder turns played), checks done (reminders answered), and accuracy (right leader
among checks that could be judged), then the PMR numbers above. `sweep --rival-checks 0 5`
compares intervals (stem suffix `-rivalcheck5`) and `sweep --board-checks off on` compares the
unprompted option (`-boardcheck`). On live Civ VI the same check maps to calling civ6-mcp's
victory-progress tool.

The `snowball` scenario gives the check something to find. It is the default start on its own
maps, but the rival founds a city every 5 turns instead of every 20, so an agent that ignores
it falls behind. The other scenarios are unchanged, byte for byte: the `engine` probe's
fingerprint did not move.

## Where demonstrations come from

By default the greedy agent is rolled out on the fake game on seeds 1000 to 1005 (both scenarios, 40 turns), and every step it took is a candidate, with end-of-turn steps thinned to one per game. Greedy's one-line reason is the demonstration's reasoning. `napoleon demos --out demos.jsonl` writes the same pool to a file, `napoleon demos --from runs/greedy.jsonl --out demos.jsonl` builds it from a finished fake-game run by replaying it (the replay must reproduce every recorded snapshot hash), and the file can be edited by hand.

## Why similarity and not a fixed set

The right action depends on the situation: an idle city, a settler on a founding site, a barbarian beside a city. Three fixed examples would mostly show unrelated situations and mostly cost tokens. So the K demonstrations are the pool entries most similar to the current snapshot, by Jaccard overlap of discrete features (blocker kinds, unit types, legal action types, whether a city can be founded, city count, enemy nearby). It is deterministic and needs no embedding model. Picks are diversified so the K examples have different action types where possible. The most similar example comes last, closest to the real prompt.

## Keeping demonstrations out of the evaluated game

`agent.reset(seed)` drops every demonstration recorded on that seed, so an agent never sees greedy's play on the game it is about to play. The default pool uses seeds 1000 and up, away from the 0 to a few evaluation seeds used in this repo.

## What a demonstration looks like

A user message with a compact summary (turn, score, cities, units, blockers, research, the legal actions by count, not the full list) followed by an assistant message with the JSON the agent should produce. The summary is shorter than the real prompt, which also lists tiles and every legal action, to keep K examples cheap. That is a deliberate mismatch: the examples teach what to choose, and the real prompt still carries the legal list.
