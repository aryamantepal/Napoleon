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

`--diary` (direct and voyager) gives a stateless agent an external memory, after CivBench
(Wilkinson, [arXiv:2609.02459](https://arxiv.org/abs/2609.02459)). There, without a per-turn
on-disk diary only 21% of games reached an ending. After each turn ends, the agent's next
decision first asks the model for one entry about that turn, with CivBench's five fields:

- **tactical**: what happened this turn and why
- **strategic**: how the game stands and the longer-term plan
- **tooling**: what it learned about the actions and how the game answers them
- **planning**: its next concrete moves
- **hypothesis**: a guess about the game it will test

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

## Plan follow-through

CivBench found that only about half of an agent's stated concrete next moves happened within
10 turns: 48% for Opus 4.6, 63% for GPT-5.4 and 66% for Gemini 3.1 Pro. Napoleon measures the
same knowing-doing gap from the diary's typed `intents`, so nothing is read out of free text
and no model judges anything.

An intent stated in the entry for turn `t` is **fulfilled** when an accepted action of the same
type on the same target is taken in turns `t+1` to `t+N`. The default N is 10, and
`--followthrough-window` on `report` and `metrics` changes it. Same target means the unit id
(or a move's destination tile), the city id or item name for production, and the tech or civic
name. A `unit_command` intent that names a command needs that command. An intent whose window
passes unmatched is **expired**, and **partial** if an action of its type went to another target
meanwhile. One whose window outlasts the game is **censored** and left out of the rate.
Restating an open intent does not count it twice.

`napoleon metrics RUN` prints the counts, the fulfilled share and the median delay.
`napoleon report` and `sweep` add `intents`, `followthrough` and `followthrough_delay` to
`summary.csv` and `runs.csv`, and a follow-through column to `summary.md`, pooled per agent and
condition. Runs without a diary show `-`, not zero.

## Rival checks

CivBench found that in 7 of 20 losses where a rival's victory was visible in advance, the agent
never checked for it in the 20 turns before losing. Its agents did 4 to 10 of about 16
scheduled checks per game. Napoleon pushes the whole snapshot, so here a check is something the
agent must state.

With `--rival-check N` (direct and voyager), every N turns the prompt gains a `# Board check`
section until the agent answers it that turn. The answer is an optional `board_check` field in
the same JSON reply, so no extra model call is made:

```
"board_check": {"threat_level": "low" | "medium" | "high", "leader": "...", "note": "..."}
```

Each check given is recorded as an agent event. It holds the leader the agent named, read from
its words by fixed word lists (our civ, leader, "you" or "I" against a contact's civ, "rival",
"opponent"). It also holds the actual leader on score among the players the agent has met, from
the snapshot it saw. Before contact the leader is unknown, and ties are not judged.
`napoleon metrics` and the reports give checks requested (check turns played), checks done,
and accuracy (right leader among checks that could be judged). `sweep --rival-checks 0 5`
compares intervals, with stem suffix `-rivalcheck5`. On live Civ VI the same reminder maps to
calling civ6-mcp's victory-progress tool.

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
