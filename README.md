# Napoleon

An open testbed for one question: what does an agent's architecture buy you on a long-horizon 4X strategy game?

Napoleon wraps Civilization VI (through [civ6-mcp](https://github.com/lmwilki/civ6-mcp)) in a thin `reset` / `observe` / `step` interface and pits the same lineup of players against it: a stateless direct policy, then ReAct, Reflexion, and a Voyager-style agent with a growing skill library. Every game is recorded step by step with the agent's reasoning, and scored on victory progress, score over turns, and recovery from bad openings.

Status: early. Everything runs on a small deterministic fake game. The civ6-mcp backend is written and tested against a scripted stand-in, and waits on its first session with the game open ([setup and checks](docs/civ6-live-setup.md)).

## Layout

- `napoleon.schema`: the turn snapshot and the twelve typed actions (move, unit command, production, research, civic, improve tile, remove feature, set policy, set government, trade route, purchase, end turn), versioned. This is the contract every backend emits.
- `napoleon.env.CivEnv`: `reset(scenario, seed)`, `observe()`, `step(action)` over any `GameBackend`. Illegal or malformed actions come back as errors and never change the game.
- `napoleon.fake.FakeCivGame`: a fogged hex map with features, resources and improvements, settlers, warriors, builders (improve a tile or chop a feature for production), cities, production, tech and civic trees, governments with policy slots, districts (campus, commercial hub, industrial zone: placed on an owned tile for an adjacency yield, and they unlock the library, market and workshop), traders and trade routes (unlocked by currency; routes pay the origin city gold, food and production), turn blockers, barbarians, simple combat and an expanding rival. Scenarios: `default`, `bad_opening` and `skirmish` (combat-heavy, see [docs/rl.md](docs/rl.md#the-skirmish-scenario)), plus the opt-in `snowball` (a rival that expands four times as fast; it is in no default list, name it with `--scenario snowball`). `--setup civbench` is an opt-in CivBench-scale game (Standard-size single continent, 7 rivals, 330 turns, Quick pacing) with a throughput benchmark ([details](docs/fake-civbench.md)).
- `napoleon.recording`: JSONL run files with every step, the agent's reasoning, and a full snapshot per turn.
- `napoleon.metrics`: score, cities, population and techs over turns, illegal-action rate, and recovery from a bad opening, and behaviour metrics from CivBench: RAG@K, the share of diary intents carried out within K turns (`napoleon.followthrough`), and a board-check rate in the spirit of CivBench's PMR (`napoleon.rivalcheck`).
- `napoleon.agents`: `random` and `greedy` sanity agents (greedy plays wide: about six cities, builders on every city, policy slots filled, research leaned toward a victory goal, science by default), and the LLM agents. `direct` is a stateless policy: one snapshot in, one JSON action out. `react` first looks things up with read-only tools (`inspect_tile`, `inspect_unit`, `inspect_city`, `list_options`, `find_city_sites`, `threats`), up to a bounded number of lookups, then commits one action, and keeps a short log of its own recent actions. Its whole thought and lookup trace is stored as the step's reasoning. `reflexion` wraps either one (`--base direct|react`): after each game the model reads the run's metrics and a digest of its trajectory, writes a short reflection, and appends it to a JSONL memory file (`runs/memory/reflexion.jsonl`, or `--memory`). The latest few reflections go into the system prompt of every later game, in the same process or a later one. The reflection call's cost is recorded in the run's footer and counted in its metrics. `voyager` keeps a growing skill library: the model can play a primitive action, call a stored skill, or define a new one. A skill is data in a small DSL over the typed actions, never code (`napoleon.skills`): ordered rules that each match a legal action, with parameters, conditions and a few ways to choose among moves. New skills are played in fake-game rollouts and stored only if they pass, retrieved by description, and once running they take their following steps without a model call. The library is a JSON file (`runs/skills/library.json`, or `--skills`), so it carries across games.
- `continual` (`napoleon.harness`, `napoleon.refiner`, `napoleon.agents.continual`): the Continual Harness. The agent's strategy prompt, skills, memory and sub-agents are edited by the same model on a schedule while the game runs, with size caps, skill verification, a tool whitelist and rollback ([details](docs/continual-harness.md)).
- `mastaba` (`napoleon.agents.mastaba`): modeled on the Mastaba agent of CivRealm (Qi et al., ICLR 2024). An advisor call every `--advisor-every` turns (5) reads a compact empire summary and writes a plan: victory goal, city count, expand/build/defend priorities, research, civic and build targets. Workers, one per city and one per unit group (settlers, builders, military, traders), pick from each entity's legal actions with greedy's pick as the default, all in one call per turn (`--no-batch`: one per worker). Greedy drives every step and a worker's pick replaces greedy's only where the worker changed it, so anything unanswered, unusable or no longer legal is played by greedy. `--turn-tokens` caps a turn's tokens, and each turn's LLM use is a `mastaba_turn` event in the run file.
- `turnplan` (`napoleon.agents.turnplan`): turn-level planning, after John Ho's [Clairo](https://github.com/jho925/clairo) (#98). One LLM call a turn writes a goal and ordered orders for the whole turn. The executor plays them in order against the current snapshot, and puts back to the model only an order that is not legal when its turn comes (repair it or drop it); the turn then ends, and if blockers hold it open that is repaired too. After `--max-repairs` repairs in a turn (10), greedy clears the remaining blockers. Each turn's plan, each repair, and the turn's totals (LLM calls, tokens, illegal, repaired and dropped orders) are `turn_plan`, `plan_repair` and `turn_plan_turn` events in the run file. Tested for correctness with stub models only; its strength has not been measured.
- `napoleon.fewshot` and the prompting conditions: `--shots K` gives any LLM agent K worked examples (a compact situation summary, then the action JSON with a short reason) before each prompt, `--cot/--no-cot` turns the reasoning field on or off, and both are recorded in the run header so `sweep` and `report` split results by them. Examples come from greedy play on fake-game seeds 1000 and up (or a file made by `napoleon demos`), are chosen by similarity to the current situation, and never come from the seed being played. `--stance aggressive|science|expansion` adds a short stated strategy to the prompt (for `continual`, to its starting strategy), and `sweep --stances` compares them. `--diary` (direct, voyager) has the agent write a five-field entry after each turn, as in CivBench, with the last `--diary-window` entries in every prompt, and `sweep --diaries off on` compares it. `--board-check` tells the agent it may add a `board_check` to any reply, and `--rival-check N` also asks for one every N turns; reports count checks requested, done and right, and the board-check rate ([details](docs/prompting-conditions.md)).
- `napoleon.rl` and the `rl` agent: policies trained on the fake game in numpy only (`pip install -e '.[rl]'`). A softmax over the legal actions scores hand features of each (snapshot, action) pair, so masking is free. `napoleon train --agent ppo` (PPO) or `--agent q` (linear Q-learning) writes a checkpoint and a learning-curve CSV, and `--agent rl --checkpoint models/ppo.npz` plays it in `run` and `sweep` ([details](docs/rl.md)).
- `napoleon.finetune`: LoRA-tune a small local model with MLX (`pip install -e '.[mlx]'`, Apple silicon). `napoleon finetune sft` clones a teacher (greedy, or a stronger model for relabeling) from fake-game states, `dagger` rolls the student out, scores windows with a process reward, relabels the bad ones and soft-trains again, reset-free, and `eval` compares base and tuned students. The adapter is served with `mlx_lm.server` and used by any agent through `--base-url` ([details](docs/finetune.md)).
- `napoleon.llm`: a one-method `LLMClient` protocol, an OpenAI-compatible HTTP client (Ollama, LM Studio, vLLM, llama.cpp, hosted Qwen), and a scripted client for tests. Agents ask for JSON and parse it leniently rather than rely on native tool calling.
- `napoleon.skills`: the skill DSL, its safe interpreter, the JSON skill library with TF-IDF retrieval, and fake-game verification.
- `napoleon.runner`: `run_game` for one game and `run_episodes` for several in a row with the same agent object, so whatever the agent keeps carries over.
- `napoleon.sweep`: runs an agents x scenarios x seeds matrix on the fake game (optionally in parallel threads, resumable) and aggregates run files into `summary.csv`, `runs.csv` and `summary.md`: score, size, illegal-action rate, steps, model calls, tokens and cost, and recovery from the bad opening against the same agent's normal games.
- `napoleon.usage`: token and cost accounting. Each step in a run file carries its usage, and metrics sum it.
- `napoleon.replay`: compact replay JSON and a self-contained HTML page per run: hex map with units and cities, click a step to see the map after it, per-step reasoning with model usage and cost, and a chart of score (with the rival), cities, population, techs, cost and calls ([format](docs/replay-format.md)). `napoleon compare` overlays several runs on one page.
- `napoleon.civ6`: `Civ6Backend` over civ6-mcp's game state, a live connection, and a scripted stand-in for tests.
- `napoleon.sprt`, `napoleon.probes`, `napoleon.match`, `napoleon.gate`: the behaviour gate. A probe is an agent plus flags, and its fingerprint hashes everything it sends and does on four fixed fake games (LLM agents talk to a deterministic stand-in model). `sprt/fingerprints.json` locks them. Any pull request that moves a fingerprint needs a statistical win-rate test: `napoleon sprt` plays the new and the base behaviour on the same games, scores each game a win, draw or loss by final score, and runs a sequential probability ratio test until it decides. CI's `napoleon gate` checks the reports ([details](docs/sprt.md)).

## Try it

```
napoleon run --agent greedy --turns 100
napoleon run --agent random --scenario bad_opening --seed 3
napoleon run --agent greedy --scenario skirmish --turns 30
napoleon metrics runs/fake-greedy-default-0.jsonl
napoleon replay runs/fake-greedy-default-0.jsonl   # writes .replay.json and .replay.html
napoleon compare runs/a.jsonl runs/b.jsonl --html compare.html
napoleon run --agent direct --turns 20             # Ollama on localhost, model qwen3:8b
napoleon run --agent direct --model qwen2.5:7b-instruct --base-url http://localhost:1234/v1
napoleon run --agent react --turns 20              # same flags as direct
napoleon run --agent reflexion --base react --episodes 3 --turns 30   # 3 games, learning between them
napoleon run --agent voyager --episodes 3 --turns 30 --skills runs/skills/a.json --clear-skills
napoleon run --agent reflexion --episodes 3 --vary-seed --clear-memory --memory runs/memory/a.jsonl
napoleon run --agent continual --turns 30          # harness in runs/<run>.harness/
napoleon run --agent continual --bootstrap-from runs/x.harness   # frozen; add --bootstrap-update to keep refining
napoleon run --agent mastaba --turns 100 --no-think   # advisor every 5 turns, workers batched
napoleon run --backend civ6 --attach --agent mastaba --no-think   # the same on live Civ VI
napoleon run --agent turnplan --turns 100 --no-think   # one plan call a turn, repairs only for illegal orders
napoleon run --agent direct --shots 3               # few-shot; add --no-cot to drop the reasoning field
napoleon sweep --agents direct --shots 0 3 --seeds 0-4   # zero-shot against 3-shot
napoleon sweep --agents direct --stances none aggressive --seeds 0-4   # does a stated strategy change play?
napoleon sweep --agents direct --scenarios snowball --rag-k 5 --seeds 0-4   # opt-in scenario; RAG@5 in the summary
napoleon sweep --agents direct --diaries off on --turn-log --seeds 0-4   # does a per-turn diary help?
napoleon sweep --agents direct --rival-checks 0 5 --turn-log --scenarios snowball --seeds 0-4
napoleon sweep --agents direct --diaries on --board-checks on --rag-k 5 --seeds 0-4   # RAG@5 and unprompted board checks
napoleon metrics runs/x.jsonl --rag-k 20            # RAG@20 for one run
napoleon train --agent ppo --episodes 2500 --turns 50 --out models/ppo.npz   # a few minutes, numpy only
napoleon run --agent rl --checkpoint models/ppo.npz --turns 50
napoleon finetune sft --out adapters/sft --seeds 2000-2005 --turns 30 --iters 150   # MLX LoRA
napoleon sweep --agents random greedy direct react --seeds 0-4 --turns 50 --workers 4 --out runs/sweep
napoleon report runs/sweep                          # re-aggregate existing run files
napoleon run --backend civ6-scripted --turns 15
napoleon run --backend civ6 --save default=napoleon_default   # needs Civ VI open
napoleon fingerprint --check                        # did any agent's behaviour change?
napoleon sprt --new greedy --base greedy --base-ref origin/main --kind non-regression
```

LLM agents talk to any OpenAI-compatible endpoint. Defaults are Ollama at
`http://localhost:11434/v1` and `qwen3:8b`; override with `--model` and `--base-url`, or the
`NAPOLEON_LLM_MODEL` and `NAPOLEON_LLM_BASE_URL` environment variables. If the endpoint needs a
key, put it in `NAPOLEON_LLM_API_KEY` (or name another variable with `--api-key-env`). Hosted
models cost money: pass `--price-in` and `--price-out` (USD per million tokens) to have cost
tracked; local models report tokens at zero cost. `--no-think` turns off Qwen3 thinking: it sends `reasoning_effort: "none"` (what Ollama honors) and appends `/no_think`. If a reply has no content but a reasoning field, the agent parses the action out of that.
Ollama's default context window is 4096 tokens, which truncates the prompt from the front once a game has many units and legal actions; start the server with a larger one (for example `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`). Unusable output is retried (`--max-retries`, default 2), then sent to the game as a malformed
action, which counts in the illegal-action rate.

## CivBench metrics

Beside the score, `napoleon metrics`, `report` and `sweep` give three behaviour metrics from
[CivBench](https://arxiv.org/abs/2609.02459), with the formulas below.

- **RAG@K** (reflection-action gap) `= (Y + 0.5 P) / commitments`, K = 10 turns by default (`--rag-k`). A commitment is a diary `intent`: a typed plan with a target (unit, city or research item). Y was carried out within K turns, P was partly carried out (the same action type went to another target), the rest was not. CivBench labels commitments with an LLM rubric. We label them with a rule over the typed intents, so RAG here is exact and repeatable, and we leave out intents whose window outlasts the game (the paper does not say how to treat those).
- **PMR** (proactive monitoring rate) `= board checks / (decisions that are not end_turn + board checks)`. CivBench counts monitoring tool calls such as `get_victory_progress`; the fake game pushes the whole snapshot, so ours counts a self-reported `board_check` field in a reply. It is an analogue, not comparable to CivBench's number. In CivBench 8 of 20 detectable defeats never checked for the rival's victory.
- **Victory checks**: `victory_check_count`, `victory_check_freq = checks / turns_played`, and `queried_last_20`, true when a check came in the last 20 turns played (Table 2's missed warning).

CivBench's numbers, for reference only (the PMR is not comparable): RAG@10 Opus 4.6 48.2%, GPT-5.4 63.2%, Gemini 3.1 Pro 65.8% (pooled RAG@5 / @10 / @20: 40.8% / 57.7% / 63.4%); PMR 0.96% to 2.13%; 3.7 to 10.0 victory checks per game. Details and caveats are in [docs/prompting-conditions.md](docs/prompting-conditions.md#civbench-metrics).

## Related work

[CivBench](https://arxiv.org/abs/2609.02459) (Wilkinson; [blog](https://www.lwilko.com/blog/i-gave-an-ai-a-civilization), [code](https://github.com/lmwilki/civ6-mcp), [leaderboard](https://civ6-mcp.lwilko.com)) evaluates frontier models on full 330-turn live Civ VI games through civ6-mcp, the same bridge as Napoleon's live backend. Its three scenarios each isolate a blind spot (Ground Control, Snowflake, Cry Havoc). Its findings motivate several conditions here: the per-turn diary (`--diary`) and plan follow-through.

Napoleon is complementary. It uses cheap local models instead of frontier APIs, has RL and fine-tuned baselines, and runs controlled ablations on a fast deterministic simulator, plus checks against the live game. The agents also perceive the game differently. civ6-mcp agents pull state tool by tool, so whatever they don't look up they don't see; CivBench calls this the *sensorium effect*. Napoleon pushes the full snapshot to the agent every step. For live sessions comparable with CivBench's leaderboard, Napoleon plays its three starts: Ground Control, Snowflake and Cry Havoc ([setup](docs/civ6-live-setup.md#comparable-runs-civbenchs-scenarios)).

## Development

```
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy
pytest
```
