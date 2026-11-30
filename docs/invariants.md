# Invariants, checks and counterexamples

Issue #41. Every invariant below is checked by a test in `tests/test_formal.py` or
`tests/test_properties_*.py`. Methods:

- **proof**: z3 proves a statement about an arithmetic *model* of the Python function. The
  model is written next to the proof, and a bounded concrete test checks that the model agrees
  with the real function.
- **exhaustive**: every input of a stated finite domain is tried. Nothing is claimed beyond it.
- **property**: Hypothesis generates inputs. The default profile runs 20 examples (derandomized,
  so CI is stable); `HYPOTHESIS_PROFILE=deep` runs 400 random ones per test. Evidence, not proof.
- **example-only**: fixed cases.

CrossHair was not used: z3 plus bounded exhaustive checks covered the pure code.

## Counterexamples found

| # | Where | Counterexample | Result |
|---|---|---|---|
| 1 | `CivEnv.step` | `step(None)` (also a list, int, float, bytes) raised `AttributeError` building the error message, so an agent returning a non-object crashed the run. | Fixed in `env.py`: anything that is not a model, dict or str comes back as `ok=False, "malformed action"`. Test `test_regression_env_non_dict_non_str_actions_are_rejected_not_raised`. |
| 2 | `sites.site_value` | `centre=plains_hills`, ring all `grassland_hills` gives **6.0**, not the documented max 4. civ6 `_hills` names are worth 3 per tile. | The [0, 4] claim is true (proved) for non-hills terrain and false with hills; the range is [0, 6]. Docstring corrected. `rl/features.py` divided by `MAX_VALUE` and could emit 1.5 for civ6 hills; it now clamps to 1.0 (fake-game features, and so the shipped checkpoints, are unchanged). Tests in `test_formal.py`. |
| 3 | `ReflectionMemory.load`, `fewshot.load_demos`, `finetune.dagger._read_examples` / log count | A text containing U+0085, U+2028, U+2029, `\x0b`, `\x0c`, `\x1c-\x1e`. JSON does not escape these and `str.splitlines()` splits on them, so a reflection, demo or DAgger example with one corrupted its JSONL file (`ValidationError` on load). Found by the deep profile (`texts=['\x85']`). | Fixed: the readers split on `"\n"` only. Test `test_regression_jsonl_readers_survive_unicode_line_separators`. `recording.iter_records` iterates the file object, which splits only on `\n`, and was already correct. |
| 4 | `GreedyAgent` | Games differed under different `PYTHONHASHSEED` (set-order tie-breaks). | Already fixed on main by PR #43. `test_properties_determinism.py` covers it, plus random, rl (ppo, q). |
| 5 | `civ6.translate._legal` | The scripted civ6 backend lists `end_turn` as legal even while a blocker stands, so "every legal action is accepted" is false for civ6: the env rejects it cleanly (`turn is blocked`) and the game is unchanged. | **Not changed.** It is a design choice (the backend lists end_turn so a blocker the actions cannot clear is reported by the game), and changing it could leave an agent with no usable action. The property is stated for the fake game; for civ6 it is stated as "accepted, or end_turn refused with state unchanged". Worth a decision from the maintainer. |
| 6 | `harness.save_harness` | Writes `prompt_evolution/gen-NNN.md` twice (a duplicate line). Harmless, left alone. | Noted only. |
| 7 | `finetune.window_reward` / `rl.train.play` | `window_reward([])` and `gain_ref=0` divide by zero; `play(max_steps=0)` indexes an empty list. No caller reaches them (`split_windows` never yields an empty window). | Treated as preconditions, tests use non-empty windows and positive `gain_ref`. |

## Core contract

| Invariant | Enforced in | Method | Result |
|---|---|---|---|
| A rejected or malformed action leaves the snapshot hash unchanged; accepted implies it was legal | `env.py` | property (junk JSON, shaped dicts, JSON strings, mutated legal actions) | holds after fix 1 |
| Every action in `legal_actions` is accepted; `end_turn` is legal iff no non-`other` blocker | `fake/game.py`, `env.py` | property (each legal action tried on a replayed copy of the state) | holds (fake game) |
| Same scenario and seed gives the same game; `observe` is pure; `reset` restores the start | `fake/game.py` | property in-process; cross-process under `PYTHONHASHSEED` 1, 2, 3 for random, greedy, rl | holds |
| Snapshot consistency: units and cities on revealed tiles, owners in {0,1,2}, unique ids, blocker `ref_id`s exist, `done` equals (turn over the limit or all techs), `legal_actions == ()` iff done | `fake/game.py` | property | holds |
| Legal actions refer to real units, cities, tiles (moves are distance 1), available techs and civics | `fake/game.py` | property | holds |
| A random legal policy ends the game within `turns * 400` steps; after the end every step is rejected with `done` | `fake/game.py`, `env.py` | property | holds |
| A recorded run reloads and replays to identical snapshot hashes, results and final snapshot; cut-off files load | `recording.py`, `runner.py` | property | holds |

## Formal checks (`tests/test_formal.py`)

| Invariant | Method | Domain / model |
|---|---|---|
| Hex distance is a metric (non-negative, identity, symmetry, triangle) | proof (z3) over the model d = (abs dq + abs dr + abs(dq+dr))/2 on unbounded integers, plus exhaustive agreement with `hexgrid.distance` and the metric laws on a 5x5 patch | model equals the code on a 9x9 grid of pairs |
| Neighbours are exactly the tiles at distance 1 | proof (the six direction vectors are exactly the integer solutions of d = 1) plus exhaustive over all tiles with abs q, abs r <= 12 | |
| `within(c, r)` is the ball, no duplicates, size 1+3r(r+1) | exhaustive, r in 0..6, three centres | |
| axial -> odd-r offset -> axial and back is the identity | proof (z3, `%` and exact halving for floor division) plus exhaustive abs x, abs y <= 12 against the Python code, including negative rows | |
| Odd-r neighbours are at axial distance 1 and number 6 | exhaustive abs x, abs y <= 12 | ties civ6 layout to the axial grid |
| `tile_value` in [0, 3]; non-hills values in [0, 2] | exhaustive over every terrain name | |
| `site_value` in [0, 4] without hills | proof (z3 reals: c + sum(v_i)/6 over v in [0,2]) plus exhaustive over every centre/ring value combination | |
| `site_value` max is 6 with hills (counterexample 2) | exhaustive | |

## Per-module table

| Module | Invariants | Method | Left unverified |
|---|---|---|---|
| `schema` | actions parse from dict/JSON or raise `ValidationError` only; models frozen, extra fields forbidden; Coord hash/eq | property (via env and parse tests), example | JSON-schema export |
| `env` | see core contract | property | none |
| `fake/game` | see core contract | property, exhaustive none | combat balance and barbarian behaviour (only contract-level checks) |
| `hexgrid`, `civ6/coords` | see formal checks | proof + exhaustive | the odd-r assumption about the real game (needs `civ6-check` live) |
| `sites` | see formal checks | proof + exhaustive | |
| `agents/greedy`, `random`, `rl` | choose only legal actions; deterministic across hash seeds; shipped ppo/q checkpoints only choose legal actions | property, subprocess test | quality of play |
| `agents/direct, react, voyager, continual` | for garbage replies (text, junk JSON, fenced, think-wrapped, truncated, nested) the returned action is legal or rejected without a state change, and nothing escapes | property with `ScriptedClient` | real model behaviour |
| `agents/prompting`, `llm.extract_json/clean_reply` | `parse_reply` never raises; `action is None` iff `error`; wrapped valid actions are recovered; think tags removed; turn log shows this turn's actions, clears on a new turn, caps at its limit; no-cot removes the reasoning field | property | |
| `agents/factory`, `cli` option plumbing | stance, cot, shots reach each agent's `config()`; `None` means default; unknown stance or agent raises `ValueError`; unknown options ignored | property | CLI argument parsing itself (argparse) beyond `_agent_options`, example-only in existing tests |
| `stance` | `none` adds nothing; others append their text exactly | property | |
| `skills` (DSL, library) | interpreter emits only legal actions, never repeats an action in a run, respects `max_steps`; `parse_skill` raises only `SkillError`; `bind_args` coerces or rejects; conditions are total and `not`/`all`/`any` behave; retrieval bounded, deterministic, persisted | property; `verify_skill` never raises, `ok` implies it fired, never-firing or bad-args skills are rejected (examples) | verify's score heuristic |
| `harness` | after any sequence of junk edits: caps held (prompt, skills, subagents, memory), tools within the whitelist, `max_turns` in 1..10, importance 1..5, effectiveness in [0,1], ids unique, JSON round trip | property | |
| `refiner` | schedule never fires before warm-up; stats and stall flags in bounds; rollback is never triggered on short windows, identical windows or improvements; garbage replies keep the harness within limits and never mutate the input; sub-agent tools and turns clamped | property + example | LLM quality of edits |
| `fewshot` | never picks a demo from the seed being played; at most k, distinct, deterministic; message roles alternate | property | |
| `agents/reflexion` | memory round-trips in order; lessons text lists every game; digest bounded | property | reflection quality |
| `usage` | `Usage` addition is a commutative monoid; totals ignore `None`; cost is non-negative, linear, zero for local models | property | |
| `llm` client | `_parse` returns a response or `LLMError`, never another exception; content beats reasoning unless blank (PR 28); usage falls back to estimates | property against the parser, scripted client | the HTTP transport (`urlopen`), timeouts and retries: network code, covered only by the local stub server in existing tests |
| `metrics`, `recording` | illegal rate in [0, 1]; failed <= steps; turn axes aligned and sorted; techs never decrease; median trajectory lies between runs; recovery turn means at-or-above from then on; JSONL round trip incl. junk raw actions | property | |
| `replay`, compare page | JSON serialisable; frames sorted and unique; cost series non-decreasing; HTML embeds no raw `</script` | property | the pages' JavaScript |
| `sweep` | seed ranges expand inclusively; cell stems are injective per agent; summary mean lies between min and max, rates in [0, 1], recovery fields consistent; CSV row counts; empty or foreign run files are skipped | property | parallel scheduling (existing example test) |
| `finetune/data` | `window_reward` in [0, 1] and its parts in [0, 1]; windows partition the moves; relabel covers every move of a bad window and only accepted ones of a good window; chat records are system/user/assistant with the target action | property | mlx training and `MLXClient` (needs Apple silicon); `resolve_adapter` property (PR 33) |
| `rl/policy`, `features` | segment softmax sums to 1 per segment and is finite for logits up to 700 in size; feature rows equal the legal action count; features finite and in [-1, 1]; policy over legal rows only; old feature-version checkpoints refused | property | training convergence |
| `rl/train` | GAE with lambda 1 equals the discounted return, with lambda 0 the TD error; episode arrays aligned, log-probs non-positive | property | PPO/Q update correctness beyond the existing finite-difference test |
| `civ6/names`, `source` | tech/civic names round trip; every `REFUSALS` prefix is an error even after whitespace (PR 19); `unit_index` is the low 16 bits | property | |
| `civ6/translate`, `backend` | the scripted backend honours the env contract (see counterexample 5); foreign unit ids are injective | property | real civ6-mcp output shapes; `LiveSource` and the live game cannot be formally verified here, only covered through `ScriptedSource` |
| `civ6/check` | report counts add up; exit code is 1 iff a check failed; coordinate pairs can tell odd-r from even-r; layouts agree on one row | property + exhaustive | the six live checks themselves need a running game |

## Regression properties (named after the PR)

`test_regression_pr26_*` (header-only run files skipped), `pr28_*` (answer left in `reasoning`),
`pr29_pr38_*` (stance, cot, shots reach config), `pr29_*` (no-cot prompts), `pr32_*` (turn log),
`pr33_*` (nested DAgger adapter path), `pr36_*` (greedy never settles the bad-opening desert, 400
seeds; site value with hills), `pr30_*` (old feature-version checkpoints refused), plus
`civ6_refusal_prefixes` (PR 19), ReAct null tool arguments (commit b9cc9d2), and the env
non-object action regression.

## Running

`pytest -q` runs everything in about 45 s. `HYPOTHESIS_PROFILE=deep pytest -q tests/test_properties_*.py`
runs 400 random examples per property (a few minutes).
