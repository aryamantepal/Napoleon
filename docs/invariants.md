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
| 5 | `civ6.translate._legal` | The civ6 backend listed `end_turn` as legal even while a blocker stood, so "every legal action is accepted" was false for civ6 (the env refused it cleanly). | **Fixed.** `end_turn` is now legal iff no blocker other than `other` stands, the same rule as the fake game. `other` blockers (pantheon, unknown kinds) have no matching action, so they never hide it. The scripted-backend property now asserts every legal action is accepted. |
| 6 | `harness.save_harness` | Writes `prompt_evolution/gen-NNN.md` twice (a duplicate line). Harmless, left alone. | Noted only. |
| 7 | `finetune.window_reward` / `rl.train.play` | `window_reward([])` and `gain_ref=0` divide by zero; `play(max_steps=0)` indexes an empty list. No caller reaches them (`split_windows` never yields an empty window). | Treated as preconditions, tests use non-empty windows and positive `gain_ref`. |
| 8 | `FakeCivGame._barbarian_phase` | Barbarian targets are taken once per phase. After one barbarian killed or captured a unit and moved onto its tile, the next one, adjacent to that tile, attacked it. The tile now held a barbarian, and a barbarian killed that way scored `KILL_POINTS` for the player. There were 17 such fights in 360 greedy and random games (seeds 0-59, every scenario, 30 turns), all on skirmish. Found by modelling `_attack`, whose precondition is that the sides differ. | **Fixed.** A barbarian only attacks a unit of another side, and `_attack` asserts it. Skirmish means on seeds 0-9 (as reported in #52) are unchanged. Test `test_regression_barbarians_never_fight_each_other`. |
| 9 | `FakeCivGame._complete` | A settler finished with no free tile took a population point, then kept its progress to retry next turn, and took another point on every retry: pop 4 went 3, 2, 1 with no settler made. Found by the production model, where a settler costs one population once. | **Fixed.** The population is paid when the settler appears. Test `test_regression_settler_without_room_costs_population_once`. |
| 10 | `FakeCivGame._open_tiles`, `_improvements_here`, `_place_district` | A district under construction did not hold its tile, so a builder's improvement or another city's district could take it. At completion `_place_district` silently moved the district to another open tile, or cleared production after `_end_turn` had deducted the full cost (losing production). In 120 greedy 100-turn games: 285 moved and 37 cleared, losing 2,030 production. | **Fixed.** Districts under construction hold their tile (other cities and builders cannot take it, and it cannot be chosen twice); if the chosen tile is unavailable at completion, the district waits and keeps its progress instead of moving or clearing production. Tests `test_district_under_construction_holds_its_tile`, `test_district_whose_tile_is_gone_waits_without_moving_or_losing_production`, `test_district_turn_refines_the_model`, and `test_regression_districts_never_move_or_lose_production`. |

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

## Engine: battle and rules (`tests/test_formal_engine.py`)

Every result is a score from the fake game, so its battle and rules engine gets proofs, not
only properties. Each transition is written once as a model over `If`/`And`/`Or`/`Not`, then
run two ways. z3 proves it keeps the invariants for every input its precondition allows. For
**refinement**, the same function runs on Python values against the real method on a real
game, with free inputs such as damage injected, and Hypothesis checks they agree field by field.

| Transition | Invariant | Method |
|---|---|---|
| `_damage` | at least 1, so every fight costs hp and every war ends; a stronger attacker never deals less and a stronger defender never takes more, for the same draw | proof for every positive increasing `exp` and every rounding to nearest; exhaustive check that the code is that formula on every strength the game passes |
| unit strengths | 0.505 to 1 times the type's strength at hp 1..100; healthier is never weaker; fortifying never weakens | proof (reals) |
| `_attack` | for any damage >= 1: survivors keep hp 1..100; death iff hp reaches 0 (or a captured settler); the attacker enters only an emptied tile, so living units never share one; every non-capture fight costs both sides hp; a capture costs nothing; kills grow by the barbarians that died, at most one | proof + refinement (and the strengths passed to `_damage`) |
| `_attack_city` | city hp stays 1..100; pillage loses one population (never below 1) and halves progress; a surviving attacker keeps hp 1..100 | proof + refinement |
| `_city_strikes` | each city strikes only its weakest adjacent barbarian (lowest hp, then id), never one two tiles away; a kill iff hp reaches 0 | refinement |
| healing | hp stays in 1..100 and never drops; units heal only after resting; cities always heal | proof + refinement |
| city turn (growth, production) | population stays >= 1 and grows by at most one; food and progress end >= 0; a placed item takes exactly its cost; one waiting for room (unit or district) keeps its progress; a settler costs one population, once (counterexample 9); a district completes only on its chosen tile and never clears or loses production (counterexample 10) | proof + refinement, with crowded cities and blocked district tiles |
| `_Tree.add` | progress stays >= 0; an item completes only at its cost; the excess carries over | proof + refinement |
| tech and civic trees | items complete in prerequisite order, never twice; `available` is exactly not-done with prerequisites done; the whole tree is reachable | exhaustive over every reachable state of the real trees |
| founding (player and rival) | cities stay at least `MIN_CITY_DISTANCE` apart | proof over hex coordinates |
| `_rival_phase` | the rival founds exactly on its schedule (every 5 turns on snowball, 20 elsewhere) when a free site within 4 of its capital passes `_can_found`; spacing kept; +5 score; announced only after contact | refinement |
| whole games | at every step of random games on every scenario: units on distinct land tiles with hp and moves in range, no unit in another side's city, cities spaced, food and progress >= 0, trees in order; every fight is between two sides (counterexample 8) | property; greedy and random games on 90 scenario-seed pairs |

The proofs hold for the models. The refinement tests are what tie the models to the code, on
the inputs Hypothesis tries. `_barbarian_phase`'s movement and the rival's site choice are
covered by the whole-game properties only.

## Per-module table

| Module | Invariants | Method | Left unverified |
|---|---|---|---|
| `schema` | actions parse from dict/JSON or raise `ValidationError` only; models frozen, extra fields forbidden; Coord hash/eq | property (via env and parse tests), example | JSON-schema export |
| `env` | see core contract | property | none |
| `fake/game` | see core contract and the engine section | proof + refinement + exhaustive + property | combat balance (how strong things are, as opposed to the invariants) |
| `hexgrid`, `civ6/coords` | see formal checks | proof + exhaustive | the odd-r assumption about the real game (needs `civ6-check` live) |
| `sites` | see formal checks | proof + exhaustive | |
| `agents/greedy`, `random`, `rl` | choose only legal actions; deterministic across hash seeds; shipped ppo/q checkpoints only choose legal actions | property, subprocess test | quality of play |
| `agents/direct, react, voyager, continual` | for garbage replies (text, junk JSON, fenced, think-wrapped, truncated, nested) the returned action is legal or rejected without a state change, and nothing escapes | property with `ScriptedClient` | real model behaviour |
| `agents/prompting`, `llm.extract_json/clean_reply` | `parse_reply` never raises; `action is None` iff `error`; wrapped valid actions are recovered; think tags removed; turn log shows this turn's actions, clears on a new turn, caps at its limit; no-cot removes the reasoning field | property | |
| `agents/factory`, `cli` option plumbing | stance, cot, shots reach each agent's `config()`; `None` means default; unknown stance or agent raises `ValueError`; unknown options ignored | property | CLI argument parsing itself (argparse) beyond `_agent_options`, example-only in existing tests |
| `stance` | `none` adds nothing; others append their text exactly | property | |
| `rivalcheck` | a check is due exactly on turns divisible by N, until given that turn; parsing never raises; the named side and the actual leader are total (unknown before contact); requested >= done >= judged >= correct; with the condition off there is no prompt section and no stats | property + example (`tests/test_rivalcheck.py`), and the `direct+turn_log+rival_check` probe | how good the assessments are |
| `followthrough` | fulfilled <= stated; every intent ends fulfilled, expired or censored exactly once; every delay is in 1..N; rate in [0, 1]; partial <= expired; rejected actions fulfil nothing; a longer window never fulfils less; runs without a diary give `None` | property + hand-built run files (`tests/test_followthrough.py`) | |
| `diary` | entries round-trip through JSON; fields are text cut to 300 characters; the prompt shows exactly the last K entries, oldest first; one entry per finished turn, in order, its call counted on its step; any reply fails soft (the game ends, bad entries are recorded as errors); runs with a fake model are deterministic; with the diary off, prompts are unchanged | property + example (`tests/test_diary.py`), and the `direct+turn_log+diary` probe | how good the entries are |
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
