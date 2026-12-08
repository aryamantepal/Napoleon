# Napoleon handoff

Read this file before you start. Add to the **Log** when you finish a step, before you stop, or when you get stuck, so the next agent can take over cold.

## Goal
Get real Civ VI agent results the user can publish (Twitter/X, portfolio): scores, difficulty, wins, logs. Work and evaluate on **live Civ VI**. Don't use the fake game except for unit tests.

## Setup (user's Mac)
- Civ VI **base game only**. FireTuner port 4318 is open only during a match, and only **one** connection works at a time.
- Use `.venv/bin/python`. civ6-mcp imports as `civ_mcp`.
- After a load, the game waits on a "Continue Your Journey" click. Use `--attach` (play on from the open game).
- Run live games from the main checkout on `main`. `.venv` has napoleon installed editable from this checkout, so code in a worktree needs `PYTHONPATH=src`. The old overnight worktree (`agent-a8a8b806b83ab92e4`, pre-rebase `civ6-districts`) is gone.
- Stop processes **by PID only**: other sessions may be running `napoleon.cli run`.
- Ollama serves qwen3:8b locally.

## State (2026-12-06)
- **Merged:** #64–#68, #70 and #72 (the base game, builders/policies, trade routes, purchases, districts, Mastaba, and `napoleon gate --waive`). main is at 34e2124. #65–#68 went in under SPRT waivers, so greedy and the LLM probes have not been measured against the new mechanics.
- **Greedy baseline** (Prince, Quick, Small Continents): score 210 at T300, peak 7 cities and 258, then lost 4 cities to loyalty flips and a war.
- **Claude hand-play game 1:** stopped at T109 with score 161 (greedy at T100: 86). Moves in `runs/claude-plays/game-1.jsonl`, lessons in `runs/claude-plays/notes.md`.
- **Mastaba** (an LLM advisor plus per-city and per-unit workers on greedy) has **never run live**. The fake-game results table in PR #70 is still pending.
- **Known bugs:**
  - The base-game Lua error, "function expected instead of nil", has a fix in #74 (open). Until it is merged, civ6-mcp's post-turn snapshot fails on some turns.
  - Fake game: a district under construction doesn't hold its tile, so a builder or another city can take it, and the city then loses the district's production. Not fixed; see the 2026-12-06 "post-merge" Log entry.
  - Wonder placement isn't handled.
  - Snapshots take about 11 s per action.

## Plan (in order)
1. **CivBench-matched greedy baseline:** Prince, Pangaea, Standard size, Quick, turn limit 330. CivBench has no scripted baseline, so this fills their gap. Log to `runs/baseline/`. Command: `scripts/live-run.sh greedy` (#75; `docs/civ6-live-setup.md`, "Live runs"). Merge #74 first.
2. **First live Mastaba run** (`--backend civ6 --attach --agent mastaba`, qwen3:8b) on the same settings: `scripts/live-run.sh mastaba`. Compare with step 1.
3. The Lua nil error: fixed in #74, which waits for the maintainer. Never merge on your own.
4. **Vision ablation:** give the Mastaba advisor a map screenshot (`screencapture -l <windowid>`) on each advisor call, keep actions through civ6-mcp, and compare text-only vs. text plus image.
5. Later:
   - A vision-only showcase game (needs cmux computer-use set up).
   - A difficulty climb (King and up).
   - RL: Odysseus-style PPO (arXiv 2605.00347) is too sample-hungry for live Civ VI at 11 s per action. Reconsider only with a faster loop.

## Rules
- Keep runs reproducible: settings, seed, commit and model go at the top of each run log under `runs/`.
- Don't spend Claude usage on long hand-play unless the user asks. Prefer local models and greedy.
- Commit or push only when the user asks.

## Log
Add entries at the bottom, newest last: date, agent/session, what you did, where the output is, and what's next or blocking.

- 2026-12-05, session "napoleon": wrote this handoff. Nothing running; Civ VI is closed. The stale play server (`me_server.py`, pid 18374) can be killed. Next: plan step 1.
- 2026-12-05, session "stack-rebase": rebased the stacked PRs onto main (1d97c34, with #57–#59, #62 and #71), in order. Each was force-pushed with `--force-with-lease`; nothing merged. All six are done (old → new head):
  - #64 `civ6-base-game` 0007ec6 → 22d6ec8. #65 `civ6-builders-policies` 99efef1 → ad16f93. #66 `civ6-trade-routes` ced78bd → cee5599. #67 `civ6-purchase` 182bf44 → 7cd4e66. #68 `civ6-districts` 914dbab → 090d2c5. #70 `mastaba-agent` ae9e59a → 2225439.
  - #70 now sits on the new districts head, so it also gained districts' last 5 commits (5991cc9..914dbab). Its HANDOFF commit was dropped because main has the same one. The stack's two merge commits were clean merges, so the rebase linearised them.
  - Conflicts kept both sides: main's type annotations against the new code; both sides' new tests in `tests/test_civ6.py`; `--attach` plus main's default-save table. In `fake/game.py`, purchases' `_spawn_spot` and districts' placement now carry main's engine-proofs fix (a settler costs population only when it appears).
  - Commits added per branch: one "Fit … to main's mypy checks" commit, which is annotations only and leaves every fingerprint unchanged (mastaba checked with an ad hoc probe). On #65–#68 there is also an "Update the fingerprint lock" commit (`napoleon fingerprint --write`).
  - Two of main's tests were adapted. #65 replaced greedy's `BUILD_ORDER` with `GOALS`, and in the four 60-turn probe games greedy builds no buildings, so the probe test now reverses the tech order. That is a coverage gap: on #65 a building-order change doesn't move greedy's fingerprint. The formal city-turn model test now leaves districts out, because they need a tile, not room for a unit; `tests/test_districts.py` covers them.
  - Test results at each branch tip (local, Python 3.14): ruff check and ruff format clean, mypy clean, and pytest all passing: 561, 587, 615, 629, 645 and 665 tests, in stack order. On GitHub CI, #64 is all green. On #65–#68, test (3.11), test (3.13) and Properties (deep) pass, and only the behaviour gate fails. On #70 the gate fails, and the other jobs were still running when I stopped.
  - **Merge blocker (behaviour gate):** #65–#68 each change the fake game (the `engine` probe moves) in the same PR as schema, civ6 and agent code. Main's gate requires an engine change to come alone (`src/napoleon/fake/` and `hexgrid.py` only), so these PRs fail whatever SPRT reports they carry. The user decides: split each feature into schema → fake game alone → agents with SPRTs, change the gate rule, or merge over the failing check.
  - **SPRTs: needed, none run.** Greedy's behaviour changes in every one of #65–#68: builders, policies and goals; settler paths, threats and traders; purchases and buildings; districts and refused actions. Every LLM probe moves too, since the prompts teach the new actions.
  - A greedy SPRT (`napoleon sprt --new greedy --base greedy --base-ref origin/<target> --kind non-regression`) means little while the engine changes in the same PR, because the two sides play different games. Run it after the engine change lands on its own. The LLM SPRTs need qwen3:8b on the shared GPU, queued behind the maintainer's runs.
  - #64 needs no SPRT (no probe moved). Neither does #70 against districts, but #70 targets main, so its gate sees the whole stack. Retarget #70 to `civ6-districts`? Mastaba has no probe, so the gate doesn't measure it at all.
  - Engine quirk, left as is: in districts, if a district's tile is gone when it completes, the city's production clears and the cost is still deducted.
  - Local refs: `civ6-builders-policies`, `civ6-trade-routes`, `civ6-purchase` and `civ6-districts` still point at the old heads, because the `.claude/worktrees/agent-*` worktrees (left untouched) have them checked out. The overnight districts worktree runs the pre-rebase code. When the worktrees are free: `git -C <worktree> reset --keep origin/<branch>`. Local `civ6-base-game`, and this checkout's `mastaba-agent`, match origin.
  - Next: the user decides on the gate, then the SPRTs. Plan step 1 is still open. This entry is uncommitted.
- 2026-12-06, session "stack-rebase": CI on #65–#68 and #70 fails only on the behaviour gate, which allows no fake-game change in the same PR as agent code. Each of #65–#68 adds a game mechanic plus the agent code that uses it. #70 targets main, so it inherits the whole stack. Opened #72 (`sprt-waivers` → main): `napoleon gate --waive REASON` records a maintainer waiver tied to the exact before and after fingerprints, and CI reports the change as waived, not measured.
  - The stack is **not** rebased onto #72. The permission check blocked that step as undermining oversight, so waiving the SPRT is the user's call: merge #72 and waive #65–#68, or split the PRs and run the SPRTs, or merge over the failing check (main isn't protected). Also open: retarget #70 to `civ6-districts`, where its gate passes because no probe moves.
  - Cleaned out every extra worktree (all were clean: no changes, no `runs/` data, nothing running) and deleted the merged `worktree-agent-*` branches. The local `civ6-*` branches now match origin.
- 2026-12-06, session "stack-rebase": the user chose to **waive** #65–#68 through #72 and approved it explicitly. Retargeted #70 to `civ6-districts`. The rebase onto #72 and the waivers are not started; they are handed to another agent (brief given in chat).
- 2026-12-06, session "stack-waivers": rebased the stack onto #72 (`sprt-waivers`, 4509cfa) and committed a waiver on each of #65–#68, one branch at a time, from a scratch worktree. Each branch was pushed with `--force-with-lease` only after its parent was pushed, and each waiver was written against that pushed parent (`napoleon gate --base-ref origin/<parent> --waive "…"`). Every rebase was clean (no conflicts). Old → new head:
  - #64 `civ6-base-game` 22d6ec8 → d5f8f1d (retargeted to `sprt-waivers`). #65 `civ6-builders-policies` ad16f93 → 719a0d8. #66 `civ6-trade-routes` cee5599 → 2de885f. #67 `civ6-purchase` 7cd4e66 → d9f500d. #68 `civ6-districts` 090d2c5 → 46c6d44. #70 `mastaba-agent` 2225439 → f031c94.
  - Waivers, one "Waive the SPRT for …" commit each: #65 `sprt/waivers/engine-c6a242b8ff33ab28.json`, #66 `engine-bad84aa9cc619995.json`, #67 `engine-74188be96ab18831.json`, #68 `engine-9c9cf2752f57cc0b.json`. All 15 probes move in each. A waiver records its parent's fingerprints as the base, so if a parent's lock ever changes, rewrite the waivers above it in stack order.
  - Each new head differs from its old one only by #72's diff (`docs/sprt.md`, `cli.py`, `gate.py`, `tests/test_gate.py`) and the waiver files, and `git range-diff` pairs every old commit with an identical new one.
  - Local checks at each tip (Python 3.14, the main `.venv` with `PYTHONPATH=src`): ruff check, ruff format, mypy and `napoleon gate` pass, and pytest passes 565, 591, 619, 633, 649 and 669 tests in stack order (4 more each than before: #72's gate tests). The gate reports WAIVED on #65–#68, and "no probe's behaviour changed" on #64 and #70.
  - GitHub CI: all four jobs (test 3.11, test 3.13, Properties (deep), Behaviour gate) pass on #64–#68, #70 and #72.
  - This checkout's `mastaba-agent` was moved to the new head with `git reset --keep`, which kept this file's uncommitted edits. The local `civ6-*` branches match origin. This entry is uncommitted.
  - **Merged** after the user said go ahead (the permission check had blocked the first attempt). #72 went first (7a4b75f). Then, in order, each PR was retargeted to main by hand (`delete_branch_on_merge` is off, so GitHub doesn't do it) and merged with a merge commit: #64 900f666, #65 8fd15c3, #66 f92bff2, #67 f1cef63, #68 b13808a, #70 34e2124. After each merge, main's tree matched that branch's tree. main has moved from 1d97c34 to 34e2124, so the State section's "Open PRs" line is out of date. The merged branches are still on origin.
  - CI on main passed for all seven merge commits (test 3.11, test 3.13, Properties (deep); the behaviour gate runs only on pull requests). Still open: plan step 1, and the SPRTs the waivers skipped. Greedy and the LLM probes were never measured against the new mechanics.
- 2026-12-06, session "post-merge": moved this checkout from `mastaba-agent` to `main` (34e2124) and kept the log edits, then opened one PR per item. Nothing is merged and no live game was started. Each branch was worked in a scratch worktree, and ruff check, ruff format, mypy and pytest pass at every tip.
  - #73 `handoff-update`: the State section above, and this entry.
  - #74 `base-game-lua-guard`, the Lua nil error. Four overnight logs (`runs/overnight/greedy-dist-22`, `-23`, `-24` and `-27`) show it at line 65 of civ6-mcp's units query, which its post-turn snapshot runs through `execute_read`. Each time, the log says "Post-turn snapshot failed — events will be limited" and the turn goes on. `execute_read` runs in the GameCore Lua state, where `UnitManager.CanStartOperation` is nil. The guard only caught `obj:Method(` calls, and this one is a dot call. The query reaches it when a ranged unit has an enemy in range beyond distance 1.
    - The fix adds `CanStartOperation` (default `false`) to `EXPANSION_METHODS`, and guards dot calls, indexed and chained receivers (`Players[me]:`, `a.b.`, `p:GetDiplomacy():`) and calls nested in arguments. It leaves definitions like `function P:GetFavor()` alone.
    - The tests went into `tests/test_civ6_live.py`, beside the existing guard tests, not into `tests/test_civ6.py`. One rewrites every query builder in civ6-mcp and checks that no unguarded call is left. A lupa test runs the guard helpers as real Lua (it is skipped without lupa, so CI skips it). Untested against a live game.
  - #75 `live-run-command`: `scripts/live-run.sh greedy` (plan step 1, logs to `runs/baseline/`) and `scripts/live-run.sh mastaba` (step 2, qwen3:8b, `runs/mastaba/`). Both run `napoleon.civ6.preflight` first.
    - It checks that Civ VI is running and civ6-mcp can attach, that nothing else holds the one tuner connection (it lists PIDs and never kills), that the game matches CivBench's settings, and that the checkout is clean. For Mastaba it also checks that Ollama has qwen3:8b, and it waits while the shared GPU is busy.
    - Then it writes the run header (settings, seeds, commit, model) and starts `napoleon run --backend civ6 --attach`. `--dry-run` prints the header and the command without connecting to the game.
    - Tested only against fakes. The Lua that reads the game's settings (`PROBE_LUA`) has never run on the base game. A failed read shows as `?` and only warns.
  - #76 `greedy-building-probe`: greedy's probe game now runs 90 turns (the other probes stay at 60), which is long enough to build. A change to its building order now moves its fingerprint. A non-regression SPRT against main accepted H1 (4 draws). Not caught: swapping library with market, or market with granary (the games don't change), and the culture goal, which no probe reaches.
  - Merged remote branches, listed for the maintainer and not deleted. 31 are merged by ancestry: `agents`, `civ6-backend`, `civ6-base-game`, `civ6-builders-policies`, `civ6-check`, `civ6-districts`, `civ6-mcp-fixes`, `civ6-purchase`, `civ6-trade-routes`, `continual-agent`, `dagger-adapter-path`, `dead-code`, `fake-combat`, `fake-game`, `fix-no-think`, `handoff-doc`, `mastaba-agent`, `mlx-finetune`, `perf-snapshot`, `prompting-conditions`, `recording`, `replay`, `rl-agents`, `rl-teacher`, `scaffold`, `schema`, `site-quality`, `sprt-waivers`, `stance`, `turn-memory`, `verify`. Three were squash-merged: `civ6-end-turn` (#48), `eval-temperature` (#50), `skirmish` (#52). Still open: `diary` (#60), `followthrough` (#61), `rival-check` (#63).
  - **Districts quirk** (the 2026-12-05 entry): it is a bug, reported and not fixed.
    - A district under construction doesn't hold its tile, so a builder's farm or mine, or another of the player's cities' districts, can take it. At completion, `_place_district` (`fake/game.py`) moves the district to another open tile without saying so. If no tile is open it clears production, and `_end_turn` has already deducted the full cost.
    - In 120 greedy games of 100 turns there were 806 district completions: 285 moved and 37 cleared, losing 2,030 production (about 17 a game). It is rare before turn 60. Random and the engine policy never hit it.
    - Suggested fix: count a district under construction as holding its tile. Other cities can't pick it, builders can't improve it, and a district with no tile keeps its progress (add the cost back, as units do). Tests go in `tests/test_districts.py` and `tests/test_formal_engine.py`, plus a counterexample in `invariants.md`.
    - The fix moves the greedy and random probes but not the engine probe, so the gate treats it as an agent change: two SPRTs, and no waiver (`write_waiver` refuses one when the engine probe hasn't moved). The maintainer's call: run the SPRTs; or first change `EnginePolicy` (in `probes.py`, so that change needs a waiver) until the engine probe builds districts, after which the fix passes as an engine change on its own; or leave it as a known gap.
  - Next: the maintainer merges #73–#76, #74 before plan step 1. Then, with Civ VI open on a new CivBench-settings game at turn 1, run `scripts/live-run.sh greedy --dry-run`, then `scripts/live-run.sh greedy`. The GPU job from earlier in the session (`experiments.run`) has ended; the Mastaba command checks the GPU again before it starts.
- 2026-12-08, session "continue-live-run": implemented #91 (`--continue RUN.jsonl` for resuming crashed/stopped live runs into the same run file) on branch `cursor/continue-live-run-9344`.
  - Added `ContinueRecord`, `GapRecord`, `ResumeState`, `inspect_resume`, and `Recorder.resume` in `src/napoleon/recording.py` (backwards-compatible, `SCHEMA_VERSION` unchanged); `run_game(..., continue_run=True)` in `src/napoleon/runner.py`; `--continue` in `src/napoleon/cli.py`, `src/napoleon/civ6/preflight.py`, and `scripts/live-run.sh`; documented in `docs/civ6-live-setup.md`; tests in `tests/test_recording_continue.py` and `tests/test_civ6_preflight.py`.
  - Verified against the fake game backend and `ScriptedSource` (mid-run `max_steps` stop, mid-turn and post-`end_turn` crashes, repeated crashes, gap markers, done-file refusal, legacy files, `napoleon replay`, `scripts/live-run.sh --continue --dry-run`). Untested on live Civ VI.
  - Next: review and merge the PR for #91, then verify `--continue` against a live Civ VI match (interrupt mid-run with Ctrl-C, resume with `scripts/live-run.sh greedy --continue <run>.jsonl`, and inspect `napoleon metrics` and `napoleon replay`).
