# Napoleon handoff

Read this file before you start. Add to the **Log** when you finish a step, before you stop, or when you get stuck, so the next agent can take over cold.

## Goal
Get real Civ VI agent results the user can publish (Twitter/X, portfolio): scores, difficulty, wins, logs. Work and evaluate on **live Civ VI**. Don't use the fake game except for unit tests.

## Setup (user's Mac)
- Civ VI **base game only**. FireTuner port 4318 is open only during a match, and only **one** connection works at a time.
- Use `.venv/bin/python`. civ6-mcp imports as `civ_mcp`.
- After a load, the game waits on a "Continue Your Journey" click. Use `--attach` (play on from the open game).
- Overnight runs use worktree `.claude/worktrees/agent-a8a8b806b83ab92e4` (branch `civ6-districts`) with `PYTHONPATH=src`.
- Stop processes **by PID only**: other sessions may be running `napoleon.cli run`.
- Ollama serves qwen3:8b locally.

## State (2026-12-05)
- **Open PRs, stacked and unmerged:** #65 builders/policies, then #66 trade routes, #67 purchases, #68 districts and #70 Mastaba (branch `mastaba-agent`).
- **Greedy baseline** (Prince, Quick, Small Continents): score 210 at T300, peak 7 cities and 258, then lost 4 cities to loyalty flips and a war.
- **Claude hand-play game 1:** stopped at T109 with score 161 (greedy at T100: 86). Moves in `runs/claude-plays/game-1.jsonl`, lessons in `runs/claude-plays/notes.md`.
- **Mastaba** (an LLM advisor plus per-city and per-unit workers on greedy) has **never run live**. The fake-game results table in PR #70 is still pending.
- **Known bugs:**
  - A base-game Lua error, "function expected instead of nil", needs an `EXPANSION_METHODS` guard in `civ6/live.py`.
  - Wonder placement isn't handled.
  - Snapshots take about 11 s per action.

## Plan (in order)
1. **CivBench-matched greedy baseline:** Prince, Pangaea, Standard size, Quick, turn limit 330. CivBench has no scripted baseline, so this fills their gap. Log to `runs/baseline/`.
2. **First live Mastaba run** (`--backend civ6 --attach --agent mastaba`, qwen3:8b) on the same settings. Compare with step 1.
3. Fix the Lua nil error. Merge #65 to #68 when the user approves (never merge on your own).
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
