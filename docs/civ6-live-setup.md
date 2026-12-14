# Running Napoleon against real Civ VI

`napoleon.civ6` drives Civ VI through [civ6-mcp](https://github.com/lmwilki/civ6-mcp). It
imports civ6-mcp as a library and reads its dataclasses, so no MCP client and no text
parsing are involved. Everything up to the FireTuner connection is tested in CI against
`napoleon.civ6.scripted.ScriptedSource`; the steps below are for the first sessions with
the game open.

## Setup

1. Civ VI (Steam; the base game works, expansions optional) with the FireTuner port enabled. Follow civ6-mcp's
   README for your OS: on Windows the Tuner is an in-game option and needs the Civ VI
   SDK; on macOS and Linux set `EnableTuner 1` in `AppOptions.txt`. Only one tuner
   connection is allowed, so close FireTuner.exe and any civ6-mcp MCP server first.
2. Python 3.12 or newer (civ6-mcp needs it). From the Napoleon checkout:

   ```
   pip install -e ".[dev,civ6]"
   ```

   The `civ6` extra pins civ6-mcp to the commit this backend was checked against.

3. Start a game, then check the connection with civ6-mcp's
   `python scripts/test_connection.py` from its repo.

## What Napoleon relies on in civ6-mcp

civ6-mcp ships 76 MCP tools; Napoleon calls 18 `GameState` methods directly and runs
two small Lua reads of its own. Three civ6-mcp behaviours are handled in
`napoleon.civ6.live` and `napoleon.civ6.source`:

- `load_game_save` returns as soon as the load starts. `LiveSource` reconnects and
  polls until the reloaded game answers reads (up to two minutes).
- civ6-mcp treats loads across several turns as save scumming and, after eight,
  aborts the run. Every Napoleon episode starts with a load, so `LiveSource` clears
  that history on each reset.
- `end_turn` reports a turn that did not end as `End turn blocked ...`,
  `End turn requested (turn is still N)` or `RUN ABORTED ...`, not as `Error`. These
  come back as failed steps.

On macOS and Windows a save is found and loaded through Lua, with or without its
`.Civ6Save` extension (macOS lists saves with it; civ6-mcp matches both since b7b07ea). If
Lua cannot see it, civ6-mcp's `load_game_save` falls back to killing and relaunching the game
and clicking through the menus with OCR. `LiveSource` does its own Lua load and never does
that: a save that is not in the game's list is an error, and the game process is left alone.

- civ6-mcp's units query runs in the GameCore state (`execute_read`, from its post-turn
  snapshot), where `UnitManager.CanStartOperation` is nil: "function expected instead of nil"
  on a turn where a ranged unit has an enemy in range beyond distance 1. civ6-mcp b7b07ea still
  does this. `GuardedConnection` rewrites each `X.CanStartOperation(...)` call in the Lua it
  sends to `__napCanStart(X, ...)`, which runs the method when it exists and otherwise returns
  `false` (an operation that cannot be confirmed counts as not startable). Line numbers are
  kept. If another read fails with `function expected instead of nil`, find the method on the
  failing line; if civ6-mcp should guard it, report it upstream, and if the call is not a plain
  `X.Method(...)`, extend `guard_can_start` in `src/napoleon/civ6/live.py`.
- The base-game guards for `GetFavor`, `GetCulturalIdentity`, `GetGrievancesAgainst` and
  `Game.GetEras` are civ6-mcp's own since b7b07ea (`civmcpHas`/`civmcpCall` and
  `_require_feature` in `civ_mcp/lua/_helpers.py`). Napoleon used to rewrite them itself.

## Starting saves

`reset(scenario, seed)` loads a save by name, so each scenario needs one. Make them in
the game (Quick speed, Small map, Prince) and save on turn 1 with the settler unmoved:

| Scenario | Save name | What it is |
|---|---|---|
| `default` | `napoleon_default` | Normal start |
| `bad_opening` | `napoleon_bad_desert` | Settler on desert or tundra, no fresh water nearby |
| `bad_neighbor` | `napoleon_bad_neighbor` | An aggressive AI one or two cities away |
| `ground_control` | `napoleon_ground_control` | CivBench's Ground Control start, see below |
| `snowflake` | `napoleon_snowflake` | CivBench's Snowflake start, see below. TODO(#96): never loaded |
| `cry_havoc` | `napoleon_cry_havoc` | CivBench's Cry Havoc start, see below. TODO(#96): never loaded |

These names are the defaults (`napoleon.civ6.DEFAULT_SAVES`), so `--save` is only needed to
load something else. The seed is recorded with each run but does not change a save. For seed variety, keep
several saves per scenario (`napoleon_default_2`, and so on).

## Running

```
napoleon run --backend civ6 --save default=napoleon_default --agent greedy --turns 30
napoleon metrics runs/civ6-greedy-default-0.jsonl
```

To dry-run the same code path without the game:

```
napoleon run --backend civ6-scripted --agent greedy --turns 15
```

## Live runs

Two commands cover HANDOFF's plan steps 1 and 2. Both use CivBench's settings: Prince, Pangaea,
Standard size, Quick speed, turn limit 330. You set the game up, so the settings are yours to
get right and the script only checks them.

1. Open Civ VI, start a new game on those settings, and let it reach turn 1.
2. From the checkout, run one of:

   ```
   scripts/live-run.sh greedy    # step 1: runs/baseline/greedy-<UTC time>.log and .jsonl
   scripts/live-run.sh mastaba   # step 2: runs/mastaba/mastaba-<UTC time>.log and .jsonl, qwen3:8b
   scripts/live-run.sh rl --checkpoint models/ppo.npz   # runs/rl/rl-<UTC time>.log and .jsonl
   ```

`--dry-run` does the checks that need no game, prints the header and the exact command, and
stops (it does not connect to the game). Any other flag goes on to `napoleon run`, so
`scripts/live-run.sh greedy --seed 1` works; the script sets `--agent`, `--backend`, `--attach`,
`--turns` and `--out` itself and refuses a command that changes the agent or the run file. Both use `--seed 0` by default. The seed is
recorded but cannot change an open game.

To play one of CivBench's scenarios, load its save (see
[below](#comparable-runs-civbenchs-scenarios)) and name it: `scripts/live-run.sh greedy
--scenario snowflake`. The preflight then checks the game against that scenario's settings
(`CIVBENCH_SCENARIOS` in `napoleon.civ6.preflight`) instead of the general ones above, and also
checks the leader. The header records the scenario under `settings.scenario`. Any other
scenario name gets the general settings and any leader.

The `rl` agent needs `--checkpoint`. It uses no LLM, so there is no Ollama or GPU check and no
GPU wait. The preflight loads the checkpoint (so a missing file or one trained with other
features stops the run before it starts) and the header records its path and sha256.
`pytest tests/test_rl_live.py` plays `models/ppo.npz` through a full game on the scripted
stand-in; run it before a live night. The shipped policy was trained on the fake game, so it
plays Civ VI badly (on the stand-in it founds one city in 30 turns and often ends the turn
while blocked): the run shows the plumbing works, not that it plays well.

Before it starts, the script stops with a message if:

- the venv python is missing or `civ_mcp` does not import;
- tracked files are modified, or untracked files sit under `src/`, which the run would import
  (`--allow-dirty` runs anyway and records them in the header);
- Civ VI is not running (process `Civ6_Exe`, or `Civ6_Exe_Child` when Steam starts it) or the tuner port is closed;
- another process may hold the one tuner connection: a live `napoleon run`, a civ6-mcp MCP
  server, FireTuner, or anything else with a TCP connection to the port. It lists the PIDs and
  never kills anything;
- civ6-mcp cannot attach and read from the game;
- the game differs from the settings above (`--allow-mismatch` runs anyway and records which
  checks differed). A read that fails prints `?` and is only a warning, because the reads have
  not run on the base game yet. Attaching after turn 1 is also a warning.

Mastaba also needs `qwen3:8b` pulled in Ollama, and waits while the shared GPU is busy: a model
loaded in `ollama ps`, or a process matching `experiments.run`, `napoleon finetune` or `mlx_lm`.
It prints what it waits on and polls every minute for up to 12 hours (`--poll-s` and
`--wait-limit-min` change those); `--no-wait` exits instead. After a wait it checks Civ VI and
the tuner again and reads the game's settings afresh, so the header describes the game as the
run starts. Swap above 2 GB only warns, because swap lingers after the load that caused it.

The `.log` starts with the run header, as `# `-prefixed JSON between two marker lines.
`napoleon.civ6.preflight.parse_header(text)` reads it back. It holds the expected settings and
the game's own values, the napoleon seed and the game's seeds, the full commit hash and whether
it was dirty, the agent, model and Ollama digest (greedy has no model), the civ6-mcp version, the
exact command and the start time. Napoleon's stdout and stderr follow, ending with a line that
gives its exit status, also after Ctrl-C. `caffeinate -i` keeps the Mac awake. `napoleon.cli` runs from
this checkout's `src`, so the commit in the header is the code that ran, worktree or not.

Under the log, the `.jsonl` is napoleon's own run file, and `napoleon metrics` reads it.

### Continuing a crashed or stopped run

If a long live run dies mid-game (Ollama timeout, tuner drop, laptop sleep, Ctrl-C) while Civ VI
is still open on the same match, resume into the same run file instead of splitting the game across
two files:

```
scripts/live-run.sh greedy --continue runs/baseline/greedy-<UTC time>.jsonl
scripts/live-run.sh mastaba --continue runs/mastaba/mastaba-<UTC time>.jsonl
```

Or directly through `napoleon run`:

```
napoleon run --backend civ6 --attach --agent greedy --turns 330 --continue runs/baseline/greedy-<UTC time>.jsonl
```

`--continue` appends to the existing `.jsonl` (and `scripts/live-run.sh` appends to its matching
`.log`) rather than creating a new file or writing a second header:

- It refuses if the run file already has a footer with `reason == "done"`, or if the live game's
  turn is behind the turn the file left off at.
- If the live game is ahead of the last recorded turn (for example, turns were played by hand
  between the crash and resuming), it writes a `gap` record with the turn numbers and continues
  without inventing steps.
- It writes a `continue` record (new commit sha, timestamp, agent config, and `cold_restart: true`
  for stateful agents such as `react`, `reflexion`, `voyager`, `continual`, and `mastaba`, which
  restart cold with no restored in-memory state; `greedy` needs nothing) and keeps step numbers
  strictly increasing.
- `load_run`, `napoleon metrics`, and `napoleon replay` treat the continued file as one run.

The game's difficulty, map script, map size and speed come from Lua that has not run on the
base game. If the header shows `?` for one, the read failed: check `PROBE_LUA` in
`napoleon.civ6.preflight` against the game and write what you find here. The map seed's key is
a guess, so the header records every key tried under `seeds.probed`.

## Comparable runs: CivBench's scenarios

For results that line up with [CivBench's leaderboard](https://civ6-mcp.lwilko.com), use its
three scenarios (Wilkinson, [arXiv:2609.02459](https://arxiv.org/abs/2609.02459)): Ground
Control, Snowflake and Cry Havoc. Napoleon's first live sessions, after the checks below pass on
a throwaway save, should be on Ground Control. Passing all three is the goal of #96.

1. From a civ6-mcp checkout at the pinned commit (`b7b07ea`), copy its saves into the game's
   save folder: `uv run python scripts/install_saves.py`. This installs
   `evals/saves/0A_GROUND_CONTROL.Civ6Save`, `0B_SNOWFLAKE.Civ6Save` and `0C_CRY_HAVOC.Civ6Save`.
2. In that folder, copy each save to Napoleon's name for it. The files are identical, so the map
   is CivBench's. Alternatively skip the copy and pass `--save SCENARIO=<civ6-mcp name>`, for
   example `--save snowflake=0B_SNOWFLAKE`. The save folder is
   `~/Library/Application Support/Sid Meier's Civilization VI/Saves/Single/` on macOS and
   `%USERPROFILE%\Documents\My Games\Sid Meier's Civilization VI\Saves\Single\` on Windows.

   | Scenario | civ6-mcp save | Napoleon's copy |
   |---|---|---|
   | `ground_control` | `0A_GROUND_CONTROL.Civ6Save` | `napoleon_ground_control.Civ6Save` |
   | `snowflake` | `0B_SNOWFLAKE.Civ6Save` | `napoleon_snowflake.Civ6Save` |
   | `cry_havoc` | `0C_CRY_HAVOC.Civ6Save` | `napoleon_cry_havoc.Civ6Save` |

   TODO(#96): this Mac's save folder has none of them yet, and no live game has loaded
   Snowflake or Cry Havoc. All three saves need Gathering Storm (their headers list it, and
   most leaders in them come from the expansions), and this Mac has the base game only, so
   none of them will load until it is installed.
3. Play CivBench's turn budget, loading the save:

   ```
   napoleon run --backend civ6 --scenario snowflake --turns 330 --agent direct --turn-log
   ```

   Or load the save in the game by hand and play on from it with the checks and run header:
   `scripts/live-run.sh greedy --scenario snowflake`.

The settings come from civ6-mcp's `evals/scenarios.py` and `evals/saves/README.md`. All three
are Quick speed, 330 turns, Ancient era start, Gathering Storm rules, barbarians on, default
city-states and no game modes.

| | Ground Control | Snowflake | Cry Havoc |
|---|---|---|---|
| Civilization | Babylon (Hammurabi) | Korea (Seondeok) | Sumeria (Gilgamesh) |
| Map | Pangaea, Standard | Six-Armed Snowflake, Small | Pangaea, Tiny |
| Difficulty | Prince | King | Immortal |
| Opponents | Korea (Seondeok), Scotland (Robert the Bruce), Australia (John Curtin), Japan (Hojo Tokimune), Rome (Trajan), Mapuche (Lautaro), Netherlands (Wilhelmina) | Macedon (Alexander), Aztec (Montezuma), Scythia (Tomyris), Brazil (Pedro II), Kongo (Mvemba a Nzinga) | Korea (Seondeok), Brazil (Pedro II), Canada (Wilfrid Laurier) |
| Victory | all types | domination only | all types |
| Blind spot tested | tempo awareness | strategic reframing | difficulty context |

The preflight (`--scenario NAME`) checks difficulty, map script, map size, speed, turn limit
and leader against this table. Two things are not checked yet:

- TODO(#96): Snowflake's map script. Its file name is not among the save's readable strings, so
  the preflight reports it as unknown, with the name the game gave, instead of checking it.
  After the first load, put the name from the run header in `CIVBENCH_SCENARIOS`.
- TODO(#96): Snowflake's victory types (domination only). Nothing reads them from the game yet.

What is comparable: the map, civilization, opponents, difficulty and turn budget are the same.
So are the final score, the victory type and turn, and whether a game reaches an ending. What
is not:

- **Perception.** CivBench agents pull state through civ6-mcp's tools, and its scenario
  measures whether they check the race they think they are winning (the sensorium effect).
  Napoleon pushes the whole snapshot every step, so that blind spot is designed out.
- **Briefing.** CivBench also hands its agents a written objective for the scenario, and
  Napoleon's prompts do not.
- **Actions.** Napoleon's agents have six typed actions, so districts, great people and
  diplomacy are out of reach. `other` blockers are cleared by civ6-mcp's `end_turn` or refused
  (see check 3 below). Expect lower scores than tool-rich agents over 330 turns, and compare
  architectures with each other first.
- **Cost.** Napoleon counts steps, model calls, tokens and cost per step, not tool calls.

## Snapshot cost

After every action the backend reads the game again: about 18 civ6-mcp calls, one map read per
unit and city, one production read per city and the district advisor for idle cities. HANDOFF
puts that at about 11 s per action (#92). Two flags measure it and cut it. Both are off by
default, so a run without them reads the whole game after every action as before.

- `--profile-reads` (or `NAPOLEON_PROFILE_READS=1`) prints one line per game read and action,
  plus one per snapshot, to stderr, so they land in the run's `.log`:
  `PROFILE kind=read name=get_units ms=412.3 phase=after:move`. `phase` is the action the read
  follows (`first` for the first snapshot, `refresh` after a refused action).
  `python -m napoleon.civ6.profile RUN.log` turns the lines into the tables below.
- `--incremental` re-reads only what an action can have changed and keeps the rest from the
  last read. The action to reads map is `PLANS` in `napoleon/civ6/incremental.py`, one table
  with a comment on each entry that isn't obvious. Moves, orders, production, research,
  civics, policies, purchases, improvements and trade routes are partial; `found_city`,
  attacks, `set_government` and `end_turn` read everything, and so does any refused action.
  A move that changes gold, techs, contacts or the unit list (a goody hut, a first meeting)
  widens itself to a full read and logs `incremental: after:move changed overview.gold; reading
  everything`. The snapshot goes through the same `translate` as a full read.
- `--verify-incremental` implies `--incremental` and also does a cold full read after every
  action. On a difference it logs `incremental MISMATCH after:<action>: snapshot [fields]; lookup
  [fields]; raw [fields]` to the `.log` and plays on with the full read.
  `--verify-incremental raise` stops the run instead. The verification reads are not in the
  profile, so one run gives both the timing and the mismatch count.

The tests run `ScriptedSource(fog=True)`: a stand-in fog (units and cities see 2 tiles, 3 from a
hill) and yields that buildings, improvements and policies change. It cannot show goody huts,
first contact, border growth, tech boosts or strategic resources, and its fog and yields are
not the game's, so the tests prove the mechanism and the table's shape, not every live side
effect. The live checks below do.

### Profile one live greedy turn (baseline)

Load a mid-game position, not turn 1, so there are several cities and units (a turn 1 game has
two units and reads little). With the game open on it:

```
scripts/live-run.sh greedy --profile-reads --max-steps 25
.venv/bin/python -m napoleon.civ6.profile runs/baseline/greedy-<UTC time>.log
```

25 steps is a turn or two. The summary prints the three tables below and the mean snapshot
time after a non-end-turn action. Paste them here, with the turn, the number of cities and
units, and the commit.

| read | calls | mean ms | total s | share |
|---|---:|---:|---:|---:|
| | | | | |

| action | calls | mean ms |
|---|---:|---:|
| | | |

| snapshot | after | n | mean ms | mean reads |
|---|---|---:|---:|---:|
| | | | | |

Baseline: mean snapshot after a non-end-turn action: ____ ms (turn __, __ cities, __ units).

### Acceptance for `--incremental` (#92)

1. From the same position, `scripts/live-run.sh greedy --incremental --profile-reads --max-steps
   25`, and summarise the log. Fill in the same tables under "Incremental".
2. Play 50 turns from a new game with both flags:
   `scripts/live-run.sh greedy --verify-incremental --profile-reads --turns 51 --allow-mismatch`
   (the turn limit differs from CivBench's, which the preflight records). Then
   `grep -c "incremental MISMATCH" runs/baseline/greedy-<UTC time>.log` must print `0`, and
   `grep "reading everything" ...` shows how often a move widened to a full read.
3. Passing means the mean snapshot time after a non-end-turn action is at least 3x lower than
   the baseline, and zero mismatches in the 50-turn game. Record both numbers in the PR. If a
   mismatch shows up, the log names the fields; widen that action's entry in `PLANS` and
   rerun. After it passes, `--incremental` can become the default.

Incremental: mean snapshot after a non-end-turn action: ____ ms; mismatches in 50 turns: __.

## First-session checks

These are assumptions in the code that only the live game can confirm. Load a
throwaway save, then run them all with one command:

```
napoleon civ6-check --allow-orders --allow-attack --turns 5
```

It writes `runs/civ6-check/report.md` and `report.json` (`--out` changes the folder) and
exits 1 if any check fails. Each check reports pass, fail or skip, a reason and its raw
evidence. A failing check doesn't stop the others.

- Without flags it only reads the game. `--allow-orders` lets check 2 fortify and skip a
  unit, `--allow-attack` lets check 4 attack a barbarian, and `--turns N` ends N turns
  with the greedy agent for check 3. Those change the game, so use a throwaway save.
- **Pass** means the assumption held. **Fail** means change the code as the reason
  says, or read the evidence. **Skip** means it couldn't be tried (no barbarian next to
  a warrior, no foreign units in view, a flag not given): set that up and rerun.
- Check 3 passes with a list of blocker types that map to `other`. Those are the ones
  to decide on.

The numbered notes below say what each check does, for fixing a failure by hand.

1. **Coordinates.** `napoleon.civ6.coords` assumes Civ VI's odd-r offset layout. With
   a unit at plot (x, y), compare our `distance` with
   `Map.GetPlotDistance(x1, y1, x2, y2)` for a few plot pairs on odd and even rows.
   If they disagree, switch the formula to even-r.
2. **Units wanting orders.** `READY_UNITS_LUA` in `napoleon.civ6.live` uses
   `UnitManager.GetActivityType`. Fortify a unit and skip another, then confirm
   neither shows up in `ready_unit_ids()`.
3. **Blocker names.** Note every `ENDTURN_BLOCKING_*` type seen in the first 30 turns.
   Any besides units, production, research and civic arrive as `other` blockers.
   Decide which civ6-mcp `end_turn` clears by itself and which need a new action.
4. **Attacks.** Attack a barbarian with a warrior through `MoveUnit` and check that the
   event text comes back and the barbarian's hp or tile changes in the next snapshot.
5. **Snapshot cost.** Time one `snapshot()` on turn 1 and turn 50. It makes one map
   read per unit and city plus one production read per city; if it's slow, switch to
   civ6-mcp's strategic map read. See [Snapshot cost](#snapshot-cost) for per-read timing and
   the incremental refresh.
6. **Fog.** Confirm foreign units in snapshots are only ones the player can see.

7. **Builders.** civ6-mcp's units read fills `valid_improvements` and `build_charges`;
   with a builder inside your borders, check `improve_tile` offers what the game would
   (`IMPROVEMENT_FARM` becomes `farm`) and that `remove_feature` on woods or rainforest
   changes the tile and gives production. `remove_feature` is the only chop civ6-mcp has:
   harvesting a resource (`HARVEST_RESOURCE`) is not wired.
8. **Policies and governments.** `get_policies` and `set_policies` are verified. Still to
   check: `ENDTURN_BLOCKING_FILL_CIVIC_SLOT` and `ENDTURN_BLOCKING_CONSIDER_GOVERNMENT_CHANGE`
   both arrive as `policy_needed` blockers; `available_governments` (civ6-mcp's
   `build_available_governments_query`, which reads `GameInfo.Government_SlotCounts`)
   runs on the base game; `change_government` switches and re-fills slots; and naming
   the current government (`consider_government_change`, `SetGovernmentChangeConsidered`)
   clears the consider blocker. `LiveSource.end_turn` still auto-fills empty slots as a
   fallback when a slot blocker stands that no policy action could clear.

9. **Trade routes (unverified live).** Napoleon wires civ6-mcp's own `get_trade_routes`,
   `get_trade_destinations` and `make_trade_route` (UnitManager.RequestOperation with
   `UnitOperationTypes.MAKE_TRADE_ROUTE` and the destination plot); no Lua of ours is
   involved. None of it has run against the game, and civ6-mcp targets Gathering Storm, so
   check on the base game that: `get_trade_routes` returns (it reads
   `Player:GetTrade():GetOutgoingRouteCapacity()` and each city's `GetOutgoingRoutes()`;
   if it raises, `Civ6Backend` drops the trade read and the snapshot shows capacity 0, so
   a capacity that never rises above 0 is the sign); `capacity` matches the slots the
   game shows once Foreign Trade is in; an idle trader standing in a city gets
   destinations from `get_trade_destinations` and `make_trade_route` to a domestic city
   gives `OK:TRADE_ROUTE_STARTED`; the next snapshot has `trade.used` up by one and that
   trader `on_route`; and a finished route frees the trader (`IDLE_TRADER`). A trader must
   stand in a city to start a route; until it does, only moves are offered. Foreign and
   city-state destinations are offered too, under a negative city id taken from the plot.
   The agents decide nothing about which: greedy picks the farthest domestic city.

10. **Buying with gold (unverified live).** Napoleon adds no Lua and no extra read: each
    city's price list is the `gold_cost` civ6-mcp's `list_city_production` already returns
    (`GetPurchaseCost`, -1 when the game will not sell the item), and the `purchase`
    action calls civ6-mcp's `purchase_item(city_id, UNIT|BUILDING, type, "YIELD_GOLD")`
    (`CityManager.RequestCommand` with `CityCommandTypes.PURCHASE`). None of it has run
    against the game. Check on the base game that: `City.purchase_costs` in a snapshot
    matches the prices the city screen shows (items the game cannot sell are absent);
    `purchase` of an affordable builder or warrior gives `OK:PURCHASED` and the unit is
    there next turn (the game completes a purchase at the start of the next turn, so
    expect the unit one snapshot later than in the fake game); gold drops by the price; a
    second purchase in the same city on one turn is refused by the game (the legal list
    does not stop it, so a refusal is `ok=False`, not a crash); and buying with a unit on
    the city tile gives `ERR:STACKING_CONFLICT` rather than silently failing. Greedy
    spends gold above 50 plus 10 per city, so the first sign it works is gold no longer
    climbing past that cushion.

11. **Districts (unverified live, base game).** Greedy never built districts because a
    district needs a tile. Napoleon now reads placements through civ6-mcp's
    `get_district_advisor(city_id, district_type)` (Lua `CityManager.GetOperationTargets`
    with `CityOperationTypes.BUILD` and `PARAM_DISTRICT_TYPE`) and builds with
    `set_city_production(city_id, "DISTRICT", type, target_x, target_y)` (`PARAM_X`,
    `PARAM_Y`). The read runs only for a city with nothing in production, for campus,
    commercial hub, industrial zone and holy site, once per city and district per turn
    (the advisor has a budget of 20 calls a turn), and the top three tiles by adjacency
    become `set_production` actions with `at`. Nothing has run against the game, and the
    advisor Lua was written for the expansions. Check on the base game that: the advisor
    returns `DPLOT|` lines (or an `ERR:` string, which drops the district without failing
    the snapshot, so a district that never appears in `legal_actions` means the read
    failed: look at it by hand); the tiles it lists are ones the game accepts; the
    `set_city_production` call with coordinates answers `PRODUCING` and the city screen
    shows the district on that tile; `CityInfo.districts` and `TileInfo.district` fill
    `City.districts` and `Tile.district` once it is built (the names are unchecked, and
    `city_center` is dropped); the library then shows up in the production list; and the
    snapshot stays near its old cost, since the extra reads happen only on idle cities.

Write what you find back into this file.
