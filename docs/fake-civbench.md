# The fake game at CivBench scale

The fake game defaults to a 15 x 15-hex disc, one rival and 100 turns. A CivBench game is Civ VI
on a Standard map, Pangaea, Quick speed, Prince difficulty, with a turn limit of 330. The
`civbench` setup is an opt-in approximation of that scale, so an agent's cost per game (steps,
wall time, how it behaves late in a long game) can be measured offline. It is not a Civ VI
simulation, and nothing about the default game changes: the default setup, every probe
fingerprint and the formal engine checks are untouched.

```
napoleon run --backend fake --setup civbench --agent greedy --seed 0     # 330 turns
napoleon run --backend fake --setup civbench --turns 100                 # a shorter horizon
```

```python
from napoleon.env import CivEnv

env = CivEnv.fake("civbench")  # or FakeCivGame(setup="civbench") for the backend
snap = env.reset("default", seed=0)
```

`--turns` and `max_turns` still set the horizon (330 unless given). The map radius cannot be
changed, and only the `default` scenario exists: `bad_opening` and `skirmish` place their
starts by the small map's coordinates.

## What is approximated

Each row says what the setup does, what it stands in for, and where the number comes from. The
Civ VI figures are the game's own definitions as the author remembers them (Maps, GameSpeeds,
Ruleset data). They were not re-checked against the game files for this change, and the live
game on this machine was not touched. The rival count in particular is the Standard map's
player count, not something read from CivBench.

| Part | In the setup | Stands in for | Source |
|---|---|---|---|
| Map size | hex disc of radius 48 = 7057 tiles, every tile that is not land is ocean | Standard: 106 x 66 = 6996 tiles | Civ VI Standard map size |
| Shape | one star-shaped continent, mean radius 25, ragged coast from four angular harmonics (about 2300 land tiles, a third of the map, every land tile connected) | Pangaea | chosen; the land share is an estimate for a Standard Pangaea, not measured |
| Terrain | the small game's terrain mix, 6% mountains, same features and resources | Civ VI terrain | unchanged from the small game |
| Players | 7 rivals, one start each, evenly spaced on a ring at 55% of the continent radius, player's start at a random angle | 8 players on Standard | Civ VI Standard size default player count (8, plus 12 city-states that the fake game does not have) |
| Rival behaviour | each rival keeps its capital (pop 3), founds a city within 4 tiles of its capital every 20 turns while there is room (7 or 8 cities by turn 330) and gains score on the same schedule as the small game's single rival; no rival units, no war, no trade | AI civilizations | the small game's rival, repeated |
| Horizon | 330 turns | Quick speed's turn limit | CivBench's stated turn limit (the issue) |
| Pacing | every tech, civic and production cost, purchase price, chop bonus and city growth threshold is multiplied by 3.3 | Quick speed (costs relative to yields) | derived, see below |
| End of game | finishing the 12-tech tree does not end the game (it does in the small game) | Civ VI has no tree-completion end | chosen, see below |
| Difficulty | none | Prince | the fake game has no AI-strength knob; the rival is a fixed schedule |
| Barbarians, combat, trade, districts | unchanged | | the small game's rules |

### Pacing

The small game is tuned so that a greedy game finishes the whole tech tree around turn 75 to 85
of its 100 turns (measured: turns 82 and 73 on seeds 0 and 1). Yields per turn do not depend
on the horizon, so to keep costs relative to yields in the same proportion over 330 turns every
cost is multiplied by 330 / 100 = 3.3. Growth thresholds scale too, and per-turn yields do not.
The factor is the horizon ratio, not a measurement of Quick speed's cost multiplier (Civ VI's
Quick speed is cheaper per item than Standard, and its shorter length is what 330 turns
already says). With pace 3.3 a greedy game finishes the 12 techs at turn 275 (the one seed
checked before the setting below), which is the same share of the game as in the small one.

### The end of the game

In the small game, finishing all 12 techs ends the game as a stand-in for a science victory.
Over 330 turns that would end a greedy game early and make wall time per game depend on how
well the agent researches, so the civbench setup plays on to the turn limit (`tree_ends_game`
is false). Research then has nothing to pick once the tree is done, and no blocker is raised.

## Known gaps

- The tree has 12 techs and 4 civics, not Civ VI's ~77 and ~60. A greedy agent is done with it
  around turn 275 (seed 0), then only builds and grows.
- No city-states, no wonders, no religion, no war between players. The 7 rivals only expand
  on a fixed schedule and cannot hurt or help the player.
- The continent is far larger than any agent here fills: greedy ends at 7 to 9 cities of the
  ~2300 land tiles. The map exercises the engine's scale (and the agent's view of a large fog)
  more than it tests expansion strategy.
- Snapshots stay fogged: an agent sees only what its units and cities have seen.

## Throughput

`scripts/bench_fake.py` plays whole games with no recording, one at a time, on the CPU, and
reports steps per second and wall time per game. Measured on an Apple M5 (Python 3.14), seeds
0 to 2, civbench setup, 330 turns. The greedy and random runs shared the machine with two other
benchmark processes (the RL ones, since stopped). The RL rows were rerun alone, with the
step cap, while a test run was going. Absolute times are a little pessimistic.

| agent | seeds | steps per game | wall s per game | steps/s | end of game |
|---|---|---|---|---|---|
| greedy | 0, 1, 2 | 1992, 1887, 4739 (mean 2873) | 43, 60, 138 (mean 80) | 47, 31, 34 (mean 37.5) | turn 330 on all three; 7 to 9 cities, score 189, 192, 155 |
| random | 0, 1, 2 | 4820, 5387, 5720 (mean 5309) | 28, 39, 41 (mean 36) | 173, 138, 138 (mean 150) | turn 330 on all three; 1 city, score 61, 42, 50 |
| rl, `models/ppo.npz` | 0, 1, 2 | 20000 (cap) | 48, 86, 20 (mean 51) | 418, 233, 1000 (mean 550) | stalls, see below |
| rl, `models/q.npz` | 0, 1, 2 | 20000 (cap) | 13, 12, 11 (mean 12) | 1495, 1604, 1904 (mean 1668) | stalls, see below |

The 330-turn wall time of a game is 0.5 to 2.3 minutes for greedy and about 40 s for random.
Steps per game are not comparable between agents: greedy ends many turns with a few actions,
random wastes most of its steps on moves that change nothing.

For comparison, the small default game (up to 400 turns, seeds 0 and 1): greedy 148 steps/s
and 3.9 s per game (about 580 steps, the game ends at turn 73 to 82 when the tree is done);
random 342 steps/s and 20 s per game (about 6000 steps).

Per-game time grows through the game, because each step's cost grows with the number of
cities and districts. Seconds since the start of a game, greedy seed 0: turn 100, 0.4 s;
turn 200, 2.4 s; turn 250, 13 s; turn 300, 35 s; turn 331, 43 s. Greedy seed 2: 0.4 s, 14 s,
32 s, 85 s, 138 s.

### Where the time goes

`cProfile` of one greedy game (seed 0, `--profile`, 85 s under the profiler):

- `FakeCivGame._legal_actions` is two thirds of the time (57 s of 85 s), and nearly all
  of it is `_district_tiles` / `_open_tiles` (51 s): for each city and each district it
  recomputes the owner of every tile.
- `_owners()` (44 s cumulative, 31,045 calls) rebuilds the tile-to-owner map of every city on
  the map, the 7 rivals' included (7 or 8 cities each after 330 turns, so 50 to 60 on the map), once per call, with
  `dict.setdefault`. That is 33.8 million `setdefault` calls.
- `Coord.__hash__` (schema.py, a Python-level `__hash__`) is called 51.8 million times and
  costs 26 s on its own; `Coord.__eq__` another 8.5 s. Every dict and set keyed by a
  coordinate pays this.
- The agent's own code is small: greedy's `_choose` is 11 s of the 85.
- Snapshot building outside `_legal_actions` is cheap (about 12 s), because tiles are cached.

No engine change was made for this. The obvious levers are caching `_owners()` until a city
is founded or captured, hoisting it out of the per-city, per-district loop, and a cheaper
`Coord` hash. Any of those touches `src/napoleon/fake/` and goes through the engine-change
rules in [sprt.md](sprt.md).

### Shipped RL checkpoints

The shipped checkpoints were trained on the small 100-turn game. On the civbench setup they
do not play a full game: they get stuck repeating actions without ending the turn, so
`--max-steps 20000` was set and these rows are throughput only. `q.npz` stops at turn 67 on
all three seeds, `ppo.npz` reaches turn 209, 165 and 104. The same happens on the small game
(`--setup default`, 5000 steps: `q.npz` reaches turn 21 and 13, `ppo.npz` turn 51 and 30), so
it is the checkpoints' policy and not the setup. The steps/s of a stalled agent mostly
measures the loop (it re-observes a snapshot that has not changed), so read them as an upper
bound. A first run with the default 100,000-step cap took 117 to 388 s per game for the same
result and was stopped.

## Tests

`tests/test_fake_civbench.py` checks the shape of the map (size, one continent, land share,
eight starts apart), the pacing, the rival bookkeeping, the end-of-game rule, the CLI and
`CivEnv.fake`, and that the defaults are unchanged.
