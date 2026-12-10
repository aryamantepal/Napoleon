# Testing behaviour changes with an SPRT

Any change to how an agent plays needs a statistical win-rate test before it merges. CI's
`behaviour` job enforces it. This page covers what counts as a change, how to run the test,
what the numbers mean, and what the gate accepts.

## What counts as a behaviour change

A **probe** is an agent plus `napoleon run` flags, such as `direct+turn_log` =
`--agent direct --turn-log` (the list is `PROBES` in `napoleon/probes.py`). The `engine` probe
is not an agent; see engine changes below. Its
**fingerprint** is a hash of everything the agent does on four fixed fake games (default seeds
0 and 1, bad_opening, skirmish), 60 turns each unless the probe sets its own. That covers
every prompt it sends, every action and reasoning it returns, every result and the final
snapshot. LLM agents talk to
`ProbeClient`, a deterministic stand-in model. It ends the turn when it can and otherwise tries
each legal action once. So a fingerprint needs no model server, and it moves exactly when an
agent's prompts or its handling of replies move. For an LLM agent a different prompt is
different behaviour, even one word.

`sprt/fingerprints.json` locks every probe's fingerprint. `tests/test_probes.py` fails when the
lock is not current. To see what moved, run `napoleon fingerprint --check`. To update the lock,
run `napoleon fingerprint --write`.

Probe games are evidence, not proof. A change that only shows in situations the four games
never reach will not move a fingerprint. The games are 60 turns because 8- to 40-turn games
missed a real change. Greedy's probe plays 90 turns (`Probe.turns`, recorded in the lock),
because it builds builders and districts first and its other buildings start after turn 60.
At 90 turns a change to the order it actually builds in (reversing it, or swapping granary and
monument) changes the fingerprint; at 60 it did not. Swaps among the buildings that follow a
district (library, market) change no behaviour, so no length shows them. A probe gets its own
length only when the default misses a change in that agent. The `engine` probe keeps 60 turns,
so its fingerprint does not move.

## Running a test

```
# A new opt-in behaviour, against the same agent without it (both at this code)
napoleon sprt --new direct+turn_log+diary --base direct+turn_log --kind ablation \
    --model qwen3:8b --no-think

# A new agent, against an agent the base branch has
napoleon sprt --new turnplan --base direct --kind ablation \
    --model qwen3:8b --no-think

# A change to existing behaviour, against the code it replaces
napoleon sprt --new greedy --base greedy --base-ref origin/main --kind non-regression
napoleon sprt --new direct --base direct --base-ref origin/main --kind gainer --model qwen3:8b
```

Each game is one `(scenario, seed)` that both sides play. Scenarios alternate on each seed:
`default` 0, `bad_opening` 0, `default` 1, and so on. The new side **wins** the game if its
final score is higher, **loses** if lower, and **draws** on a tie. Playing the same games removes
most of the map's luck. Games run in parallel with `--workers`, but they are counted in schedule
order, so a rerun sees the same sequence. Run files go to `runs/sprt/<report name>/`. The report
goes to `sprt/reports/` and is rewritten after every game. `--resume` reuses finished games
after an interruption. It refuses if the code or settings changed since they were played.

A game lasts as long as the longer of the two probes' games (`Probe.turns`: 60 turns, 90 for
greedy), so a change that only shows late is played out. The step budget is per turn: a turn
gets at most 50 steps (`--steps-per-turn`). If the agent has not ended the turn by the 50th,
the runner spends that step on ending it, past any blockers, so whatever they asked for (a
tech, a city's production, unit orders) is left undone that turn. It records a
`forced_end_turn` agent event on the step, and the game goes on. A model that loops on one
refused action loses turns, not the game, and the game still ends on its turn limit. The cap
on a whole game (`--max-steps`, default steps per turn x turns) is then never reached.

Each report row records why each side's game ended (`turn_limit`, `victory` or `step_limit`),
the turns it completed, and how many of them the runner ended (`*_forced`). A game cut off at
the step cap is scored before it ends: both sides usually sit at the starting score, so it is
a draw that measures how many turns an agent fits into its steps, not how well it plays. The
gate does not accept a report with one, nor one in which the runner ended more than 10% of
the turns played (both sides, every game): those games were mostly looping. Random play
comes close on its own: in `greedy--vs--random` the runner ended 59 of random's 540 turns
(1 to 28 a game), because `end_turn` is one of many legal actions. `--turns`, `--steps-per-turn` and
`--max-steps` override the defaults. `napoleon run --steps-per-turn N` plays one game the
same way; without it, `napoleon run` has no per-turn budget.

`--base-ref` checks the ref out into a temporary worktree and plays the base side there, one
subprocess per game. Model settings (`--model`, `--base-url`, `--temperature`, `--no-think`)
apply to both sides. Everything else that changes play belongs to a probe, so a report's
fingerprints say exactly what was tested.

## The statistics

The win rate is the expected score `s = P(win) + P(draw)/2`, read on the logistic Elo scale
`s = 1 / (1 + 10^(-elo/400))`. 0 Elo is an even match, and +200 Elo means the new side scores
76%.

The test is Wald's sequential probability ratio test in its generalized form for wins, draws and
losses. H0 says the difference is `elo0` and H1 says it is `elo1`. After each game, the
log-likelihood ratio (LLR) compares the most likely win/draw/loss distribution with expected
score `S(elo1)` against the most likely one with `S(elo0)`, given the counts so far. The
maximum-likelihood step has a closed form up to one multiplier, found by bisection
(`sprt.mle`). The test stops for H1 at `LLR >= log((1-beta)/alpha)` and for H0 at
`LLR <= log(beta/(1-alpha))`, or gives up at `--max-games` with no decision.

| kind | default bounds | passes the gate with |
|---|---|---|
| `gainer` | elo0 = 0, elo1 = 200 | H1 |
| `non-regression` | elo0 = -200, elo1 = 0 | H1 |
| `ablation` | elo0 = 0, elo1 = 200 | H0 or H1 (any decision) |

The bounds are wide and alpha = beta = 0.1 by default because an LLM game takes hours. A
simulation in `tests/test_sprt.py` finds about 8% false decisions at these settings, after about 10
games when the truth is at either hypothesis and about 14 between them. Draws decide quickly.
Two players that always tie accept H0 of a gainer test, and H1 of a non-regression test, after
four games. Cheap agents can afford tighter tests: add `--elo1 50 --alpha 0.05 --beta 0.05`.

An H0 from an ablation means "no evidence of a 200 Elo gain", not "no effect". For effect sizes
use `napoleon sweep`.

## What the gate accepts

`napoleon gate --base-ref origin/main` (the CI job) first recomputes every fingerprint and
checks that the lock is current. Then it compares the base branch's lock with the pull
request's:

- **Changed probes.** Each agent with a changed probe needs one report on one of those probes.
  The base side must be that probe at the base code: its fingerprint must equal the base lock's,
  which `--base-ref` gives. The kind must be `gainer` or `non-regression`, and the test must
  have accepted H1. One report per agent is enough, because a shared prompt change would
  otherwise need a test for every condition.
- **Added probes.** Each new probe needs an `ablation` report against a current probe of the
  same agent with a strict subset of its flags, and the test must have reached a decision. A new
  opt-in behaviour has to be measured, but it need not win. The default behaviour beside it is
  unchanged, because its fingerprint did not move.
- **New agents.** A new agent's flagless probe has no smaller probe of its own agent, so its
  `ablation` report stands against a current probe of an agent the base branch already has (not
  the engine, and not another new agent). Any decision passes, as above: `--agent` opts in, so
  no existing behaviour changed. Its flagged probes are then ablated against it as usual.
- **Removed probes** need nothing.
- **Engine changes.** The `engine` probe plays a fixed seeded random policy that lives in
  `probes.py`, not in `napoleon.agents`, so its fingerprint moves only when the game does. When
  it moves, agent fingerprints may move with the game without any agent changing. Such a pull
  request may change no other code under `src/` or `models/` than `napoleon/fake/` and
  `hexgrid.py`. An engine change comes alone, so every agent change is measured on one game.
  It then needs no SPRT, because the engine is gated by its formal checks
  (`tests/test_formal_engine.py`, see [invariants](invariants.md)) instead.
- **Waivers.** A new game mechanic changes the game and the agents that use it together, so it
  cannot come alone, and no SPRT can compare its agents on one game. The maintainer may then
  waive the SPRT for that change instead of splitting it:
  `napoleon gate --base-ref origin/<target> --waive "why"` writes
  `sprt/waivers/engine-<fingerprint>.json` with every probe's fingerprint at the base and at
  this code. Commit it. The gate accepts exactly that change, says in its summary that it was
  waived and not measured, and stops accepting it once any fingerprint moves. A waiver covers
  only an engine change: an agent change on an unchanged game still needs its SPRT.

A report only counts if its fingerprints match the locks, so it tested this code. It must also
replay: outcomes must follow from the scores, each LLR must follow from the counts, the decision
must fall at the first crossing with no games after it, and the summary must match. Finally, its
test can be no looser than 200 Elo between hypotheses or 0.1 for alpha or beta, no game in it
may end at the step cap (`step_limit`) on either side, and the runner may have ended at most
10% of its turns, counting both sides of every game. Commit the
report under `sprt/reports/`. The run files stay in `runs/`, which is not committed.

The base branch's lock is read from git, so a stacked pull request is compared with the branch
it targets. The pull request that introduced the gate has no lock on its base and passes
trivially.

## Report format

`sprt/reports/<new>--vs--<base>[@ref].json`, version 1:

- `new`, `base`: probe, agent, flags, fingerprint, and the git ref and commit for a `--base-ref`
  side.
- `model`: the LLM settings, if any.
- `games`: scenarios, first seed, turns, max steps, steps per turn.
- `test`: kind, elo0, elo1, alpha, beta, the LLR bounds, max games.
- `results`: one row per counted game with both scores, the outcome, the LLR after it, and for
  each side why its game ended (`*_ended`), the turns it completed (`*_turns`) and how many of
  them the runner ended (`*_forced`). Older reports have `done` for both a turn limit and a
  victory, and no turns or forced ends.
- `summary`: wins, draws, losses, LLR, decision (`H0`, `H1` or `null`), and whether the test
  finished. It also gives an Elo estimate with a 95% interval from the mean score, and the
  likelihood of superiority (LOS).
