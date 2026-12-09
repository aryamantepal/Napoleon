#!/usr/bin/env bash
# One command for a live Civ VI run on CivBench's settings: Prince, Pangaea, Standard, Quick,
# 330 turns. Open Civ VI, set up and start the game, then run one of:
#
#   scripts/live-run.sh greedy    # plan step 1: runs/baseline/greedy-<time>.{log,jsonl}
#   scripts/live-run.sh mastaba   # plan step 2: runs/mastaba/mastaba-<time>.{log,jsonl}
#   scripts/live-run.sh rl --checkpoint models/ppo.npz   # runs/rl/rl-<time>.{log,jsonl}
#
# It checks the game and the machine (napoleon.civ6.preflight), writes the run header at the
# top of the .log, then plays on from the open game with `napoleon run --attach`, appending
# napoleon's output to the same .log. Flags it does not know go to `napoleon run`.
#
#   --dry-run          do the checks that need no game, print the header and command, stop
#   --continue FILE    resume an unfinished RUN.jsonl into the same file and its .log
#   --allow-mismatch   run even if the game's settings differ (recorded in the header)
#   --allow-dirty      run even if tracked files are modified (recorded in the header)
#   --no-wait          mastaba: exit if the shared GPU is busy instead of waiting
#   --wait-limit-min N mastaba: give up waiting for the GPU after N minutes (default 720)
#   --poll-s N         mastaba: seconds between GPU checks while waiting (default 60)
#
# For a CivBench scenario, load its save and pass --scenario ground_control, snowflake or
# cry_havoc: the checks then use that scenario's settings and leader (docs/civ6-live-setup.md).
#
# rl needs --checkpoint: the header records its path and sha256. It uses no LLM or GPU, so it
# never waits for the GPU. Play the checkpoint on the scripted stand-in first:
# `pytest tests/test_rl_live.py`.
#
# The script sets --agent, --backend, --attach, --turns and --out (or --continue) itself.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
agent="${1:-}"
case "$agent" in
  greedy) dir="runs/baseline"; agent_flags=() ;;
  mastaba) dir="runs/mastaba"; agent_flags=(--model qwen3:8b) ;;
  rl) dir="runs/rl"; agent_flags=() ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; echo "usage: scripts/live-run.sh greedy|mastaba|rl [flags]" >&2; exit 2 ;;
esac
shift

pre_flags=() extra=() checkpoint="" continue_run=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run|--allow-mismatch|--allow-dirty|--no-wait) pre_flags+=("$1") ;;
    --wait-limit-min=*|--poll-s=*) pre_flags+=("$1") ;;
    --wait-limit-min|--poll-s)
      if [ $# -lt 2 ]; then echo "live-run: $1 needs a value" >&2; exit 2; fi
      pre_flags+=("$1" "$2"); shift ;;
    --checkpoint=*) checkpoint="${1#--checkpoint=}"; extra+=("$1") ;;
    --checkpoint)
      if [ $# -lt 2 ]; then echo "live-run: --checkpoint needs a value" >&2; exit 2; fi
      checkpoint="$2"; extra+=("$1" "$2"); shift ;;
    --continue=*) continue_run="${1#--continue=}" ;;
    --continue)
      if [ $# -lt 2 ]; then echo "live-run: --continue needs a value" >&2; exit 2; fi
      continue_run="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) extra+=("$1") ;;
  esac
  shift
done
if [ "$agent" = rl ] && [ -z "$checkpoint" ]; then
  echo "live-run: rl needs --checkpoint models/x.npz" >&2; exit 2
fi
dry_run=0
for flag in ${pre_flags[@]+"${pre_flags[@]}"}; do [ "$flag" = --dry-run ] && dry_run=1; done

# The venv python: $NAPOLEON_PYTHON, this checkout's .venv, or the main checkout's (a git
# worktree has none of its own).
common="$(git -C "$root" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
py=""
for candidate in "${NAPOLEON_PYTHON:-}" "$root/.venv/bin/python" "${common:+$(dirname "$common")/.venv/bin/python}"; do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then py="$candidate"; break; fi
done
if [ -z "$py" ]; then
  echo "live-run: no venv python found. Make one with: python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev,civ6]'" >&2
  exit 1
fi
if ! "$py" -c "import civ_mcp" 2>/dev/null; then
  echo "live-run: civ6-mcp does not import in $py. Install it: $py -m pip install -e '.[civ6]'" >&2
  exit 1
fi

if [ -n "$continue_run" ] && [[ "$continue_run" != /* ]] && [ "$PWD" != "$root" ] && [ -f "$continue_run" ]; then
  continue_run="$PWD/$continue_run"
fi
cd "$root"
if [ -n "$continue_run" ]; then
  if [ ! -f "$continue_run" ]; then
    echo "live-run: run file not found: $continue_run" >&2; exit 2
  fi
  out="$continue_run"
  base="${out##*/}"
  if [[ "$base" == *.* && "$base" != .* ]]; then
    log="${out%.*}.log"
  else
    log="$out.log"
  fi
  out_flags=(--continue "$out")
else
  stem="$agent-$(date -u +%Y%m%dT%H%M%SZ)"
  log="$dir/$stem.log"
  out="$dir/$stem.jsonl"
  out_flags=(--out "$out")
fi
cmd=("$py" -m napoleon.cli run --backend civ6 --attach --agent "$agent" --turns 330
     ${agent_flags[@]+"${agent_flags[@]}"} "${out_flags[@]}" ${extra[@]+"${extra[@]}"})

export PYTHONPATH="$root/src"
"$py" -m napoleon.civ6.preflight --agent "$agent" --log "$log" --repo "$root" \
  ${pre_flags[@]+"${pre_flags[@]}"} -- "${cmd[@]}"
[ "$dry_run" = 1 ] && exit 0

# The log already holds the header. Append napoleon's stdout and stderr; pipefail makes a
# failed run fail the script. caffeinate keeps the Mac awake for the hours the game takes.
awake=()
if command -v caffeinate >/dev/null; then awake=(caffeinate -i); fi
echo "live-run: playing; the log is $log (Ctrl-C stops the run)"
# Ctrl-C reaches napoleon, which stops and prints where it was. tee ignores it, so that output
# still reaches the log, and the trap keeps this script alive to write the last line.
trap 'echo "live-run: interrupted, stopping napoleon" >&2' INT
set +e
PYTHONUNBUFFERED=1 ${awake[@]+"${awake[@]}"} "${cmd[@]}" 2>&1 | (trap '' INT; exec tee -a "$log")
status=${PIPESTATUS[0]}
set -e
trap - INT
echo "# finished $(date -u +%Y-%m-%dT%H:%M:%SZ), napoleon exit status $status" >> "$log"
exit "$status"
