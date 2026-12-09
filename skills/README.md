# Lesson library

Lessons the agent learned from its own games, written by `napoleon lessons review` and
read by `napoleon run --lessons skills/`. See `docs/lessons.md`.

- `lessons/<run id>-<n>.json`: one lesson, with the id of the run it came from.
- `versions/vNNNN.json`: one library version (its parent and its lessons). `v0000` is the
  empty library and has no file.
- `CURRENT`: the version games use now.
- `scores.jsonl`: one line per logged game: its version, run file and score at fixed turns.

Commit this folder after each review or logged game, so every version and every game stays
on record.
