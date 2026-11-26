#!/usr/bin/env bash
# Real-gravity regression suite (docs/work-log.md Phases 31-32). Run from the repo root with the
# humanoid-mpc conda env active, after building:
#     bash tests/regression/realg/run_suite.sh [build_dir [config.yaml ...]]
#
# Order follows the AGENTS.md protocol (standing, then T-pose, then harder tasks); runs are
# independent, so they execute in parallel (~10 min since the Phase 35 B multithreaded solver;
# each run uses all cores by default, so 5 concurrent runs share them).
# Pass/fail per run comes from tests/tools/evaluate_run.py (the solver's own success flag stays
# true for a fallen robot, so it is not used). Exit code 0 only if every run passes.
set -u
BUILD="${1:-build}"
BIN="$BUILD/humanoid_mpc"
DIR="tests/regression/realg"
[ -x "$BIN" ] || { echo "missing $BIN (build first)"; exit 2; }

RUNS=("config_h1.yaml"
      "$DIR/config_standing_10s.yaml"
      "$DIR/config_tpose.yaml"
      "$DIR/config_push_x.yaml"
      "$DIR/config_push_y.yaml")
shift || true
[ $# -gt 0 ] && RUNS=("$@")   # optional: run only the given configs

mkdir -p "$DIR/logs"
pids=()
for cfg in "${RUNS[@]}"; do
    name=$(basename "$cfg" .yaml)
    # humanoid_mpc does not create its results directory; make it from the config's results_path
    res=$(grep -E '^\s*results_path:' "$cfg" | head -1 | sed -E 's/.*results_path:\s*"?([^"]*)"?.*/\1/')
    [ -n "$res" ] && mkdir -p "$res"
    "$BIN" "$cfg" > "$DIR/logs/$name.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

status=0
for cfg in "${RUNS[@]}"; do
    name=$(basename "$cfg" .yaml)
    python tests/tools/evaluate_run.py "$cfg" --log "$DIR/logs/$name.log" --static || status=1
done
echo "realg suite: $([ $status -eq 0 ] && echo ALL PASS || echo FAILURES)"
exit $status
