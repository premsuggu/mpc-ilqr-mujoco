#!/usr/bin/env bash
# End-to-end check that the multithreaded solver is bit-identical to the single-threaded one
# (docs/work-log.md Phase 35, Phase B). Runs <config> for <steps> MPC steps twice, with
# ilqr_settings.num_threads = 1 and = <threads>, and compares every output CSV byte for byte.
# Optionally also compares against the first <steps> rows of an earlier run's q_optimal.csv
# (e.g. one made before threading existed).
#
# Usage (repo root, humanoid-mpc env active, after building):
#   bash tests/regression/parallel/check_bit_identical.sh [build_dir] [config] [steps] [threads] [ref_q_optimal.csv]
# Defaults: build, the 0.10 m/s line-foot walk, 150 steps (includes the first swing), all cores.
set -u
BUILD="${1:-build}"
CFG="${2:-tests/investigation/walking/config_h1_linefeet_walk_v010.yaml}"
STEPS="${3:-150}"
THREADS="${4:-$(nproc)}"
REF="${5:-}"
OUT="tests/regression/parallel/out"
mkdir -p "$OUT"

for n in 1 "$THREADS"; do
    python - "$CFG" "$STEPS" "$n" "$OUT/t$n" <<'PY'
import sys, yaml
cfg, steps, n, res = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
c = yaml.safe_load(open(cfg))
c["mpc"]["sim_steps"] = steps
c["mpc"].setdefault("ilqr_settings", {})["num_threads"] = n
c["logging"]["results_path"] = res
yaml.safe_dump(c, open(res + ".yaml", "w"), sort_keys=False)
PY
    mkdir -p "$OUT/t$n"
done

start=$(date +%s)
"$BUILD/humanoid_mpc" "$OUT/t1.yaml" > "$OUT/t1/log.txt" 2>&1 &
p1=$!
"$BUILD/humanoid_mpc" "$OUT/t$THREADS.yaml" > "$OUT/t$THREADS/log.txt" 2>&1
tN=$(( $(date +%s) - start ))
wait $p1
t1=$(( $(date +%s) - start ))

status=0
for f in q_optimal.csv u_optimal.csv cost_breakdown.csv cost_breakdown_horizon.csv; do
    if cmp -s "$OUT/t1/$f" "$OUT/t$THREADS/$f"; then
        echo "[PASS] $f identical (1 vs $THREADS threads)"
    else
        echo "[FAIL] $f differs (1 vs $THREADS threads)"; status=1
    fi
done
if [ -n "$REF" ]; then
    if cmp -s <(head -n $((STEPS + 1)) "$REF") "$OUT/t1/q_optimal.csv"; then
        echo "[PASS] q_optimal.csv identical to the first $STEPS steps of $REF"
    else
        echo "[FAIL] q_optimal.csv differs from $REF"; status=1
    fi
fi
grep -h "Average step time" "$OUT/t1/log.txt" "$OUT/t$THREADS/log.txt" 2>/dev/null | sed "1s/^/1 thread:  /;2s/^/$THREADS threads: /"
echo "wall time: 1 thread ${t1}s, $THREADS threads ${tN}s (run concurrently)"
exit $status
