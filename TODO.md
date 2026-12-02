# TODO

Open work for the iLQR/MPC humanoid stack, most important first. Details and history:
`docs/work-log.md` (why/how), `docs/walking.md` (walking pipeline), `docs/report.tex` (overview).
Rules from `AGENTS.md` apply to every item: plan + approval before code, the regression order
standing → T-pose → target task, tests under `tests/`, update docs and the work log.

Status (2026-12-02): H1 stands, holds a T-pose, recovers from 0.3 m/s pushes and walks at
0.10-0.6 m/s (real gravity, dt 0.01, line feet). Every walking run passes all evaluator checks
except touchdown speed.

## 1. Soft landings (next)

The one check every walking run fails. Median touchdown speed is ~0.1 m/s, but a few landings
per run reach 1.5-3.4 m/s sideways, from a late lateral foot correction in the last ~40 ms of swing.

- [ ] Find which cost term drives the late correction (`cost_breakdown_horizon.csv` just before a bad landing).
- [ ] Try a swing-foot velocity cost that ends a few nodes *before* touchdown (the removed version
      included the contact transition and made walking worse; work log Phase 35 "Soft-landing cost").
- [ ] Alternative: decide a small lateral foothold adjustment earlier in the swing.
- [ ] Done when: max touchdown speed < 0.5 m/s at 0.10/0.15/0.5/0.6 m/s, regression suite unchanged.

## 2. Speed toward real time

~0.22 s of computation per 10 ms step on 9 threads (~20x too slow). Per iteration: FD
linearization ~43 ms, line search ~11 ms, backward pass ~6 ms (sequential).

- [ ] Reuse linearizations across iterations / skip nodes whose state barely changed.
- [ ] Cap iterations (3-5) now that the warm start is good; measure the quality cost.
- [ ] Coarser horizon (fine near t0, coarse later; 70 → ~35 nodes).
- [ ] First target: 4-5x faster with unchanged walking results.

## 3. Disturbance and sensor robustness

- [ ] Understand why `W_gait_xy` 1e4 survives more sideways pushes than 3e4 (3/6 vs 1/6): the
      traces show no obvious recovery step (work log 2026-12-02).
- [ ] Sideways push survival above 3/6.
- [ ] Base-pose noise above 1 mm (2 mm falls); long (> 5 s) runs with velocity noise.
- [ ] 0.7 m/s: walks but tilt 5.5° / height 3.7 cm just over the bars.

## 4. New capabilities

- [ ] Start/stop on command; turning; walking backward / sideways.
- [ ] Uneven ground or steps.
- [ ] G1 walking (G1 only validated for standing, at reduced gravity) and real-gravity G1 standing.
- [ ] DeepMind humanoid tuning.
- [ ] Flat-foot (stock H1) walking, or document it as out of scope.

## 5. Housekeeping

- [ ] `docs/Report - Telekinesis.md` is stale compared with `docs/report.tex` (update or retire).
- [ ] README "Outputs" lists `results/humanoid_tracking_*.png`, which `plotter.py` writes but which are not in the repo.
- [ ] `results/h1_walks.mp4` is tracked but not referenced anywhere.
- [ ] Optional: CI step that builds and runs the unit tests (CI only checks that it builds).
