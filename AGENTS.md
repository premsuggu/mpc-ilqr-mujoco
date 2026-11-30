# AGENTS.md

Guidance for AI coding agents (and future contributors) working in this repository. Read this before making changes — it explains what the project actually does today, what parts of the docs are aspirational/stale, and where to look for things.

## Working Agreement (user-mandated, follow at all times)

The project owner has set the following process rules for any agent working in this repo. These are not per-task suggestions — they apply to every session unless the user explicitly waives one for a specific task.

**Code quality & maintenance**
- Keep the codebase modular, readable, documented, and performant — apply this standard to new code and when touching existing code.
- Favor practices that support review: keep changes reviewable, run static analysis/linting/type-checking where the toolchain supports it, and follow established conventions already present in the codebase.
- Use concrete code examples when explaining concepts, not just prose.

**Planning & implementation process**
- Before starting any non-trivial task: propose a detailed implementation plan and get explicit approval before writing code.
- A plan must include: objectives/scope, technical approach (algorithms/data structures/design patterns), the full list of dependencies/libraries/frameworks it will touch, illustrative code snippets or pseudocode, an estimated timeline, and risks/challenges.
- After each implementation step, summarize what changed with relevant snippets — don't just move to the next step silently.

**Testing & QA**
- Every code change needs unit tests for the components touched and integration tests for cross-module interactions; all tests must pass before the task is considered done.
- Never put test/debug files in the repo root. All test files go under `tests/`, mirroring the `src/`/`include/` structure they test.
- **MPC/iLQR regression protocol (user-mandated) — the project's overarching goal is a framework robust enough to perform arbitrarily complex motions, walking included, so a change must never trade standing/simple-motion stability away to chase walking progress.** Whenever `src/ilqr/` or `include/ilqr/` (the core iLQR/MPC framework) is modified, verify in this exact order, and don't skip ahead:
  1. **Standing** (`config_h1.yaml` — real gravity, dt 0.01, 5 s since Phase 32) — must still converge/stay stable (bounded cost, small XY drift, height held near target, no control freeze) before anything else is trusted.
  2. **T-pose** (a static arms-out posture reference — `tests/regression/realg/config_tpose.yaml`, which uses a grounded copy of `data/h1/standing/q_T.csv` (`tests/regression/realg/data/q_T_grounded.csv`, made by `tests/tools/ground_pose.py`; the original rests on tilted sole edges) + `data/h1/standing/contact_T.csv`; don't repoint a tracked root config) — must also still converge/stay stable. This is a *different* posture than plain standing, so it's a distinct check, not a repeat of #1.
  3. Only once both #1 and #2 pass with no regression relative to their pre-change baseline, proceed to testing the actual target task (e.g. walking).
  If a change fixes/improves the target task but breaks or degrades #1 or #2, that is a regression, not progress — fix it before calling the change done, don't trade one for the other.
- **Track cost terms individually, not just the summed total, when debugging MPC behavior.** The total cost (`computeTotalCost`) masks which specific term (posture, control, height, velocity, joint_vel, upright, balance, pelvis/feet, walk) is actually driving a divergence or improvement — log/inspect the per-term breakdown so a regression or a fix can be attributed to a specific cost term rather than inferred from the aggregate.

**Version control & deployment**
- Never `git push` (or otherwise publish commits) independently. Only push after explicit user approval.
- Wait for user confirmation at each milestone before committing.

**Documentation standards**
- After completing a task, update documentation under `docs/` to reflect the change — don't let docs drift.
- Keep documentation modular: high-level conceptual/workflow docs, deep technical docs, and the work log (`docs/work-log.md`) are separate documents, not one file.
- Documentation should reference real code (file:line or snippets), explain both concept and practical usage, and be written so a developer new to the codebase can follow it.
- Treat documentation updates as ongoing, not a one-time pass.
- **Keep `docs/work-log.md` continuously updated — this is important.** Every session that does real investigation, debugging, or implementation work should append an entry (what was done, why, what was found/changed) before wrapping up, not just at big milestones. The work log is the project's memory of *how* and *why* things happened, which git history alone doesn't capture (see the existing log's phase write-ups for the expected level of detail/citation).

**Communication**
- Never assume unstated requirements, specifications, or details — ask.
- Get explicit approval before making architectural decisions or other significant, hard-to-reverse changes.

**Dependency management**
- Never install packages/libraries (system apt packages, conda packages, pip packages, etc.) without explicit user permission first.
- If something was already installed without prior permission, disclose it immediately: what was installed, why it seemed needed, and ask whether to keep or remove it.

**Privilege & capability limitations**
- If a task needs privileges the agent doesn't have (e.g. passwordless `sudo`), say so immediately — don't try to work around it or leave it unmentioned.
- Explain what needs the elevated privilege, why, and give the user exact step-by-step manual commands to run themselves.
- Record those same manual steps here in AGENTS.md (see "Known privilege limitations on this machine" below) so future sessions don't have to rediscover the same blocker.

### Known privilege limitations on this machine

- **No passwordless `sudo`** in the dev environment used for this project (checked via `sudo -n true` → "a password is required"). This blocks any `apt-get install` step. System toolchain (`gcc`/`g++` 11.4.0, `cmake` 3.22.1, `python3`, `git`, `curl`, `wget`) is already present, but the Linux-build system dependencies the README/CI call for are not, and an agent session cannot install them itself:
  ```bash
  sudo apt update
  sudo apt install -y build-essential cmake pkg-config git \
      libgl1-mesa-dev libglu1-mesa-dev mesa-common-dev \
      libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev \
      libglfw3-dev liburdfdom-dev libboost-all-dev xvfb
  ```
  The user must run this (or grant sudo access) manually before an agent can `cmake --build` on Linux. Miniconda itself and `conda env create -f environment.yml` do **not** need sudo (they install under `$HOME`), so an agent can proceed with those steps once the user says to.

## What this project is

A C++ humanoid-robot Model Predictive Control (MPC) stack built on **MuJoCo** physics, with reference architecture borrowed from DeepMind's **MuJoCo MPC (MJPC)**. Two independent, non-interacting control pipelines live in the same repo:

1. **iLQR pipeline** (`humanoid_mpc` executable) — the actively-developed, primary pipeline. Iterative LQR with MuJoCo finite-difference linearization (`mjd_transitionFD`), a residual/robust-norm cost model, and symbolic (Pinocchio + CasADi) cost derivatives. This is what almost all recent work targets.
2. **NLP pipeline** (`nlp_mpc` executable) — direct trajectory optimization via IPOPT/CasADi. Built early on, structurally clean, but essentially frozen — it has not received the tuning/feature work the iLQR side has. Treat it as a separate, lower-priority codebase unless asked to work on it specifically.

Validated capability today: **stable standing**, **T-pose** and **0.3 m/s push recovery** at real gravity (dt 0.01) on Unitree H1 (primary), standing on Unitree G1, and **walking on H1** at 0.10–0.6 m/s (line-foot model `scene_linefeet.xml`, generated reference; see `docs/walking.md`). With the Phase 35 E robustness options it also walks under a 10 ms control delay, ±10 % mass, 60 % friction and velocity sensor noise in the realism harness (`plant:` config). Open: hard landings, half of sideways pushes, base-position noise above ~1 mm, and ~0.22 s of computation per 10 ms step (9 threads). DeepMind's `dm_control` humanoid model is wired up but not yet stably tuned.

Read `docs/Report - Telekinesis.md` for the full mathematical write-up (finite-horizon iLQR derivation, cost/norm framework, architecture diagram, results, limitations) and `docs/work-log.md` for a chronological account of how the project got here. **`docs/` is gitignored**, but `docs/work-log.md`, `docs/walking.md` and the report are force-added and tracked — add new docs with `git add -f`.

## Build & run

Everything is driven through a single conda environment (`environment.yml`, env name `humanoid-mpc`) that provides MuJoCo, Pinocchio, CasADi, Eigen, yaml-cpp, GLFW — conda must be active before any CMake configure/build or the C++/Python deps won't resolve.

```bash
conda activate humanoid-mpc
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)

./build/humanoid_mpc                 # default config.yaml (currently = H1, q_1foot.csv reference)
./build/humanoid_mpc config_h1.yaml   # explicit H1 config
./build/humanoid_mpc config_g1.yaml   # G1
./build/humanoid_mpc config_dm.yaml   # DeepMind humanoid

./build/nlp_mpc                       # NLP pipeline (separate binary, own config in nlp_config.hpp defaults)
```

Visualization/analysis (Python, same conda env):
```bash
python simulate.py            # MuJoCo viewer replay of results/q_optimal.csv (auto-picks model by nq)
python plotter.py              # tracking/error plots from results/*.csv
python get_contacts.py         # derive a contact_schedule.csv from a q_ref.csv via MuJoCo contact detection
```

Profiling build (near-zero overhead when off, so leave off unless timing something):
```bash
cmake -B build -DENABLE_PROFILING=ON
```

There is no test suite in CI. Validation is (a) the unit/integration tests under `tests/ilqr/` (`test_linearize_fd`, `test_upright_gradient`, `test_cost_gradient_consistency`, `test_mpc_step`, `test_actuator_control_reference`, `test_parallel_solver`, `test_plant`; build them and run each from the repo root; plus `python tests/tools/test_evaluate_run.py` for the run evaluator, and `bash tests/regression/parallel/check_bit_identical.sh` after touching anything the solver threads run — it checks 1 vs N threads give byte-identical runs), and (b) the **real-gravity regression suite**, which runs standing 5 s/10 s, T-pose and 0.3 m/s X/Y pushes and judges each run with `tests/tools/evaluate_run.py` (tilt, height, drift, foot slip/lift — the solver's own success flag stays true for a fallen robot):
```bash
bash tests/regression/realg/run_suite.sh build   # ~10 min (multithreaded solver); exit 0 = all pass
```
The first unit test, added in the session documented at `docs/work-log.md` Phase 15:
```bash
cmake --build build --target test_linearize_fd
./build/test_linearize_fd   # run from repo root (loads robots/h1_description/mjcf/scene.xml by a relative path)
```
It only depends on MuJoCo + Eigen (`RobotUtils` has no Pinocchio/CasADi dependency), checks `RobotUtils::linearizeDynamicsFD`'s output dimensions and cross-validates it against MuJoCo's native `mjd_transitionFD` to machine precision — see Phase 15 for why that matters (a dimension/major-order mismatch there was the root cause of the standing/T-pose "zero improvement" bug). If you touch `linearizeDynamicsFD` again, rerun this before anything else.

CI (`.github/workflows/ci.yml`) only verifies the project **builds** on Ubuntu/Windows/macOS and that the Python env imports correctly — it does not run the solver or check numerical correctness. Do not assume "CI green" means "controller works"; validate behavior by actually running `humanoid_mpc` and reading the printed cost/height/drift metrics (and ideally `simulate.py` / `plotter.py`) as described in the README.

## Repo layout

```
main/humanoid_mpc.cpp     iLQR pipeline entry point (setup + sim loop + optional profiling)
main/main_nlp.cpp         NLP pipeline entry point

include/ilqr/, src/ilqr/  iLQR pipeline (the active codebase)
  robot_utils.{hpp,cpp}     MuJoCo wrapper: state pack/unpack, rollout, FD linearization,
                             reference/contact-schedule loading, constraint clamping, grav-comp
  ilqr.{hpp,cpp}            Backward pass (Riccati/LDLT), forward line search, regularization
                             schedule, per-cost-term gradient/Hessian assembly
  mpc.{hpp,cpp}             Receding-horizon orchestrator: warm start, TV-LQR feedback between
                             solves, CSV/optimal-trajectory logging
  cost.{hpp,cpp}            Residual -> weighted robust-norm cost evaluation (numeric + CasADi)
  norm.{hpp,cpp}            7 robust norm families (Quadratic/L2/L22/Cosh/SmoothAbsLoss/
                             SmoothAbs2Loss/Rectify), numeric + symbolic (CasADi) forms
  derivatives.{hpp,cpp}     `symDerivatives`: Pinocchio+CasADi symbolic gradients/Hessians for
                             every cost term (height, velocity, joint-vel, upright, balance,
                             pelvis/feet, walk), compiled once and cached
  config.{hpp,cpp}          YAML -> Config struct loader (see config.yaml as the schema example)

include/nlp/, src/nlp/    NLP pipeline (frozen/secondary)
  nlp_config.hpp             Weight/solver-option structs (defaults live in the struct, not YAML)
  sym_utils.{hpp,cpp}        All symbolic cost/dynamics/constraint expressions
  mpc_utils.{hpp,cpp}        MPC loop orchestration, contact schedule, state integration
  nlp_solver.{hpp,cpp}       IPOPT interface

include/rerun/, src/rerun/  Optional Rerun SDK telemetry (toggle: visualization.enable_rerun)

robots/                  Robot assets: h1_description/ (URDF+MJCF, Unitree H1),
                          g1_description/ (MJCF only, Unitree G1), dm_humanoid/ (MJCF,
                          DeepMind humanoid). H1 is the only one with a URDF (needed by
                          Pinocchio); G1/DM Pinocchio models are built straight from MJCF.
data/                    Reference trajectories per robot/task: q/v (pos/vel), contact
                          schedules — CSV, no header, one row per timestep
config.yaml              Currently a copy-ish of config_h1.yaml (the "default" run); the
                          repo also keeps config_h1.yaml / config_g1.yaml / config_dm.yaml
                          as the canonical per-robot configs — prefer editing/pointing at
                          those explicitly rather than the bare config.yaml when the intent
                          is robot-specific.
results/                 Generated trajectories (results/*.csv gitignored) + demo GIFs (kept)
docs/                    Report + work-log (gitignored directory — see above)
```

## How the iLQR pipeline actually behaves (vs. what the README implies)

The README is generally accurate and detailed, but treat these specific claims with care — they describe intent/history more than current `main`:

- **"BoxQP support planned"** — this refers to a real implementation that exists only on the abandoned `origin/h1_v2` branch (commit `abc8a4d`, "Replace LDLT solve with BoxQP (mju_boxQP)"), which branched off main and was **never merged**. Current `main` still solves the backward pass with plain `Quu.ldlt().solve(...)` (`src/ilqr/ilqr.cpp`) and enforces control limits by **hard clamping** in `RobotUtils::unpackControlToData` (`src/ilqr/robot_utils.cpp`), not by a constrained QP. If you want to pick up the BoxQP work, look at `abc8a4d` for a starting point rather than re-deriving it.
- **Soft constraint costs (joint/control limit penalty terms) were removed** in favor of hard clamping — see commits `3cb0552` and `f559cad`. `RobotUtils::constraintCost/constraintGradients/constraintHessians` still exist in `robot_utils.hpp/cpp` but are confirmed dead code (grep finds no call sites in `ilqr.cpp`/`mpc.cpp`/`main/humanoid_mpc.cpp`) — don't assume they run; if you need constrained costs back, you'll have to re-wire them.
- `origin/cost-refactor` is currently identical to an ancestor of `main` (no unmerged work) — don't expect to find anything new there.
- `config.yaml` (no suffix) is the file `./build/humanoid_mpc` uses with zero arguments. It's presently configured for H1 with the `q_1foot.csv` single-foot-stance reference, which differs from `config_h1.yaml`'s standing reference in a few weight/reference choices (see the two files' diff before assuming they're interchangeable "H1 defaults").

## Conventions & gotchas worth knowing before editing

- **Model-agnostic by design**: `ilqr.cpp`/`cost.cpp`/`derivatives.cpp`/`robot_utils.cpp` must not hardcode body names, joint counts, or robot-specific magic numbers — all of that comes from the YAML config (`ee_feet`, `pelvis_body_name`, `torso_body_name`, `waist_lower_body_name`, weights, norm params). If you add a new cost term or robot, follow this pattern (see README "Add a New Cost Term" / "Enable Different Robot Models" sections — those instructions are accurate).
- **Quaternion convention mismatch**: MuJoCo uses `[qw, qx, qy, qz]`; Pinocchio uses `[qx, qy, qz, qw]`. `derivatives::convertMuJoCoToPinocchio` and `get_contacts.py`'s `convert_pinocchio_to_mujoco` handle this both ways — don't hand-roll conversions elsewhere; reuse these.
- **Symbolic derivative functions are built once and cached** (`symDerivatives` constructor / `build*Functions()`), not rebuilt per MPC step — if you add a cost term, follow the existing pattern of a `build*Functions()` helper called once, not inline CasADi graph construction in the hot loop.
- **Cost norm configuration is two-part per term**: a weight in `cost_weights` and a `{type, p, q}` entry in `norm_types` (see `norm.hpp` for the `NormType` enum and formulas). Adding a weight without a matching `norm_types` entry (or vice versa) will silently use defaults — check both.
- **CMake links two executables** (`humanoid_mpc`, `nlp_mpc`) against an overlapping but not identical library set. On Linux, both need `-fvisibility=default` and `-Wl,--no-as-needed` plus explicit `urdfdom_model`/`urdfdom_world`/`console_bridge` linking — this is fragile (a CI history full of "CI fix" commits attests to it); if you touch `CMakeLists.txt`, test a clean `rm -rf build` rebuild, not just an incremental one.
- **`.gitignore` excludes `docs/`, `results/*.csv|png|jpg`, and anything matching `*test*`/`*experiment*`/`*backup*`/`analysis/`/`*examples*`/`others/`** — generated trajectories and analysis scratch work are expected to stay untracked. Don't fight this by force-adding unless the user asks.
- **QACC instability diagnostics** (`debug_qacc_enable` etc. in `ilqr_settings`) are a real, still-current debugging tool for divergence during walking experiments — see README section "4.1 Debug QACC Instability" for how to read the output; it's the fastest way to tell whether a divergence is a line-search artifact (only shows in `rollout_*` contexts) or a real instability in the accepted step (shows in `step` context).
- **Tests** live under `tests/ilqr/` (see "Build & run" above) plus the real-gravity suite `tests/regression/realg/`; note `.gitignore`'s `*test*` rule means new test files must be added with `git add -f`. Beyond those, behavior is still validated by building, running `./build/humanoid_mpc <config>`, reading the per-step cost/drift/height printout, and (for anything touching dynamics/cost/derivatives) sanity-checking with `simulate.py`/`plotter.py`. Say so explicitly if you can't actually run the simulator in your environment rather than claiming success.
- **`mjd_transitionFD`'s output is tangent-space (`2*nv+na`), not `(nq+nv)`** — differs whenever there's a floating-base quaternion joint (`nq != nv`), and MuJoCo writes it row-major, not column-major. `RobotUtils::linearizeDynamicsFD` deliberately does NOT call `mjd_transitionFD` anymore (see `docs/work-log.md` Phase 15) — it computes the FD Jacobian manually in this codebase's own raw `nq+nv` embedding instead, to stay consistent with how `derivatives.cpp`'s cost gradients and `ilqr.cpp`'s `x_err`/`K*dx` feedback already treat the state. If you're ever tempted to reach for `mjd_transitionFD` directly elsewhere in this codebase, read Phase 15 first.

## Where to go for what

| You want to... | Look at |
|---|---|
| Add/modify a cost term (iLQR) | `include/ilqr/cost.hpp`, `src/ilqr/cost.cpp`, `src/ilqr/ilqr.cpp` (`add*CostDerivatives`), `src/ilqr/derivatives.cpp` (symbolic grad/Hess), `config*.yaml` (`cost_weights`, `norm_types`) |
| Tune solver behavior (regularization, line search, FD) | `include/ilqr/ilqr.hpp`/`ilqr.cpp` (`backwardPass`, `forwardPassLineSearch`), `ilqr_settings` block in the config YAML |
| Add a new robot | `robots/<name>/`, a new `config_<name>.yaml`, reference CSVs under `data/<name>/`, `get_contacts.py` to generate a contact schedule |
| Understand the math / project history / current status | `docs/Report - Telekinesis.md`, `docs/work-log.md` |
| Change the NLP pipeline | `include/nlp/`, `src/nlp/`, `main/main_nlp.cpp` — but confirm scope with the user first, since it's not the actively-maintained pipeline |
| Run / judge / debug walking | `docs/walking.md` (pipeline, configs, evaluator checks, `cost_breakdown_horizon.csv`), QACC diagnostics (README §4.1), contact-schedule CSVs in `data/*/` |
