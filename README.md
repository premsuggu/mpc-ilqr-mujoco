[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/premsuggu/mpc-ilqr-mujoco)

# Humanoid Model Predictive Control (MPC) with iLQR

A cross-platform implementation of Model Predictive Control for humanoid robots using MuJoCo physics simulation and iterative Linear Quadratic Regulator (iLQR) optimization.

## 🎬 What the MPC Produces

### Walking at 0.5 m/s — Unitree H1, real gravity

<p align="center">
  <img src="results/walk_h1.gif" width="720" alt="Unitree H1 walking at 0.5 m/s, every joint torque computed online by the iLQR MPC">
  <br>
  <em>All 19 joint torques are optimized online by the iLQR MPC every 10 ms (0.7 s look-ahead, full MuJoCo contact
  dynamics), tracking a kinematic gait reference; nothing is played back open-loop. Rendered from the run below.</em>
</p>

| Run (10 s, config `tests/investigation/walking/config_h1_linefeet_walk_v050.yaml`) | |
|---|---|
| Distance walked | 4.10 m (reference 4.19 m) |
| Gait | 30 cm steps every 0.6 s (0.2 s double / 0.4 s single support), 14 steps, foot lift ≥ 4.3 cm |
| Torso tilt (max) | 3.0° |
| Pelvis height error (max) | 1.8 cm |
| Foot slip while in contact (max) | 7.4 mm |
| Computation | ~0.22 s per 10 ms control step on 9 threads (the GIF is a replay at real-time speed, not computed live) |

### Balance — T-pose

<p align="center">
  <img src="results/T_h1.gif" width="560" alt="Unitree H1 holding an arms-out T-pose under MPC">
  <br>
  <em>Holding an arms-out posture at real gravity: the shifted mass is balanced by the same MPC (capture-point balance, stance-foot anchoring).</em>
</p>

## ✅ Current Results (Unitree H1, real gravity, 10 ms control step)

| Task | Status |
|---|---|
| Standing, T-pose, 0.3 m/s push recovery | ✅ stable (regression suite: `tests/regression/realg/`) |
| Walking 0.10 – 0.6 m/s | ✅ 10 s runs, torso tilt ≤ 3.9°; 0.5 m/s for 20 s covers 9.1 m and survives kicked starts |
| Walking 0.7 m/s | ⚠️ walks, but tilt (5.5°) and height error are just over the bars |
| Walking under realistic conditions (0.5 m/s, robot ≠ planner model) | ✅ 10 ms control delay, +10 % mass, 60 % floor friction, velocity sensor noise (3/3 seeds) |
| Sideways push while walking (150 N × 0.1 s) | ⚠️ survived in 3 of 6 timings/directions |
| Base-position sensor noise | ⚠️ ~1 mm tolerated, 2 mm still makes it fall |
| Soft landings | ⚠️ a few steps per run land with the foot moving sideways at 1–4 m/s |
| Real time | ⚠️ ~0.22 s of computation per 10 ms step with 9 threads (~20x slower than real time) |

Walking uses a **line-foot** H1 model (`robots/h1_description/mjcf/scene_linefeet.xml`: two spheres per foot, as in Zhang et al.; H1 has no ankle roll) and a generated reference gait (`tests/tools/make_gait_ref.py`). How to run, judge and debug walking: [`docs/walking.md`](docs/walking.md); how we got here: [`docs/work-log.md`](docs/work-log.md).

## 🚀 Features

- **DeepMind MJPC Alignment**: Implements exact cost functions, robust norms, and optimization algorithms from DeepMind's MJPC
- **iLQR Solver**: Iterative Linear Quadratic Regulator with warm-start, line search, and regularization adaptation
- **Advanced Cost Functions**: 7 robust norm types (Quadratic, L2, L22, Cosh, SmoothAbsLoss, SmoothAbs2Loss, RectifyLoss)
- **Model Linearization**: Finite-difference dynamics Jacobians from MuJoCo (forward differences in the solver's own state embedding)
- **Multithreaded Solver**: Linearization, cost derivatives and line search run in parallel (`ilqr_settings.num_threads`, default all cores), with results byte-identical to single-threaded
- **Walking**: Swing-foot gait and foot-placement costs, capture-point balance, stance-foot anchoring; walks 0.1–0.6 m/s
- **Realism Tests**: Optional separate plant model (`plant:` config section) with mass/friction mismatch, sensor noise, control delay and pushes
- **Robust MPC Options**: Closed-loop warm start (`ilqr_settings.warm_start_feedback`), delay compensation (`mpc.delay_compensation_steps`), and per-step solver diagnostics (`solver_stats.csv`)
- **Quaternion-Aware**: Proper quaternion normalization and manifold-aware differentiation
- **Hard Constraints**: Control limit handling via clamping (BoxQP support planned)
- **Symbolic Derivatives**: CasADi-based cost derivatives for numerical stability
- **Configuration-Driven**: All parameters and costs controlled via `config.yaml` - no code changes needed
- **MPC Speed**: ~0.22 s per 10 ms control step on 9 threads for walking (~20x slower than real time)
- **Cross-platform**: Windows, Linux, macOS
- **Performance Profiling**: Optional compile-time profiling with zero overhead when disabled
- **Visualization**: Python scripts for analysis and 3D MuJoCo viewer

## 📋 Prerequisites

- **[Miniconda](https://docs.conda.io/projects/miniconda/en/latest/)** or **[Anaconda](https://www.anaconda.com/download/)** (Required for all platforms)
- **C++ Compiler**:
  - **Linux**: GCC 9+ (install via `sudo apt install build-essential`)
  - **macOS**: Clang (install via `xcode-select --install`)
  - **Windows**: Visual Studio 2019/2022 Community with "Desktop development with C++" workload

## 🛠️ Installation

### **Linux (Ubuntu/Debian)**

```bash
# 1. Install system dependencies
sudo apt update
sudo apt install build-essential cmake git
```

```bash
# 2. Clone repository
git clone https://github.com/premsuggu/Mujoco-MPC.git
cd Mujoco-MPC
```

```bash
# 3. Create conda environment (installs all C++ and Python dependencies)
conda env create -f environment.yml
conda activate humanoid-mpc
```

```bash
# 4. Build the project
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)
```

```bash
# 5. Run MPC simulation (default config.yaml)
./build/humanoid_mpc

# Optional: run with an explicit config file
./build/humanoid_mpc config_dm.yaml
./build/humanoid_mpc config_h1.yaml
```


### **macOS**

```bash
# 1. Install Xcode Command Line Tools
xcode-select --install
```

```bash
# 2. Install Homebrew (if not already installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

```bash
# 3. Clone repository
git clone https://github.com/premsuggu/Mujoco-MPC.git
cd Mujoco-MPC
```
```bash
# 4. Create conda environment
conda env create -f environment.yml
conda activate humanoid-mpc
```
```bash
# 5. Build the project
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(sysctl -n hw.ncpu)
```
```bash
# 6. Run MPC simulation (default config.yaml)
./build/humanoid_mpc

# Optional: run with an explicit config file
./build/humanoid_mpc config_dm.yaml
./build/humanoid_mpc config_h1.yaml
```

### **Windows**

```powershell
# 1. Install Visual Studio 2022 Community Edition
# Download from: https://visualstudio.microsoft.com/vs/community/
# During installation, select "Desktop development with C++"

# 2. Install Git for Windows
# Download from: https://git-scm.com/download/win

# 3. Open Anaconda PowerShell Prompt (or Command Prompt) as Administrator
```
```powershell
# 4. Clone repository
git clone https://github.com/premsuggu/Mujoco-MPC.git
cd Mujoco-MPC
```
```powershell
# 5. Create conda environment
conda env create -f environment.yml
conda activate humanoid-mpc
```
```powershell
# 6. Build the project (using Visual Studio)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j %NUMBER_OF_PROCESSORS%
```
```powershell
# 7. Run MPC simulation (default config.yaml)
build\Release\humanoid_mpc.exe

# Optional: run with an explicit config file
build\Release\humanoid_mpc.exe config_dm.yaml
build\Release\humanoid_mpc.exe config_h1.yaml
```

**Note for Windows Users:**
- Make sure the necessary environment is created and activated before running the code. Refer to environment.yml for all dependencies.
- If `conda activate` doesn't work, use: `C:\Users\<YourUsername>\miniconda3\Scripts\activate.bat humanoid-mpc`
- Make sure Visual Studio's C++ compiler is in PATH (installation should handle this)

## 🎮 Usage & Configuration Guide

**⚠️ Important: Always activate the conda environment before running!**

### 1. Run iLQR MPC Simulation

```bash
# Activate environment
conda activate humanoid-mpc

# Run iLQR-based MPC (uses config.yaml by default)
./build/humanoid_mpc                 # Linux/macOS
build\Release\humanoid_mpc.exe      # Windows

# Walk at 0.5 m/s on the line-foot H1 (see docs/walking.md; ~4 min for 10 s on 9 threads)
mkdir -p tests/investigation/walking/results_linefeet_walk_v050
./build/humanoid_mpc tests/investigation/walking/config_h1_linefeet_walk_v050.yaml
python tests/tools/evaluate_run.py tests/investigation/walking/config_h1_linefeet_walk_v050.yaml --gait --walk --contact

# Run with explicit config (recommended when switching robot/task)
./build/humanoid_mpc config_dm.yaml  # DeepMind humanoid
./build/humanoid_mpc config_h1.yaml  # H1
```

The executable accepts an optional config path argument:

```bash
./build/humanoid_mpc <path-to-config.yaml>
```

**Output (example):**
```
Configuration loaded successfully from config_h1.yaml
Model loaded successfully:
  Left foot: 'left_ankle_link' (body ID 6)
  Right foot: 'right_ankle_link' (body ID 11)
...
FD parameters set: tolerance=1e-6, mode=centered
Step 0/50 | Cost: 22.2642 | (X,Y,Z): (0,0,1.0432) m | Control range: [-0.314, 0.314]
Step 1/50 | Cost: 22.5853 | (X,Y,Z): (0.00001, 0.00001, 1.04345) m | Control range: [-0.314, 0.314]
...
Step 49/50 | Cost: 117.736 | (X,Y,Z): (0.00336, -0.00005, 1.03927) m
Simulation completed in 18981 ms
Average step time: 379.62 ms
```

**Key metrics:**
- **XY drift**: Position error in world frame (target: < 0.2m for standing)
- **Height**: Torso z-position (target: 1.282m)
- **Cost**: Weighted sum of all residual terms
- **Control range**: Min/max actuator torques applied

### 2. Configure Cost Functions

All cost configuration happens in YAML files (for example `config.yaml`, `config_dm.yaml`, `config_h1.yaml`) - no code changes needed!

#### **2.1 Cost Weights**

```yaml
mpc:
  cost_weights:
    # Standing task configuration
    W_height: 100.0          # Penalize height deviation (100.0 = strict)
    W_vel: 10.0              # Penalize base XY velocity
    W_joint_vel: 0.01        # Penalize per-joint velocity
    w_balance: 50.0          # Capture point distance penalty
    W_pelvis_feet: 1.0       # Alignment penalty (walk task)
    W_walk: 0.0              # Forward velocity goal (for walking)
    W_upright: 5.0           # Orientation penalty
    control:
      R_control: 0.025       # Control effort penalty
    posture:
      weight: 0.0            # Joint angle tracking (disabled for standing)
```

**How to adjust:**
- **Increase weight** → Optimizer prioritizes that constraint more
- **Decrease weight** → Optimizer relaxes that constraint
- **Set to 0** → Constraint disabled

**Example: Reduce height drop**
```yaml
W_height: 200.0  # Was 100.0 → Increase to maintain height
```

**Example: Allow more drifting**
```yaml
w_balance: 25.0  # Was 50.0 → Reduce for less strict balance
```

#### **2.2 Cost Norm Types**

Each cost term uses a **robust norm function** for stability. Available types:

| Type | Name | Formula | Good For |
|------|------|---------|----------|
| 0 | Quadratic | `rᵀr` | Standard least squares |
| 1 | L22 | `((rᵀr)^(q/2) + p^(2q))^(1/(2q)) - p` | Smooth transitions |
| 2 | L2 | `√(rᵀr + p²) - p` | Outlier rejection |
| 3 | Cosh | `Σᵢ p²·(cosh(rᵢ/p) - 1)` | Smooth everywhere |
| 6 | SmoothAbsLoss | `Σᵢ (√(rᵢ² + p²) - p)` | Robust, smooth |
| 7 | SmoothAbs2Loss | `Σᵢ ((|rᵢ|^q + p^q)^(1/q) - p)` | Power-law robustness |
| 8 | Rectify | `Σᵢ p·log(1 + exp(rᵢ/p))` | One-sided penalty |

**Configuration example:**
```yaml
mpc:
  norm_types:
    # Height: smooth transition, outlier-robust
    height:
      type: 6              # SmoothAbsLoss
      p: 0.1               # Smooth threshold
      q: 1.0               # Not used for this type
    
    # Control: smooth overal penalty
    control:
      type: 3              # Cosh
      p: 0.3               # Smoothing parameter
      q: 1.0               # Not used
    
    # Balance: capture point distance
    balance:
      type: 6              # SmoothAbsLoss
      p: 0.1
      q: 1.0
    
    # Velocity: standard quadratic
    velocity:
      type: 0              # Quadratic
      p: 0.0
      q: 1.0
```

**How to change norm behavior:**

**Make penalty harsher (quadratic for large errors, linear for small):**
```yaml
height:
  type: 2       # L2
  p: 0.05       # Smaller p → sharper transition to linear
```

**Make penalty smoother (quadratic everywhere):**
```yaml
height:
  type: 0       # Quadratic: rᵀr
  p: 0.0
```

**Make penalty one-sided (only penalize negative errors):**
```yaml
pelvis_feet:
  type: 8       # Rectify: if r>0, cost ≈ p·r; if r<0, cost ≈ p·(r²/2p)
  p: 0.1
```

### 3. Tune iLQR Solver Parameters

```yaml
mpc:
  ilqr_settings:
    # Convergence control
    max_iterations: 10                  # Max iLQR iterations per step
    tolerance: 1.0e-4                   # Cost improvement threshold
    convergence_threshold: 1.0e-8       # Final stop criterion
    
    # Regularization (trust region method)
    reg_min: 1.0e-6                     # Minimum regularization λ_min
    reg_max: 1.0e6                      # Maximum regularization λ_max
    reg_increase_factor: 10.0           # λ := λ·10 on failure
    reg_decrease_factor: 10.0           # λ := λ/10 on success
    
    trust_region_good: 0.5              # Decrease λ if improvement > 50%
    trust_region_poor: 0.25             # Increase λ if improvement < 25%
    
    # Line search (log-scale step sizes)
    num_line_search_steps: 30           # Number of step size candidates
    min_linesearch_step: 1.0e-3         # Minimum step size α_min
    line_search_tolerance: 1.0e-6       # Line search precision
    
    # Finite difference (for fallback; we use mjd_transitionFD)
    fd_tolerance: 1.0e-6                # ε for FD Jacobians
    fd_mode: 1                          # 1=centered, 0=forward differences
```

**How to tune:**

**Solver too slow?** → Reduce iterations or increase line search tolerance
```yaml
max_iterations: 5                  # Was 10
line_search_tolerance: 1.0e-4      # Was 1.0e-6 (fewer line search checks)
```

**Solver diverging?** → Increase minimum regularization or decrease trust region thresholds
```yaml
reg_min: 1.0e-4                    # Was 1.0e-6 (more damping)
trust_region_poor: 0.1             # Was 0.25 (more conservative)
```

**Solver too conservative** (small steps, convergence issues)? → Decrease regularization bounds
```yaml
reg_max: 1.0e3                     # Was 1.0e6 (less max damping)
trust_region_good: 0.3             # Was 0.5 (faster to decrease λ)
```

### 4. Visualize Results in 3D

```bash
# Activate environment
conda activate humanoid-mpc

# Launch MuJoCo viewer with optimal trajectory
python simulate.py

# Useful explicit modes
python simulate.py --config config_h1.yaml
python simulate.py --traj results/q_optimal.csv
python simulate.py --config config_h1.yaml --traj results/q_optimal.csv
python simulate.py --model robots/h1_description/mjcf/scene.xml --traj results/q_optimal.csv
```

This opens an interactive 3D viewer showing the robot executing the MPC trajectory.
`simulate.py` now auto-selects a model that matches trajectory dimension (`nq`) to avoid common H1/DM mismatch errors.

**WSL2 (WSLg):** if the viewer fails with `EGL: Failed to get EGL display`, GLFW picked the Wayland backend; run it on X11 instead:
```bash
WAYLAND_DISPLAY= python simulate.py --traj tests/investigation/walking/results_linefeet_walk_v050/q_optimal.csv
```

**Render a GIF** (as for the walking demo above; offscreen, Pillow only):
```bash
WAYLAND_DISPLAY= MUJOCO_GL=glfw python tests/tools/render_gif.py \
    tests/investigation/walking/results_linefeet_walk_v050/q_optimal.csv results/walk_h1.gif \
    --start 0.5 --end 10 --width 720 --height 450 --azimuth 125 --elevation -10 --distance 3.0 --colors 256
```

### 4.1 Debug QACC Instability (NaN/Inf/Huge Warnings)

If you see warnings like:

```
WARNING: Nan, Inf or huge value in QACC at DOF 0. The simulation is unstable.
```

use the built-in instability diagnostics to print the exact offending rollout state.

```bash
# In config_h1.yaml (or your active config file), set:
# mpc.ilqr_settings.debug_qacc_enable: true
# mpc.ilqr_settings.debug_qacc_threshold: 1.0e4
# mpc.ilqr_settings.debug_qacc_max_logs: 20

./build/humanoid_mpc config_h1.yaml
```

Example debug line:

```
[INSTABILITY DEBUG] context=rollout_mj_forward time=0.26 ncon=9 dof=22 qacc=11077 qvel=-124.5 qpos=-4.48 ctrl_range=[-60.1, 121.5] base_xyz=[0.016, -0.294, 1.172]
```

How to read it:
- `context`: where it happened (`rollout_mj_forward`, `rollout_mj_step`, or `step`)
- `dof`: unstable velocity DOF index
- `qacc`, `qvel`, `qpos`: acceleration/velocity/position at that DOF
- `ctrl_range`: min/max control in that candidate rollout
- `base_xyz`: floating base pose when instability appears

Important interpretation:
- If instability appears mostly in `rollout_*` contexts but not in `step`, the accepted MPC trajectory is typically fine and only some trial line-search candidates are unstable.
- If instability appears in `step`, your executed control/state is unstable and needs stronger damping/tighter limits.

Typical mitigation knobs (in `config_h1.yaml`):
- Increase control penalty: `R_control` (reduces aggressive torques)
- Increase damping: `reg_min`, `quu_regularization`
- Reduce line search aggressiveness: `num_line_search_steps`
- Prefer more robust linearization if needed: `fd_mode` (0 forward, 1 centered)

### 5. Plot Performance Metrics

```bash
# Generate trajectory analysis plots
python plotter.py
```

**Generated files:**
- `results/q_optimal.csv` - State trajectory (q, v)
- `results/u_optimal.csv` - Control sequence (torques)
- `results/humanoid_tracking_comparison.png` - Trajectory plots
- `results/humanoid_tracking_errors.png` - Error analysis

### 6. Enable Performance Profiling

```bash
# Build with profiling
cmake -B build -DENABLE_PROFILING=ON
cmake --build build --config Release -j$(nproc)

# Run to see detailed timing
./build/humanoid_mpc

# Or profile a specific config
./build/humanoid_mpc config_h1.yaml
```

**Profiling output example:**
```
=== Performance Profiling ===
--- Timing Summary ---
Function               Calls   Total(ms)     Avg(ms)     Min(ms)     Max(ms)
MPC_stepOnce              50    9000.00      180.00      150.00      250.00
iLQR_solve                50    8950.00      179.00      149.00      249.00
iLQR_linearization       100      200.00        2.00        1.50        3.00
iLQR_backwardPass        100      100.00        1.00        0.80        1.50
iLQR_lineSearch          150       50.00        0.33        0.10        1.00

--- Memory Summary ---
Initial: 405.00 MB
Peak:    410.00 MB
Final:   410.00 MB
```

**Key metrics:**
- **MPC_stepOnce**: Total time for one control step
- **iLQR_solve**: Optimization time (multiple iterations)
- **iLQR_linearization**: Computing Jacobians with `mjd_transitionFD`
- **iLQR_backwardPass**: Riccati recursion for gains K, k
- **iLQR_lineSearch**: Forward rollout testing different step sizes

## 📊 Project Structure

This project implements **two separate MPC pipelines**:
1. **iLQR-based MPC** (`humanoid_mpc`) - Fast gradient-based optimization
2. **NLP-based MPC** (`nlp_mpc`) - Direct trajectory optimization using IPOPT

```
mujoco_mpc/
├── main/
│   ├── humanoid_mpc.cpp          # iLQR pipeline entry point
│   └── main_nlp.cpp              # NLP pipeline entry point
├── include/
│   ├── ilqr/                     # iLQR MPC implementation
│   │   ├── robot_utils.hpp       # MuJoCo wrapper + dynamics
│   │   ├── ilqr.hpp              # iLQR solver algorithm
│   │   ├── mpc.hpp               # MPC orchestrator with warm-start
│   │   ├── derivatives.hpp       # Symbolic differentiation (Pinocchio+CasADi)
│   │   ├── cost.hpp              # Residual-based cost function interface
│   │   ├── norm.hpp              # Robust norm types (7 types: Quadratic, L22, L2, Cosh, SmoothAbsLoss, SmoothAbs2Loss, Rectify)
│   │   └── config.hpp            # YAML configuration loader
│   └── nlp/                      # NLP MPC implementation (best practices)
│       ├── nlp_config.hpp        # Configuration structs (weights, options)
│       ├── nlp_utils.hpp         # Utilities (CSV I/O, Pinocchio helpers)
│       ├── sym_utils.hpp         # Symbolic expressions (costs, dynamics, constraints)
│       ├── mpc_utils.hpp         # MPC orchestration (References, ContactSchedule, loop)
│       └── nlp_solver.hpp        # IPOPT solver interface
├── src/
│   ├── ilqr/                     # iLQR implementation files
│   │   ├── robot_utils.cpp       # Robot state management + rollout
│   │   ├── ilqr.cpp              # iLQR optimization algorithm
│   │   ├── mpc.cpp               # MPC control loop
│   │   ├── derivatives.cpp       # CoM + end-effector derivatives
│   │   ├── cost.cpp              # Cost residual computation (8 cost terms)
│   │   ├── norm.cpp              # Norm function implementations (numerical + symbolic)
│   │   └── config.cpp            # Configuration parser
│   └── nlp/                      # NLP implementation files
│       ├── nlp_utils.cpp         # Utility implementations
│       ├── sym_utils.cpp         # Symbolic expression building
│       ├── nlp_solver.cpp        # IPOPT solver setup and callbacks
│       └── mpc_utils.cpp         # MPC loop orchestration
├── robots/
│   └── h1_description/           # Unitree H1 robot URDF/MJCF files
│       ├── urdf/h1.urdf          # Robot model for Pinocchio
│       └── mjcf/scene.xml        # MuJoCo simulation scene
├── data/
│   ├── q_standing.csv            # Standing reference trajectory
│   ├── v_standing.csv            # Standing reference velocities
│   ├── q_ref.csv                 # Original walking reference (unused)
│   ├── v_ref.csv
│   └── h1/stepping/              # Generated gaits: in place, 0.10/0.15/0.5/0.6 m/s walks
├── results/                      # Generated simulation results
│   ├── q_optimal.csv             # Optimal state trajectory
│   ├── u_optimal.csv             # Optimal control sequence
│   ├── walk_h1.gif               # Walking demo (0.5 m/s, rendered with tests/tools/render_gif.py)
│   └── T_h1.gif, stands.gif      # Standing / T-pose demos
├── tests/                        # Unit tests (tests/ilqr), regression suite (tests/regression),
│                                 # tools (evaluate_run.py, make_gait_ref.py, render_gif.py)
├── config.yaml                   # iLQR pipeline configuration
├── simulate.py                   # 3D MuJoCo visualization script
├── plotter.py                    # Performance analysis plotting
├── environment.yml               # Conda environment definition
├── CMakeLists.txt                # Build configuration (builds both pipelines)
└── README.md                     # This file
```

## 🧮 Algorithm Details

### **iLQR Optimization**
- **Method**: Iterative Linear Quadratic Regulator with log-scale line search
- **Iterations**: 1 in most cases (warm-start from previous solution)
- **Convergence**: Stops when cost improvement < 1e-4
- **Regularization**: Adaptive λ ∈ [1e-6, 1e6] (control regularization on Quu)
- **Line Search**: Log-scale from 1.0 to min_step (default: 10 steps, min=1e-3)
  - Alphas generated dynamically: α = exp(log(min) + i·Δ) for i = 0...N-1
  - Tried in descending order (1.0 → min) for aggressive stepping
  - First improvement accepted (Armijo backtracking)

### **Cost Function**
Residual-based cost formulation with configurable robust norms:
```
J = Σ_t [ W_state·ρ(r_state) + W_ctrl·ρ(r_ctrl) 
        + W_com_pos·ρ(r_com_pos) + W_com_vel·ρ(r_com_vel)
        + W_ee_pos·ρ(r_ee_pos) + W_ee_vel·ρ(r_ee_vel)
        + W_upright·ρ(r_upright) + W_balance·ρ(r_balance) ]
```

**Supported Norm Types** (ρ: ℝⁿ → ℝ):
- **Quadratic**: `rᵀr` (standard least squares)
- **L22**: `((rᵀr)^(q/2) + p^(2q))^(1/(2q)) - p` (smoothed L2)
- **L2**: `√(rᵀr + p²) - p` (outlier rejection)
- **Cosh**: `Σᵢ p²·(cosh(rᵢ/p) - 1)` (smooth near zero)
- **SmoothAbsLoss**: `Σᵢ (√(rᵢ² + p²) - p)` (robust, smooth)
- **SmoothAbs2Loss**: `Σᵢ ((|rᵢ|^q + p^q)^(1/q) - p)` (power-law robustness)
- **Rectify**: `Σᵢ p·log(1 + exp(rᵢ/p))` (one-sided penalty)

Each cost term has configurable norm type and parameters (p, q) via `config.yaml`.

### **Dynamics Linearization**
- **Method**: Finite differences of MuJoCo's dynamics (A_t, B_t) + symbolic cost derivatives (CasADi + Pinocchio)
- **Jacobians**: A_t (51×51), B_t (51×19) by forward differences (eps 1e-6), one horizon node per worker thread
- **Cost Derivatives**: Symbolic computation of gradients and Hessians
  - State/Control costs: Analytical derivatives through norm functions
  - CoM costs: Pinocchio for CoM Jacobian/Hessian w.r.t. q
  - End-effector costs: CasADi automatic differentiation
- **Advantage**: Dynamics derivatives include contact; cost derivatives are exact

### **Symbolic Derivatives Architecture**
The `symDerivatives` class provides analytical derivatives for all cost terms:
- **CoM Derivatives**: Pinocchio's `getJacobianComFromRootJoint()` and `computeJointKinematicHessians()`
- **End-Effector Derivatives**: CasADi symbolic expressions with automatic differentiation
- **Norm Derivatives**: Analytical gradients/Hessians for all 7 robust norm types
- **Cost Linearization**: Symbolic lx, lu, lxx, luu, lux computed without numerical approximation

## 📚 How to Modify & Extend

### **Add a New Cost Term**

All cost terms are computed in one place: **`src/ilqr/cost.cpp`**

**Steps:**
1. Add weight to `config.yaml`:
   ```yaml
   mpc:
     cost_weights:
       W_mycost: 10.0
     norm_types:
       mycost:
         type: 0
         p: 0.0
         q: 1.0
   ```

2. Add residual computation to `cost.cpp`:
   ```cpp
   // In addMyCostDerivatives()
   Eigen::Vector3d error = current_state - reference_state;
   r.push_back(error);
   cost_term_names_.push_back("mycost");
   ```

3. Update solveForCostDerivatives() to include your term

4. Recompile: `cd build && make -j8`

5. Test: `./humanoid_mpc`

### **Change Dynamics Model**

Edit `config.yaml`:
```yaml
robot:
  model_path: "path/to/your/model.xml"
  urdf_path: "path/to/your/model.urdf"
```

The code automatically adapts to any MuJoCo/URDF model with different state and control dimensions.

### **Change Reference Trajectory**

Replace CSV files in `data/`:
```yaml
reference_trajectory:
  q_ref: "data/my_trajectory/q_ref.csv"
  v_ref: "data/my_trajectory/v_ref.csv"
  contact_schedule: "data/my_trajectory/contacts.csv"
```

CSV format (no headers):
- `q_ref`: `[qpos_0, qpos_1, ..., qpos_n]` (one row per timestep)
- `v_ref`: `[qvel_0, qvel_1, ..., qvel_n]`
- `contacts`: `[contact_flag_0, contact_flag_1]` (end-effectors)

### **Adjust Finite Difference Parameters**

These control linearization accuracy vs speed:
```yaml
ilqr_settings:
  fd_tolerance: 1.0e-6    # Epsilon for FD Jacobians (smaller = more accurate, slower)
  fd_mode: 1              # 0=forward FD, 1=centered FD (centered is more accurate)
```

**Trade-off**: 
- Smaller `fd_tolerance` → More accurate but slower
- Centered FD → Twice as slow but 4x more accurate than forward

### **Enable Different Robot Models**

Edit `config.yaml` to choose robot:
```yaml
robot:
  name: "dm_humanoid"     # Or "h1", "atlas", etc.
  model_path: "robots/dm_humanoid/humanoid.xml"
  
  # Adjust body names for your robot
  pelvis_body_name: "pelvis"
  torso_body_name: "torso"
  ee_feet:
    right_feet_ee: "foot_right"
    left_feet_ee: "foot_left"
```

The code automatically adapts to state/control dimensions and body names.

<details>
<summary><h2>🔬 NLP-Based MPC Pipeline (Uses external nlp solver and casadi for optimization)</h2></summary>

The project includes an alternative **NLP-based MPC** implementation that uses direct trajectory optimization with the IPOPT solver. This is a cleaner, more modular architecture following software engineering best practices.

### **Architecture Overview**

The NLP pipeline is organized into separate modules with clear responsibilities:

- **nlp_config.hpp**: Configuration structs (CostWeights, SolverOptions, NLPConfig)
- **nlp_utils**: Reusable utilities (CSV I/O, Pinocchio helpers)
- **sym_utils**: ALL symbolic expressions (costs + dynamics + constraints)
- **mpc_utils**: MPC orchestration (References, ContactSchedule, MPCResults, loop logic)
- **nlp_solver**: The IPOPT interface layer

### **Build & Run NLP Pipeline**

```bash
# Activate conda environment
conda activate humanoid-mpc

# Build NLP executable (already built with main build, but can rebuild separately)
cd build

# Linux/macOS:
make nlp_mpc -j8

# Windows (use cmake --build):
cmake --build . --config Release --target nlp_mpc

# Run NLP MPC
./nlp_mpc           # Linux/macOS
Release/nlp_mpc.exe # Windows
```

**Note for Windows users**: The `make` command doesn't work with Visual Studio's MSBuild system. Always use `cmake --build` instead.

### **NLP Algorithm Details**

**Method**: Direct trajectory optimization using IPOPT (Interior Point Optimizer)
- **Variables**: Full trajectory {x₀, u₀, x₁, u₁, ..., x_N}
- **Constraints**: 
  - Dynamics: x_{t+1} = f(x_t, u_t) using semi-implicit Euler integration
  - Torque limits: τ = M(q)a + C(q,v) + g(q) ≤ τ_max
- **Cost**: Quadratic tracking cost + control effort penalty
- **Solver**: IPOPT with analytical gradients from CasADi

### **Extending NLP Pipeline**

**Add custom cost term** in `sym_utils.cpp`:
```cpp
// Add to buildStageCost() function
casadi::SX custom_cost = /* your expression */;
total_cost += custom_cost;
```

**Add constraint** in `sym_utils.cpp`:
```cpp
// Add to buildDynamicsFunctions()
casadi::SX constraint = /* your constraint expression */;
constraint_fns_["my_constraint"] = casadi::Function("my_constraint", {q, v, u}, {constraint});
```

**Modify solver options** in `nlp_config.hpp`:
```cpp
struct SolverOptions {
    int max_iter = 100;  // Change IPOPT iterations
    double tol = 1e-6;   // Change convergence tolerance
    // ... add more options
};
```

</details>

## ⚙️ Configuration
All MPC parameters are defined in `config.yaml`:

### **Key Parameters**

```yaml
mpc:
  horizon: 23              # Prediction horizon (23 steps = 0.46 seconds at 50 Hz)
  dt: 0.02                 # MPC timestep (50 Hz)
  sim_steps: 50            # Number of simulation steps to run
  
  cost_weights:
    # State tracking weights (exact DeepMind MJPC values)
    Q_position_z: 5.0      # Height tracking
    Q_quat_xyz: [5.0, 5.0, 5.0]  # Orientation control
    Q_joint_pos: 0.025     # Joint posture (small regularization)
    R_control: 0.1         # Control effort penalty
    W_com_pos: 5.0         # CoM position/balance (capture point)
    W_com_vel: 0.625       # CoM velocity tracking
    W_foot: 1.0            # Foot position tracking
    W_foot_vel: 1.0        # Foot velocity tracking
    W_upright: 5.0         # Torso upright orientation
    w_balance: 5.0         # Balance cost weight
  
  # Norm types for robust cost functions (DeepMind MJPC exact values)
  # Available: quadratic (0), l22 (1), l2 (2), cosh (3), smooth_abs_2_loss (7), rectify (8)
  norm_types:
    balance:               # L22 norm (smooth near zero, quadratic growth)
      type: 1
      p: 0.02
      q: 4.0
    upright:               # L2 norm (linear growth for outliers)
      type: 2
      p: 0.01
    com_velocity:          # SmoothAbs2Loss (smooth quadratic-to-linear transition)
      type: 7
      p: 0.2
      q: 4.0
    com_position:          # SmoothAbs2Loss
      type: 7
      p: 0.1
      q: 4.0
    ee_position_foot_left:  # Rectify (one-sided penalty)
      type: 8
      p: 0.05
    ee_velocity_foot_left:  # SmoothAbs2Loss
      type: 7
      p: 0.2
      q: 4.0
  
  # iLQR solver settings
  ilqr_settings:
    max_iterations: 10                # Maximum iLQR iterations
    tolerance: 1.0e-4                 # Convergence tolerance
    initial_regularization: 1.0e-3    # Starting lambda value
    reg_min: 1.0e-6                   # Min regularization
    reg_max: 1.0e6                    # Max regularization
    reg_increase_factor: 10.0         # Lambda *= factor (poor improvement)
    reg_decrease_factor: 10.0         # Lambda /= factor (good improvement)
    trust_region_good: 0.5            # Improvement ratio threshold for "good"
    trust_region_poor: 0.25           # Improvement ratio threshold for "poor"
    
    # Log-scale line search (DeepMind MJPC style)
    num_line_search_steps: 30         # Number of alpha candidates
    min_linesearch_step: 1.0e-3       # Minimum step size (log-scale from 1.0 to min)
```


### **Reference Trajectories**

- **Standing pose**: `data/q_standing.csv` - All joints at 0° except base height (Z = 1.0432m for unitree h1)
- **Walking**: `data/h1/stepping/{q,v,contact}_walk_v0XX.csv`, generated by `tests/tools/make_gait_ref.py --speed <m/s>` for the line-foot model (see `docs/walking.md`)
- **Others**: Reference trajectories in `.h5` and `.npz` format

## 🐛 Troubleshooting

### **Build Errors**

**Problem:** `CMake Error: Could not find MuJoCo`
```bash
# Solution: Make sure conda environment is activated
conda activate humanoid-mpc

# Verify MuJoCo is installed in conda environment
conda list mujoco

# If missing, reinstall environment
conda env remove -n humanoid-mpc
conda env create -f environment.yml
```

**Problem:** `undefined reference to 'mj_forward'` (Linux)
```bash
# Solution: Rebuild from clean state
rm -rf build
conda activate humanoid-mpc
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

**Problem:** `LNK2019: unresolved external symbol` (Windows)
```powershell
# Solution: Ensure Visual Studio C++ tools are installed
# 1. Open Visual Studio Installer
# 2. Modify your installation
# 3. Check "Desktop development with C++"
# 4. Rebuild project
rmdir /s build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

### **Runtime Errors**

**Problem:** `ModuleNotFoundError: No module named 'mujoco'` (Python)
```bash
# Solution: Activate conda environment before running Python scripts
conda activate humanoid-mpc
python simulate.py
```

**Problem:** `Error: Model file not found at robots/h1_description/mjcf/scene.xml`
```bash
# Solution: Run from project root directory
cd /path/to/Mujoco-MPC
./build/humanoid_mpc  # NOT from build/ directory
```

**Problem:** `WARNING: Nan, Inf or huge value in QACC at DOF ...`

This usually indicates aggressive iLQR trial rollouts, not necessarily failure of the accepted simulation step.

```yaml
mpc:
  ilqr_settings:
    debug_qacc_enable: true
    debug_qacc_threshold: 1.0e4
    debug_qacc_max_logs: 20
```

```bash
./build/humanoid_mpc config_h1.yaml
```

If warnings persist in executed `step` context, apply these mitigations:

```yaml
mpc:
  cost_weights:
    control:
      R_control: 0.01
    W_joint_vel: 0.1
  ilqr_settings:
    reg_min: 1.0e-4
    quu_regularization: 1.0e-2
    num_line_search_steps: 12
    fd_mode: 0
```

**Problem:** Negative time values in profiling output
```bash
# This was a bug fixed - steady_clock instead of high_resolution_clock
# Solution: Make sure you have latest code
git pull origin feature/cost-terms
cmake --build build --config Release
```
<!--

### **Performance Issues**

**Problem:** MPC is too slow (>10 seconds per step)
- **Check CPU usage**: Should be near 100% for single core
- **Disable verbose output**: Set `verbose: false` in `config.yaml`
- **Reduce horizon**: Try `horizon: 20` or `horizon: 15`
- **Check compiler optimization**: Ensure `-O3` flag is active

**Problem:** High memory usage or leaks
- **Enable profiling** to track memory deltas
- **Check for large matrices**: Ensure no accidental allocations in hot loops
- **Verify Eigen usage**: Use `.noalias()` for matrix operations

### **Platform-Specific Issues**

**Linux:**
- **X11 forwarding for SSH**: Use `ssh -X` for remote visualization
- **OpenGL errors**: Install `sudo apt install libgl1-mesa-dev libglu1-mesa-dev`

**macOS:**
- **Rosetta 2 warning on M1/M2**: Ignore, everything still works
- **XQuartz required**: Install via `brew install --cask xquartz` if viewer fails

**Windows:**
- **Antivirus blocking**: Add project folder to Windows Defender exclusions
- **Path too long error**: Move project closer to C:\ drive root
-->

## 🔬 Development
### **Adding Custom Cost Terms**

Edit `src/ilqr.cpp` in `computeCostQuadratics()`:

```cpp
// Add custom cost derivative
void iLQR::addCustomCost(int t, const Eigen::VectorXd& x_ref) {
    double weight = 100.0;
    Eigen::VectorXd grad = /* your gradient */;
    Eigen::MatrixXd hess = /* your Hessian */;
    
    lx_[t] += grad;
    lxx_[t] += hess;
}
```

### **Changing Robot Model**

The system is **model-agnostic**. To add a new robot:

1. **Add your robot files** to `robots/your_robot/`
2. **Update `config.yaml`**:
   ```yaml
   robot:
     name: your_robot
     model_path: "robots/your_robot/model.xml"
     urdf_path: "robots/your_robot/robot.urdf"
     ee_feet:
       left_feet_ee: "left_foot_body_name"   # Body name in your MJCF/URDF
       right_feet_ee: "right_foot_body_name"  # Body name in your MJCF/URDF
   ```
3. **Generate reference trajectories** (q_ref.csv, v_ref.csv, contact_schedule.csv)
4. **Adjust cost weights** for your robot's dimensions (optional)

**Supported Models**:
- ✅ Unitree H1 (bodies: `left_ankle_link`, `right_ankle_link`)
- ✅ DeepMind Humanoid (bodies: `foot_left`, `foot_right`)
- ✅ Any humanoid with MuJoCo MJCF/URDF format

### **Running Tests**

```bash
# Build with profiling to verify performance
cmake -B build -DENABLE_PROFILING=ON
cmake --build build
./build/humanoid_mpc

# Check output for anomalies:
# - All times should be positive
# - Memory should be stable
```

## 📚 Dependencies

**C++ Libraries** (installed via conda):
- **MuJoCo 3.0+**: Physics simulation
- **Eigen 3.4+**: Linear algebra
- **Pinocchio 2.6+**: Robot kinematics
- **CasADi 3.6+**: Automatic differentiation
- **yaml-cpp**: Configuration parsing
- **GLFW 3.4+**: OpenGL windowing

**Python Packages** (installed via conda):
- **mujoco**: Python bindings for visualization
- **numpy, pandas**: Data handling
- **matplotlib, seaborn**: Plotting
- **pyyaml**: Config file parsing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and test thoroughly
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

This work was inspired by and references concepts from **Google DeepMind's [MuJoCo MPC (MJPC)](https://github.com/google-deepmind/mujoco_mpc)**, a general-purpose predictive control framework. While our implementation takes a different approach (specialized iLQR for humanoids with analytical derivatives), we acknowledge MJPC as a valuable reference for MPC design patterns and contact modeling strategies.

### Core Dependencies

- **[MuJoCo](https://mujoco.org/)** ([Todorov et al., 2012](https://ieeexplore.ieee.org/document/6386109)) - Advanced physics simulation engine
  ```
  @inproceedings{todorov2012mujoco,
    title={MuJoCo: A physics engine for model-based control},
    author={Todorov, Emanuel and Erez, Tom and Tassa, Yuval},
    booktitle={2012 IEEE/RSJ International Conference on Intelligent Robots and Systems},
    pages={5026--5033},
    year={2012},
    organization={IEEE}
  }
  ```

- **[Pinocchio](https://github.com/stack-of-tasks/pinocchio)** ([Carpentier et al., 2019](https://hal.science/hal-01866228)) - Rigid body dynamics library
  ```
  @inproceedings{carpentier2019pinocchio,
    title={The Pinocchio C++ library: A fast and flexible implementation of rigid body dynamics algorithms and their analytical derivatives},
    author={Carpentier, Justin and Saurel, Guilhem and Buondonno, Gabriele and Mirabel, Joseph and Lamiraux, Florent and Stasse, Olivier and Mansard, Nicolas},
    booktitle={2019 IEEE/SICE International Symposium on System Integration (SII)},
    pages={614--619},
    year={2019},
    organization={IEEE}
  }
  ```

- **[CasADi](https://web.casadi.org/)** ([Andersson et al., 2019](https://link.springer.com/article/10.1007/s12532-018-0139-4)) - Symbolic framework for automatic differentiation
  ```
  @article{andersson2019casadi,
    title={CasADi: a software framework for nonlinear optimization and optimal control},
    author={Andersson, Joel AE and Gillis, Joris and Horn, Greg and Rawlings, James B and Diehl, Moritz},
    journal={Mathematical Programming Computation},
    volume={11},
    number={1},
    pages={1--36},
    year={2019},
    publisher={Springer}
  }
  ```

- **[Eigen](https://eigen.tuxfamily.org/)** - High-performance C++ linear algebra library

### Robot Models

- **[Unitree H1](https://www.unitree.com/)** - Humanoid robot platform
- **[DeepMind Humanoid](https://github.com/google-deepmind/dm_control)** - Simulated humanoid from DM Control Suite
  ```
  @article{tunyasuvunakool2020dm_control,
    title={dm\_control: Software and tasks for continuous control},
    author={Tunyasuvunakool, Saran and Muldal, Alistair and Doron, Yotam and Liu, Siqi and Bohez, Steven and Merel, Josh and Erez, Tom and Lillicrap, Timothy and Heess, Nicolas and Tassa, Yuval},
    journal={Software Impacts},
    volume={6},
    pages={100022},
    year={2020},
    publisher={Elsevier}
  }
  ```

### Algorithmic References

- **iLQR Algorithm**: [Li & Todorov, 2004](https://ieeexplore.ieee.org/document/1389084)
  ```
  @inproceedings{li2004iterative,
    title={Iterative linear quadratic regulator design for nonlinear biological movement systems},
    author={Li, Weiwei and Todorov, Emanuel},
    booktitle={First International Conference on Informatics in Control, Automation and Robotics},
    pages={222--229},
    year={2004}
  }
  ```

- **Differential Dynamic Programming (DDP)**: [Mayne, 1966](https://www.sciencedirect.com/science/article/pii/S1474667017699666); [Jacobson & Mayne, 1970](https://www.sciencedirect.com/science/article/pii/B9780123724403500038)

### Additional Tools

- **yaml-cpp** - YAML configuration parser
- **GLFW** - OpenGL windowing and input library

## 📧 Contact

For questions or issues, please open a [GitHub Issue](https://github.com/premsuggu/Mujoco-MPC/issues).

---