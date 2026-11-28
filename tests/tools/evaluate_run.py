#!/usr/bin/env python3
"""Pass/fail stability evaluation of one humanoid_mpc run (see docs/work-log.md Phase 30, Step E).

Reads the run's config YAML and its results_path (q_optimal.csv -- or q_plant.csv, the true
state, for a `plant.enabled` realism run -- plus the console log if given) and checks the metrics that matter for "the robot is actually doing the
task", rather than the solver's own success flag (which stays true even for a fallen robot):

  completion   every requested sim step produced a logged state
  tilt         max torso tilt from vertical (deg), from the base quaternion
  height       max |base z - reference base z| (m)
  drift        max horizontal base displacement from its start (m)   [static tasks only]
  foot slip    max horizontal motion of a foot while the contact schedule says it is in stance
  foot lift    max rise of a foot above its height at stance onset, while in stance
  progress     [--walk] final base x within max(--max-progress-err, 20%) of the reference's
               final base x (the robot actually travels with the reference)
  contact slip [--contact] max horizontal travel of a foot collision geom while MuJoCo reports
               it in contact (true slip: foot roll / toe-off excluded, landing slides included)
  touchdown    [--contact] max horizontal speed of a foot collision geom entering contact
  swing apex   [--gait] every completed swing phase lifts its foot by >= --min-apex-frac x
               cost_weights.gait_step_height above its lift-off height (stepping actually happens)

Usage (run from the repo root, humanoid-mpc conda env active):
    python tests/tools/evaluate_run.py <config.yaml> [--log run_log.txt] [--static]
        [--max-tilt 5] [--max-height-err 0.03] [--max-drift 0.05]
        [--max-slip 0.01] [--max-lift 0.01] [--slip-offset X Y Z]
        [--contact [--max-contact-slip 0.01] [--max-touchdown-speed 0.5]]
        [--gait [--min-apex-frac 0.5]] [--walk]

Exit code 0 = all checks pass, 1 = at least one failed, 2 = could not evaluate.
"""
import argparse
import os
import sys

import mujoco
import numpy as np
import yaml


def tilt_deg(quat_wxyz):
    """Angle (deg) between the body z-axis and world z for MuJoCo [w, x, y, z] quaternions."""
    qw, qx, qy, qz = quat_wxyz.T
    n2 = qw**2 + qx**2 + qy**2 + qz**2
    zz = (1.0 - 2.0 * (qx**2 + qy**2) / n2)
    return np.degrees(np.arccos(np.clip(zz, -1.0, 1.0)))


def load_contacts(path, n_rows):
    """Contact schedule CSV (header row, then one 0/1 column per foot). Rows past the end
    default to stance, matching RobotUtils::isStance()."""
    rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int, ndmin=2)
    out = np.ones((n_rows, rows.shape[1]), dtype=int)
    k = min(n_rows, len(rows))
    out[:k] = rows[:k]
    return out


def foot_metrics(model, q, feet, contacts, offset=None):
    """Max stance slip (xy) and lift (z) per foot, measured from each stance phase's onset.
    `offset` (foot-body frame, m) moves the measured point off the body origin, e.g. to the
    sphere-centre line of a line foot, where foot roll alone causes almost no xy motion."""
    off = np.zeros(3) if offset is None else np.asarray(offset, dtype=float)
    data = mujoco.MjData(model)
    ids = [model.body(name).id for name in feet]
    pos = np.zeros((len(q), len(ids), 3))
    for k, qk in enumerate(q):
        data.qpos[:] = qk
        mujoco.mj_kinematics(model, data)
        pos[k] = data.xpos[ids] + np.einsum("bij,j->bi", data.xmat[ids].reshape(-1, 3, 3), off)
    slip = lift = 0.0
    for f in range(len(ids)):
        onset = None
        for k in range(len(q)):
            if contacts[k, f]:
                if onset is None:
                    onset = k
                d = pos[k, f] - pos[onset, f]
                slip = max(slip, float(np.linalg.norm(d[:2])))
                lift = max(lift, float(d[2]))
            else:
                onset = None
    return slip, lift


def swing_apexes(model, q, feet, contacts):
    """Max rise of each foot above its lift-off height for every swing phase that ends (lands)
    within the run. Returns a list of (foot, start, end, rise)."""
    data = mujoco.MjData(model)
    ids = [model.body(name).id for name in feet]
    z = np.zeros((len(q), len(ids)))
    for k, qk in enumerate(q):
        data.qpos[:] = qk
        mujoco.mj_kinematics(model, data)
        z[k] = data.xpos[ids][:, 2]
    out = []
    for f in range(len(ids)):
        start = None
        for k in range(1, len(q)):
            if not contacts[k, f] and contacts[k - 1, f]:
                start = k
            elif contacts[k, f] and not contacts[k - 1, f] and start is not None:
                out.append((f, start, k, float(z[start:k, f].max() - z[start - 1, f])))
                start = None
    return out


def contact_geom_metrics(model, q, feet, dt, pen_tol=1e-4):
    """Ground-truth foot slip from MuJoCo's own contacts (docs/work-log.md Phase 35).

    For every colliding geom of the foot bodies, per continuous interval in which MuJoCo reports
    it in contact (penetration dist < pen_tol): the max horizontal travel of the geom centre from
    its position at contact onset ("contact slip"). Also the horizontal speed of the geom over the
    frame leading into each contact onset ("touchdown speed"). Unlike foot_metrics(), foot roll and
    toe-off (a geom lifting while the schedule still says stance) do not count as slip, and a foot
    sliding as it lands does. Returns (slip, touchdown_speed, (body, t_onset) of the worst slip)."""
    data = mujoco.MjData(model)
    bodies = {model.body(name).id for name in feet}
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies
             and (model.geom_contype[g] or model.geom_conaffinity[g])]
    pos = np.zeros((len(q), len(geoms), 3))
    on = np.zeros((len(q), len(geoms)), dtype=bool)
    col = {g: j for j, g in enumerate(geoms)}
    for k, qk in enumerate(q):
        data.qpos[:] = qk
        mujoco.mj_forward(model, data)
        pos[k] = data.geom_xpos[geoms]
        for c in data.contact[:data.ncon]:
            if c.dist < pen_tol:
                for g in (c.geom1, c.geom2):
                    if g in col:
                        on[k, col[g]] = True
    slip, speed, where = 0.0, 0.0, None
    for j, g in enumerate(geoms):
        k = 0
        while k < len(q):
            if not on[k, j]:
                k += 1
                continue
            s = k
            while k < len(q) and on[k, j]:
                k += 1
            d = float(np.linalg.norm(pos[s:k, j, :2] - pos[s, j, :2], axis=1).max())
            if d > slip:
                slip, where = d, (model.body(model.geom_bodyid[g]).name, s * dt)
            if s > 0:
                speed = max(speed, float(np.linalg.norm(pos[s, j, :2] - pos[s - 1, j, :2])) / dt)
    return slip, speed, where


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--log", help="console log of the run (counts solver failures / NaNs)")
    ap.add_argument("--static", action="store_true", help="static task: also check base drift")
    ap.add_argument("--max-tilt", type=float, default=5.0)
    ap.add_argument("--max-height-err", type=float, default=0.03)
    ap.add_argument("--max-drift", type=float, default=0.05)
    ap.add_argument("--max-slip", type=float, default=0.01)
    ap.add_argument("--max-lift", type=float, default=0.01)
    ap.add_argument("--slip-offset", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="measure slip/lift at this foot-frame point instead of the body origin "
                         "(line feet: 0 0 -0.05, the sphere-centre line)")
    ap.add_argument("--contact", action="store_true",
                    help="also check slip of the foot collision geoms while MuJoCo reports them in "
                         "contact, and their touchdown speed (true slip; insensitive to foot roll)")
    ap.add_argument("--max-contact-slip", type=float, default=0.01)
    ap.add_argument("--max-touchdown-speed", type=float, default=0.5, help="m/s, horizontal")
    ap.add_argument("--gait", action="store_true", help="stepping task: also check swing apexes")
    ap.add_argument("--min-apex-frac", type=float, default=0.5)
    ap.add_argument("--walk", action="store_true", help="walking task: check forward progress")
    ap.add_argument("--max-progress-err", type=float, default=0.15)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    res = _find_key(cfg, "results_path")
    if res is None:
        print("cannot evaluate: no results_path in config")
        return 2
    # A realism-test run (config `plant.enabled`, docs/work-log.md Phase 35 Phase D) logs the
    # plant's TRUE state to q_plant.csv; q_optimal.csv then holds the (noisy) measured states.
    qfile = os.path.join(res, "q_plant.csv")
    if (cfg.get("plant") or {}).get("enabled") and os.path.exists(qfile):
        print(f"  (judging the plant's true state: {qfile})")
    else:
        qfile = os.path.join(res, "q_optimal.csv")
    if not os.path.exists(qfile):
        print(f"cannot evaluate: {qfile} not found")
        return 2
    q = np.loadtxt(qfile, delimiter=",", skiprows=1, ndmin=2)[:, 2:]
    steps = int(cfg["mpc"]["sim_steps"])
    ref = np.loadtxt(cfg["reference_trajectory"]["q_ref"], delimiter=",", ndmin=2)
    ref_z = ref[np.minimum(np.arange(len(q)), len(ref) - 1), 2]

    model = mujoco.MjModel.from_xml_path(cfg["robot"]["model_path"])
    feet = [cfg["robot"]["ee_feet"]["left_feet_ee"], cfg["robot"]["ee_feet"]["right_feet_ee"]]
    contacts = load_contacts(cfg["reference_trajectory"]["contact_schedule"], len(q))

    tilt = tilt_deg(q[:, 3:7])
    height_err = np.abs(q[:, 2] - ref_z)
    drift = np.linalg.norm(q[:, :2] - q[0, :2], axis=1)
    slip, lift = foot_metrics(model, q, feet, contacts, args.slip_offset)

    fails = nans = 0
    if args.log and os.path.exists(args.log):
        text = open(args.log).read()
        fails = text.count("MPC failed at step")
        nans = text.count("NaN")

    checks = [
        ("completion", len(q) >= steps, f"{len(q)}/{steps} steps"),
        ("tilt", tilt.max() <= args.max_tilt, f"max {tilt.max():.2f} deg (<= {args.max_tilt})"),
        ("height", height_err.max() <= args.max_height_err,
         f"max err {height_err.max():.4f} m (<= {args.max_height_err})"),
        ("foot slip", slip <= args.max_slip, f"max {slip:.4f} m (<= {args.max_slip})"),
        ("foot lift", lift <= args.max_lift, f"max {lift:.4f} m (<= {args.max_lift})"),
        ("no NaN", nans == 0, f"{nans} NaN mentions in log"),
    ]
    if args.gait:
        h = float(_find_key(cfg, "gait_step_height") or 0.05)
        sw = swing_apexes(model, q, feet, contacts)
        need = args.min_apex_frac * h
        low = [a for a in sw if a[3] < need]
        detail = (f"{len(sw)} swings, min apex {min(a[3] for a in sw):.4f} m (>= {need:.3f})"
                  if sw else "no completed swing phase")
        checks.append(("swing apex", bool(sw) and not low, detail))
    if args.contact:
        dt = float(cfg["mpc"].get("dt", 0.01))
        cslip, tds, where = contact_geom_metrics(model, q, feet, dt)
        at = f" ({where[0]} contact at {where[1]:.2f} s)" if where else ""
        checks.append(("contact slip", cslip <= args.max_contact_slip,
                       f"max {cslip:.4f} m (<= {args.max_contact_slip}){at}"))
        checks.append(("touchdown", tds <= args.max_touchdown_speed,
                       f"max horizontal speed {tds:.2f} m/s (<= {args.max_touchdown_speed})"))
    if args.walk:
        ref_x = ref[min(len(q), len(ref)) - 1, 0]
        tol = max(args.max_progress_err, 0.2 * abs(ref_x - ref[0, 0]))
        err = abs(q[-1, 0] - ref_x)
        checks.append(("progress", err <= tol,
                       f"base x {q[-1, 0]:+.3f} vs reference {ref_x:+.3f} m (|err| {err:.3f} <= {tol:.3f})"))
    if args.static:
        checks.append(("drift", drift.max() <= args.max_drift,
                       f"max {drift.max():.4f} m (<= {args.max_drift})"))

    ok = all(c[1] for c in checks)
    name = os.path.basename(args.config)
    for label, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label:11s} {detail}")
    print(f"{name}: {'PASS' if ok else 'FAIL'} (solver-reported failures: {fails}; "
          f"final tilt {tilt[-1]:.2f} deg, final base xy ({q[-1, 0]:+.3f}, {q[-1, 1]:+.3f}))")
    return 0 if ok else 1


def _find_key(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for v in node.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


if __name__ == "__main__":
    sys.exit(main())
