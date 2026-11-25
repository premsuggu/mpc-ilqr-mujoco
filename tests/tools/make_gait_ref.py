#!/usr/bin/env python3
"""Generate a smooth stepping / walking reference for Unitree H1 by per-step inverse kinematics.

Designed for the LINE-foot model (robots/h1_description/mjcf/scene_linefeet.xml: two spheres
per foot, free to roll about the foot axis). See docs/work-log.md Phase 33 for why H1 needs it.

Gait (time step 0.01 s):
  settle  `--settle` s in double support, easing the pelvis down by `--base-dz` (bent knees)
  then    alternating [double support `--ds`][single support `--ss`], LEFT foot swings first
Task-space targets per step:
  - feet: sole line point (foot frame (0, 0, -0.07)) at its foothold; foot pitch = yaw = 0,
    roll free. Feet at y = +-`--stance-half`. A swing foot moves from its previous foothold to
    the next (min-jerk in xy) and rises z = `--h` sin(pi s).
  - CoM x: forward speed ramps (min-jerk) from 0 to `--speed` over `--ramp-steps` steps;
    footholds land under the CoM at the middle of their coming stance phase. `--speed 0` gives
    stepping in place.
  - CoM y: LIPM-like sway -A sin(theta) toward the stance foot, peaking at mid single support
    (A = `--amp`, eased in over the first step).
  - pelvis upright, height constant after settling; arms/torso held at the standing pose.
Solved with scipy least_squares (joint limits as bounds, knees >= 0.1 rad to avoid the
straight-knee branch flip), warm-started from the previous step. v = mj_differentiatePos / dt.

Usage (repo root, humanoid-mpc env):
  python tests/tools/make_gait_ref.py <out_dir> [--speed 0.0] [--total 11] ...
Writes <out_dir>/q.csv, v.csv, contact.csv (same formats as data/h1/*).
"""
import argparse
import os

import mujoco
import numpy as np
from scipy.optimize import least_squares

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DT = 0.01
SOLE = np.array([0.0, 0.0, -0.07])  # foot-frame sole line point under the ankle

m = mujoco.MjModel.from_xml_path(f"{REPO}/robots/h1_description/mjcf/scene_linefeet.xml")
d = mujoco.MjData(m)
FEET = [m.body("left_ankle_link").id, m.body("right_ankle_link").id]
LEG = list(range(7, 17))  # qpos of the 10 leg joints
LEG_JNT = [m.jnt_qposadr.tolist().index(i) for i in LEG]
LO = m.jnt_range[LEG_JNT, 0].copy()
HI = m.jnt_range[LEG_JNT, 1].copy()
for j, jid in enumerate(LEG_JNT):
    if "knee" in m.joint(jid).name:
        LO[j] = 0.1


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def kin(q):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)


def sole(b):
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ SOLE


def quat_from_rv(rv):
    a = np.linalg.norm(rv)
    return np.array([1.0, 0, 0, 0]) if a < 1e-12 else np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * rv / a])


def rv_from_quat(qt):
    s = np.linalg.norm(qt[1:])
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, qt[0]) * qt[1:] / s


Q0 = np.loadtxt(f"{REPO}/data/h1/standing/q_standing.csv", delimiter=",", ndmin=2)[0]
kin(Q0)
SOLE0 = [sole(b).copy() for b in FEET]
COM0 = d.subtree_com[1].copy()


def ik(q_prev, sole_targets, com_xy, base_z):
    def pack(p):
        q = q_prev.copy()
        q[:3] = p[:3]
        q[3:7] = quat_from_rv(p[3:6])
        q[LEG] = p[6:]
        return q

    def res(p):
        q = pack(p)
        kin(q)
        r = []
        for i, b in enumerate(FEET):
            r += list(1e3 * (sole(b) - sole_targets[i]))
            R = d.xmat[b].reshape(3, 3)
            r += [1e3 * R[2, 0], 1e3 * R[1, 0]]  # foot pitch = 0, yaw = 0; roll free
        r += list(1e3 * (d.subtree_com[1][:2] - com_xy))
        r += [3e2 * (q[2] - base_z)]
        r += list(1e2 * p[3:6])  # pelvis upright
        r += list(0.3 * (q[LEG] - Q0[LEG]))
        return np.array(r)

    p0 = np.concatenate([q_prev[:3], rv_from_quat(q_prev[3:7]), q_prev[LEG]])
    lb = np.concatenate([[-np.inf] * 6, LO])
    ub = np.concatenate([[np.inf] * 6, HI])
    sol = least_squares(res, np.clip(p0, lb + 1e-9, ub - 1e-9), bounds=(lb, ub),
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return pack(sol.x), np.abs(sol.fun[:10]).max() / 1e3, np.abs(sol.fun[10:12]).max() / 1e3


def plan(a):
    """Per-step schedule: contact flags, swing foot (-1 none), phase index/length."""
    n_ds, n_ss = int(round(a.ds / DT)), int(round(a.ss / DT))
    n_settle, n = int(round(a.settle / DT)), int(round(a.total / DT))
    contact, swing, ph_i, ph_n = [], [], [], []
    for i in range(n_settle):
        contact.append((1, 1)); swing.append(-1); ph_i.append(i); ph_n.append(n_settle)
    left = True
    while len(contact) < n:
        for i in range(n_ds):
            contact.append((1, 1)); swing.append(-1); ph_i.append(i); ph_n.append(n_ds)
        for i in range(n_ss):
            contact.append((0, 1) if left else (1, 0)); swing.append(0 if left else 1)
            ph_i.append(i); ph_n.append(n_ss)
        left = not left
    return contact[:n], swing[:n], ph_i[:n], ph_n[:n], n_settle, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=0.0, help="forward speed (m/s); 0 = in place")
    ap.add_argument("--ramp-steps", type=float, default=2.0, help="steps to reach --speed")
    ap.add_argument("--ds", type=float, default=0.2)
    ap.add_argument("--ss", type=float, default=0.4)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--total", type=float, default=11.0)
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("--amp", type=float, default=0.04)
    ap.add_argument("--stance-half", type=float, default=0.12)
    ap.add_argument("--base-dz", type=float, default=-0.08)
    a = ap.parse_args()

    contact, swing, ph_i, ph_n, n_settle, n = plan(a)
    T = a.ds + a.ss
    t_s = a.settle

    # CoM x: speed ramp then constant; y: sway
    t = (np.arange(n) + 1) * DT
    vx = a.speed * minjerk((t - t_s) / (a.ramp_steps * T))
    com_x = COM0[0] + np.cumsum(vx) * DT
    th = np.pi * (t - t_s - (a.ds + a.ss / 2) + T / 2) / T
    com_y = np.where(t <= t_s, COM0[1], COM0[1] - a.amp * minjerk((t - t_s) / T) * np.sin(th))

    def com_x_at(tt):
        return np.interp(tt, t, com_x)

    # Footholds: a swing ending at step k lands at the CoM x of the middle of its next stance
    # (landing .. next lift-off = DS + SS + DS later).
    feet_xy = [np.array([SOLE0[0][0], a.stance_half]), np.array([SOLE0[1][0], -a.stance_half])]
    sole_z = [SOLE0[0][2], SOLE0[1][2]]
    targets = np.zeros((n, 2, 3))
    cur = [feet_xy[0].copy(), feet_xy[1].copy()]
    k = 0
    while k < n:
        f = swing[k]
        if f < 0:
            for e in range(2):
                targets[k, e] = [cur[e][0], cur[e][1], sole_z[e]]
            k += 1
            continue
        start, length = k, ph_n[k]
        t_land = (start + length) * DT
        new = np.array([com_x_at(t_land + (2 * a.ds + a.ss) / 2) - (COM0[0] - SOLE0[f][0]), cur[f][1]])
        for i in range(length):
            if start + i >= n:
                break
            s_xy = minjerk((i + 1) / length)
            s_z = (i + 1) / (length + 1)
            xy = (1 - s_xy) * cur[f] + s_xy * new
            targets[start + i, f] = [xy[0], xy[1], sole_z[f] + a.h * np.sin(np.pi * s_z)]
            o = 1 - f
            targets[start + i, o] = [cur[o][0], cur[o][1], sole_z[o]]
        cur[f] = new
        k = start + length

    Q = np.zeros((n, m.nq))
    q = Q0.copy()
    for j, i in enumerate(LEG):
        q[i] = np.clip(q[i], LO[j] + 1e-6, HI[j] - 1e-6)
    worst_f = worst_c = 0.0
    for k in range(n):
        bz = Q0[2] + a.base_dz * (minjerk((k + 1) / n_settle) if k < n_settle else 1.0)
        q, ef, ec = ik(q, [targets[k, 0], targets[k, 1]], np.array([com_x[k], com_y[k]]), bz)
        worst_f, worst_c = max(worst_f, ef), max(worst_c, ec)
        Q[k] = q
    V = np.zeros((n, m.nv))
    for k in range(n - 1):
        mujoco.mj_differentiatePos(m, V[k], DT, Q[k], Q[k + 1])
    V[-1] = V[-2]

    os.makedirs(a.out, exist_ok=True)
    np.savetxt(f"{a.out}/q.csv", Q, delimiter=",", fmt="%.10g")
    np.savetxt(f"{a.out}/v.csv", V, delimiter=",", fmt="%.10g")
    with open(f"{a.out}/contact.csv", "w") as fh:
        fh.write("left_foot,right_foot\n")
        for c in contact:
            fh.write(f"{c[0]},{c[1]}\n")
    print(f"{a.out}: {n} steps, base x {Q[0, 0]:+.3f} -> {Q[-1, 0]:+.3f} m (mean speed after ramp "
          f"{(Q[-1, 0] - Q[n_settle, 0]) / max((n - n_settle) * DT, 1e-9):.3f} m/s); worst foot residual "
          f"{worst_f * 1e3:.2f} mm, CoM residual {worst_c * 1e3:.2f} mm; max joint speed "
          f"{np.abs(V[:, 6:]).max():.2f} rad/s, max base speed {np.abs(V[:, :3]).max():.3f} m/s")


if __name__ == "__main__":
    main()
