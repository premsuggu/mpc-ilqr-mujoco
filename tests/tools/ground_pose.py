"""Make a static reference pose physically grounded (both soles flat on the floor).

Solves for the 10 H1 leg joints + base z (everything else held exactly) so each foot body has
zero roll/pitch (yaw free) and its lowest sole vertex sits at the same height as in the
all-zeros standing reference (which rests with 4 sole contacts). Minimal change to the legs.
Usage (repo root, humanoid-mpc env): python tests/tools/ground_pose.py <in_q.csv> <out_q.csv>

Why: data/h1/standing/q_T.csv rests on tilted sole edges (2 contacts, soles 6-10 mm up), so the
robot drops and slips at t=0. tests/regression/realg/data/q_T_grounded.csv was produced with
    python tests/tools/ground_pose.py data/h1/standing/q_T.csv tests/regression/realg/data/q_T_grounded.csv
(max leg-joint change 0.025 rad, base z -6.7 mm). See docs/work-log.md Phases 30 and 32.
"""
import os
import sys
import mujoco
import numpy as np
from scipy.optimize import least_squares

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
m = mujoco.MjModel.from_xml_path(f"{REPO}/robots/h1_description/mjcf/scene.xml")
d = mujoco.MjData(m)
FEET = [m.body("left_ankle_link").id, m.body("right_ankle_link").id]
GEOMS = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]][0] for b in FEET]
LEG = list(range(7, 17))  # qpos indices of the 10 leg joints (hip yaw/roll/pitch, knee, ankle x2)


def sole_min_z(gid):
    mid = m.geom_dataid[gid]
    v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    world = d.geom_xpos[gid] + v @ d.geom_xmat[gid].reshape(3, 3).T
    return world[:, 2].min()


def foot_roll_pitch(bid):
    R = d.xmat[bid].reshape(3, 3)
    z = R[:, 2]  # foot body z-axis must be vertical for a flat sole (yaw free)
    return z[0], z[1]


def measure(q):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    return [foot_roll_pitch(b) for b in FEET], [sole_min_z(g) for g in GEOMS]


q_stand = np.loadtxt(f"{REPO}/data/h1/standing/q_standing.csv", delimiter=",")[0]
_, z_ground = measure(q_stand)
z_target = float(np.mean(z_ground))


def solve(q0):
    def res(p):
        q = q0.copy()
        q[LEG] = p[:10]
        q[2] = p[10]
        rp, zs = measure(q)
        r = []
        for (a, b), z in zip(rp, zs):
            r += [1e3 * a, 1e3 * b, 1e3 * (z - z_target)]
        r += list(0.1 * (p[:10] - q0[LEG]))  # stay close to the original leg posture
        return np.array(r)
    p0 = np.concatenate([q0[LEG], [q0[2]]])
    sol = least_squares(res, p0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    q = q0.copy()
    q[LEG] = sol.x[:10]
    q[2] = sol.x[10]
    return q


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    Q = np.loadtxt(src, delimiter=",", ndmin=2)
    assert np.abs(Q - Q[0]).max() == 0.0, "expects a static (constant-row) reference"
    q0 = Q[0]
    q1 = solve(q0)
    for label, q in [("original", q0), ("grounded", q1)]:
        rp, zs = measure(q)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        print(f"{label}: base z {q[2]:.4f} | foot z-axis tilt (deg) "
              f"{[round(float(np.degrees(np.arcsin(np.hypot(*a)))), 3) for a in rp]} | "
              f"sole min z {[round(z, 4) for z in zs]} (target {z_target:.4f}) | contacts {d.ncon}")
    print("leg joint change (rad):", np.round(q1[LEG] - q0[LEG], 4))
    print("upper body / base xy+quat unchanged:",
          np.abs(np.delete(q1 - q0, LEG + [2])).max() == 0.0)
    np.savetxt(dst, np.tile(q1, (len(Q), 1)), delimiter=",", fmt="%.10g")
    print(f"wrote {dst} ({len(Q)} rows)")
