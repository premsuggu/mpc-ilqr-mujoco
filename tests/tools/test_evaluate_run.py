#!/usr/bin/env python3
"""Unit test for tests/tools/evaluate_run.py foot_metrics(..., offset) (docs/work-log.md Phase 35).

Rolls the whole line-foot H1 about the x-axis through the left foot's sphere-centre line point
(foot frame (0, 0, -0.05)). That point stays fixed, so slip measured there must be ~0, while slip
of the ankle body origin (5 cm above it) must be ~0.05 sin(theta). Also checks
contact_geom_metrics (contact slip / touchdown speed) on synthetic landing and sliding cases.
Run from the repo root:  python tests/tools/test_evaluate_run.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from evaluate_run import contact_geom_metrics, foot_metrics  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OFF = np.array([0.0, 0.0, -0.05])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def main():
    m = mujoco.MjModel.from_xml_path(f"{REPO}/robots/h1_description/mjcf/scene_linefeet.xml")
    d = mujoco.MjData(m)
    q0 = np.loadtxt(f"{REPO}/data/h1/standing/q_standing.csv", delimiter=",", ndmin=2)[0]
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    b = m.body("left_ankle_link").id
    pivot = d.xpos[b] + d.xmat[b].reshape(3, 3) @ OFF

    theta = np.radians(10.0)
    qs = []
    for th in np.linspace(0.0, theta, 11):
        R = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
        q = q0.copy()
        q[:3] = pivot + R @ (q0[:3] - pivot)
        q[3:7] = quat_mul([np.cos(th / 2), np.sin(th / 2), 0, 0], q0[3:7])
        qs.append(q)
    qs = np.array(qs)
    contacts = np.tile([1, 0], (len(qs), 1))  # left foot in stance, right in swing (ignored)
    feet = ["left_ankle_link", "right_ankle_link"]

    slip_origin, _ = foot_metrics(m, qs, feet, contacts)
    slip_line, lift_line = foot_metrics(m, qs, feet, contacts, OFF)
    expect = 0.05 * np.sin(theta)
    ok = True
    print(f"origin slip {slip_origin*1e3:.3f} mm (expect ~{expect*1e3:.3f}); "
          f"line-point slip {slip_line*1e6:.3f} um, lift {lift_line*1e6:.3f} um (expect ~0)")
    if not abs(slip_origin - expect) < 0.5e-3:
        print("FAIL: origin slip"); ok = False
    if not (slip_line < 1e-9 and lift_line < 1e-9):
        print("FAIL: line-point slip/lift"); ok = False
    # Default offset (None) must equal an explicit zero offset (backward compatible).
    if foot_metrics(m, qs, feet, contacts, [0, 0, 0])[0] != slip_origin:
        print("FAIL: zero offset differs from default"); ok = False

    # contact_geom_metrics on synthetic trajectories (rigid whole-robot translations).
    # Base 1 mm below the standing height so every foot sphere is in contact.
    feet_down = q0.copy(); feet_down[2] -= 0.001
    def shifted(dx, dz):
        q = feet_down.copy(); q[0] += dx; q[2] += dz; return q
    # (a) falls in from 3 cm up while moving +x 5 mm/frame (0.5 m/s at dt 0.01), lands, then stays put
    seq = [shifted(0.005 * i, 0.03) for i in range(3)] + [shifted(0.015, 0.0)] * 4
    slip_a, td_a, _ = contact_geom_metrics(m, np.array(seq), feet, 0.01)
    # (b) slides +x 2 mm/frame for 5 frames while in contact
    slip_b, td_b, where_b = contact_geom_metrics(m, np.array([shifted(0.002 * i, 0.0) for i in range(5)]), feet, 0.01)
    print(f"contact metrics: landing slip {slip_a*1e3:.3f} mm, touchdown {td_a:.3f} m/s; "
          f"sliding slip {slip_b*1e3:.3f} mm, touchdown {td_b:.3f} m/s, worst {where_b}")
    if not (slip_a < 1e-9 and abs(td_a - 0.5) < 1e-6):
        print("FAIL: landing case (expect slip 0, touchdown 0.5 m/s)"); ok = False
    if not (abs(slip_b - 0.008) < 1e-9 and td_b == 0.0):
        print("FAIL: sliding case (expect slip 8 mm, no touchdown)"); ok = False
    print("PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
