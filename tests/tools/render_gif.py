#!/usr/bin/env python3
"""Render a humanoid_mpc result (q_optimal.csv / q_plant.csv) to an animated GIF.

Replays the logged joint positions through MuJoCo's offscreen renderer with a camera that tracks
the pelvis, and writes a palette-optimized GIF with Pillow (no ffmpeg needed). Used for the README
walking demo (docs/work-log.md Phase 35).

Usage (repo root, humanoid-mpc env; under WSLg run with WAYLAND_DISPLAY= so GLFW uses X11):
    WAYLAND_DISPLAY= MUJOCO_GL=glfw python tests/tools/render_gif.py <q.csv> <out.gif> \
        [--model robots/h1_description/mjcf/scene_linefeet.xml] [--fps 25] [--width 480]
        [--height 360] [--start 0] [--end 10] [--speed 1.0] [--azimuth 140] [--elevation -15]
        [--distance 3.2] [--colors 128]
"""
import argparse

import mujoco
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qfile")
    ap.add_argument("out")
    ap.add_argument("--model", default="robots/h1_description/mjcf/scene_linefeet.xml")
    ap.add_argument("--dt", type=float, default=0.01, help="time between rows of the q file (s)")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--start", type=float, default=0.0, help="s")
    ap.add_argument("--end", type=float, default=None, help="s (default: end of file)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
    ap.add_argument("--azimuth", type=float, default=140.0)
    ap.add_argument("--elevation", type=float, default=-15.0)
    ap.add_argument("--distance", type=float, default=3.2)
    ap.add_argument("--colors", type=int, default=128)
    a = ap.parse_args()

    q = np.loadtxt(a.qfile, delimiter=",", skiprows=1, ndmin=2)[:, 2:]
    m = mujoco.MjModel.from_xml_path(a.model)
    if q.shape[1] != m.nq:
        raise SystemExit(f"{a.qfile} has {q.shape[1]} columns, model nq = {m.nq}")
    d = mujoco.MjData(m)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, a.height)
    renderer = mujoco.Renderer(m, a.height, a.width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = a.azimuth, a.elevation, a.distance

    end = len(q) * a.dt if a.end is None else min(a.end, len(q) * a.dt)
    times = np.arange(a.start, end, a.speed / a.fps)
    frames = []
    for t in times:
        k = min(int(round(t / a.dt)), len(q) - 1)
        d.qpos[:] = q[k]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.9]  # follow the pelvis, fixed height
        renderer.update_scene(d, camera=cam)
        frames.append(Image.fromarray(renderer.render()))

    # One shared adaptive palette (from a few sampled frames) keeps colors stable and the file small.
    sample = Image.new("RGB", (a.width, a.height * 4))
    for i, f in enumerate(frames[:: max(1, len(frames) // 4)][:4]):
        sample.paste(f, (0, a.height * i))
    palette = sample.quantize(colors=a.colors, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(a.out, save_all=True, append_images=gif[1:], duration=int(1000 / a.fps), loop=0,
                optimize=True, disposal=1)
    print(f"{a.out}: {len(gif)} frames, {a.width}x{a.height}, {a.fps} fps, "
          f"{times[-1] - times[0] + 1 / a.fps:.1f} s of sim at x{a.speed}")


if __name__ == "__main__":
    main()
