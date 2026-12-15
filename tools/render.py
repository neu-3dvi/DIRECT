"""Render text-to-humanoid rollouts (direct/infer.py --record): the simulated G1 with its prompt as a caption, up
to each clip's length. Rollouts play one after another.
Usage: MUJOCO_GL=egl python tools/render.py rec.npz out.mp4 [--envs 0 1 2] [--title "DIRECT + Motion RDM"]
"""

import argparse
import os
import re
import subprocess
import textwrap

os.environ.setdefault("MUJOCO_GL", "egl")
# use the NVIDIA EGL vendor (GPU) rather than Mesa's CPU rasterizer when the image does not register it
_NV_EGL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "10_nvidia.json")
if os.path.exists(_NV_EGL):
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", os.path.abspath(_NV_EGL))
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MJCF = os.path.join(ROOT, "data", "g1_description", "g1_29dof.xml")


def scene_xml() -> str:
    """The G1 MJCF with a floor, a light and a sky for rendering."""
    xml = open(MJCF).read()
    xml = re.sub(r'meshdir="[^"]*"', 'meshdir="' + os.path.join(ROOT, 'data', 'g1_description') + '/"', xml)
    scene = """
    <light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>
    """
    xml = xml.replace("</worldbody>", scene + "</worldbody>")
    assets = """
    <texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.93 0.94" rgb2="0.80 0.82 0.85" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.75 0.8 0.88" width="256" height="256"/>
    """
    xml = xml.replace("<asset>", "<asset>" + assets, 1)
    if "<visual>" not in xml:
        xml = xml.replace("<asset>", '<visual><global offwidth="1280" offheight="720"/><quality shadowsize="4096"/></visual>\n  <asset>', 1)
    return xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("out")
    ap.add_argument("--envs", type=int, nargs="*", default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--title", type=str, default="", help="shown above the prompt, e.g. the method name")
    a = ap.parse_args()
    d = np.load(a.rec)
    texts = list(d["texts"])
    model = mujoco.MjModel.from_xml_string(scene_xml())
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, a.height, a.width)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.6, 135.0, -12.0
    font = ImageFont.load_default(size=20)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}", "-r", str(a.fps),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out],
        stdin=subprocess.PIPE,
    )
    stride = int(round(50 / a.fps))
    T = d["root_p"].shape[0]
    for e in a.envs if a.envs is not None else range(d["root_p"].shape[1]):
        Te = min(T, int(d["n_steps"][e])) if "n_steps" in d else T  # up to the clip length, where scoring ends
        for t in range(0, Te, stride):
            data.qpos[0:3], data.qpos[3:7], data.qpos[7:36] = d["root_p"][t, e], d["root_quat"][t, e], d["q"][t, e]
            mujoco.mj_kinematics(model, data)
            cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.75]
            renderer.update_scene(data, camera=cam)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            head = f"{a.title}  t={t * 0.02:4.1f}s" if a.title else f"t={t * 0.02:4.1f}s"
            lines = [head] + textwrap.wrap('"' + texts[int(d["text"][t, e])] + '"', 80)
            y = 10
            for ln in lines:
                bb = draw.textbbox((14, y), ln, font=font)
                draw.rectangle((bb[0] - 5, bb[1] - 3, bb[2] + 5, bb[3] + 3), fill=(255, 255, 255))
                draw.text((14, y), ln, fill=(20, 20, 20), font=font)
                y = bb[3] + 8
            ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
