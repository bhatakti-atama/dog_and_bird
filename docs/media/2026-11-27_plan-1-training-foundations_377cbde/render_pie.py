"""Render PIE on exported gap scenes: tracking-camera videos and a terrain still."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home/bhatakti_atama/projects/ros_projects/dog_and_bird/training/offshelf")
import numpy as np, imageio
import pie_gap_sweep as s
g = s._import_pie(); import mujoco

def build(scene_path):
    def load():
        sc = mujoco.MjSpec.from_file(scene_path)
        sc.body("terrain").pos = (-s.TAKEOFF_LENGTH, -s.TERRAIN_SIZE[1] / 2, 0.0)
        a = sc.worldbody.add_frame(name="training_go2_attachment")
        sc.attach(g._load_robot_spec(), prefix="", suffix="", frame=a)
        return sc
    g._load_reference_stairs_spec = load
    model, b = g.build_model("stairs")
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 540
    return model, b

def cam(lookat, azimuth=125, elevation=-18, distance=2.6):
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat; c.azimuth, c.elevation, c.distance = azimuth, elevation, distance
    return c

def video(scene_path, out, seconds=5.0, dx=0.0):
    model, b = build(scene_path)
    data = g.initialize_data(model, b, spawn_x=-s.START_BEFORE_EDGE + dx)
    onnx, _ = g.resolve_onnx_path(s.PIE_ONNX)
    depth = g.DepthCamera(model, b.camera_id)
    rt = g.Sim2SimRuntime(model, b, data, g.PieOnnxPolicy(onnx), depth, g.VelocityCommand(s.COMMAND_SPEED, 0.0))
    r = mujoco.Renderer(model, 540, 960)
    frames = []
    while data.time < seconds:
        rt.step()
        r.update_scene(data, camera=cam([data.qpos[0], 0.0, max(data.qpos[2] - 0.25, -0.3)]))
        frames.append(r.render())
    imageio.mimsave(out, frames, fps=int(round(1 / (g.PHYSICS_DT * g.PHYSICS_STEPS_PER_CONTROL))))
    print("wrote", out, len(frames), "frames; final x", round(data.qpos[0], 2), "z", round(data.qpos[2], 2), flush=True)
    depth.close(); r.close()

def still(scene_path, out):
    model, b = build(scene_path)
    data = g.initialize_data(model, b, spawn_x=-0.35); mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, 540, 960)
    r.update_scene(data, camera=cam([0.9, 0.0, -0.3], azimuth=145, elevation=-28, distance=4.2))
    imageio.imwrite(out, r.render()); r.close()
    print("wrote", out, flush=True)

media = os.path.expanduser("~/dogbird_data/media")
scenes = os.path.expanduser("~/dogbird_data/offshelf/scenes")
still(sys.argv[1], f"{media}/gap_terrain_rough_w0.80_d0.40.png")
video(f"{scenes}/gap_w0.30_d0.40.xml", f"{media}/pie_success_w0.30_d0.40.mp4")
video(f"{scenes}/gap_w0.50_d0.15.xml", f"{media}/pie_failure_w0.50_d0.15.mp4")
