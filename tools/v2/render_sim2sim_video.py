"""Phase 4: Render a 30-second Sim2Sim MP4 demo video in CPU MuJoCo using ONNX policy.

Showcases zero-shot CPU MuJoCo locomotion with 500 Hz explicit PD, 15 ms delay,
lateral 1.0 m/s push recovery, and top-left HUD overlay (ONNX p50/p99 latency,
delay, v_hat vs v_gt, and push event indicator).

Usage:
  MUJOCO_GL=egl python -m tools.v2.render_sim2sim_video \
    --xml deploy_cpp/models/a1_sim2sim.xml \
    --onnx deploy_cpp/models/a1_policy.onnx \
    --config deploy_cpp/models/policy_config.yaml \
    --p50-us 46.5 --p99-us 77.1 \
    --out outputs/a1_v2_sim2sim_30s.mp4
"""
import argparse
from collections import deque
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
import yaml


def quat_rotate_inv(q, v):
    w, x, y, z = q[0], q[1], q[2], q[3]
    u = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="outputs/a1_v2_sim2sim_30s.mp4")
    ap.add_argument("--duration-s", type=float, default=30.0)
    ap.add_argument("--delay-ms", type=float, default=15.0)
    ap.add_argument("--cmd-vx", type=float, default=0.75)
    ap.add_argument("--push-mps", type=float, default=1.0)
    ap.add_argument("--p50-us", type=float, default=46.5)
    ap.add_argument("--p99-us", type=float, default=77.1)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    m = mujoco.MjModel.from_xml_path(args.xml)
    m.opt.timestep = 0.002
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
    d = mujoco.MjData(m)

    qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in cfg["joint_names"]]
    dof_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in cfg["joint_names"]]
    q0 = np.array(cfg["default_dof_pos"], dtype=np.float32)
    dof_lo = np.array(cfg["dof_pos_lower"], dtype=np.float32)
    dof_hi = np.array(cfg["dof_pos_upper"], dtype=np.float32)

    d.qpos[:7] = [0.3, 0.0, 0.28, 1.0, 0.0, 0.0, 0.0]
    for i, adr in enumerate(qpos_adr):
        d.qpos[adr] = q0[i]
    mujoco.mj_forward(m, d)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    obs_dim = int(cfg["obs_dim"])
    hist_len = int(cfg["history_len"])
    hist_buf = np.zeros((hist_len, obs_dim), dtype=np.float32)
    initialized = False

    delay_steps = max(0, int(round(args.delay_ms / 2.0)))
    q_queue = deque([q0.copy() for _ in range(delay_steps + 1)])
    last_action = np.zeros(12, dtype=np.float32)
    latest_q_des = q0.copy()
    latest_vel_est = np.zeros(3, dtype=np.float32)

    renderer = mujoco.Renderer(m, height=args.height, width=args.width)
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "track")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / "_tmp_frames"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    sc = cfg["obs_scales"]
    kp, kd = float(cfg["kp"]), float(cfg["kd"])
    tau_lim, act_scale = float(cfg["torque_limit"]), float(cfg["action_scale"])
    push_steps = {2500, 5000, 7500, 10000, 12500}  # t = 5, 10, 15, 20, 25 s
    push_banner_ttl = 0
    frame_idx = 0

    total_low_steps = int(args.duration_s / 0.002)
    for step in range(total_low_steps):
        if step in push_steps:
            sign = 1.0 if (step // 2500) % 2 == 1 else -1.0
            d.qvel[1] += sign * args.push_mps
            push_banner_ttl = 40  # show banner for 0.8 s (40 frames at 50 Hz)

        if step % 10 == 0:
            g_b = quat_rotate_inv(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
            v_gt = quat_rotate_inv(d.qpos[3:7], d.qvel[:3])
            obs = np.zeros(obs_dim, dtype=np.float32)
            obs[0:3] = np.clip(d.qvel[3:6] * sc["ang_vel"], -sc["obs_clip"], sc["obs_clip"])
            obs[3:6] = np.clip(g_b * sc["gravity"], -sc["obs_clip"], sc["obs_clip"])
            obs[6:9] = [args.cmd_vx * sc["cmd_lin_vel"], 0.0, 0.0]
            q_cur = np.array([d.qpos[a] for a in qpos_adr], dtype=np.float32)
            dq_cur = np.array([d.qvel[a] for a in dof_adr], dtype=np.float32)
            obs[9:21] = np.clip((q_cur - q0) * sc["dof_pos"], -sc["obs_clip"], sc["obs_clip"])
            obs[21:33] = np.clip(dq_cur * sc["dof_vel"], -sc["obs_clip"], sc["obs_clip"])
            obs[33:45] = np.clip(last_action * sc["action"], -sc["obs_clip"], sc["obs_clip"])

            if not initialized:
                hist_buf[:] = obs[None, :]
                initialized = True
            else:
                hist_buf[:-1] = hist_buf[1:]
                hist_buf[-1] = obs

            act, vel_est = sess.run(None, {"obs_hist": hist_buf.reshape(1, -1)})
            last_action = act[0]
            latest_vel_est = vel_est[0]
            latest_q_des = np.clip(q0 + act_scale * last_action, dof_lo, dof_hi)

            # Render 50 Hz frame with telemetry HUD
            renderer.update_scene(d, camera=cam_id if cam_id >= 0 else -1)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rectangle([12, 12, 430, 126], fill=(15, 23, 42, 195))
            lines = [
                f"Unitree A1 V2 | C++17 ONNX Sim2Sim (50Hz/500Hz)",
                f"ONNX Latency: p50={args.p50_us:.1f} us  p99={args.p99_us:.1f} us | Delay={args.delay_ms:.0f} ms",
                f"t={step*0.002:5.2f}s  vx_gt={v_gt[0]:+.2f}  vx_est={latest_vel_est[0]:+.2f} m/s",
                f"vy_gt={v_gt[1]:+.2f}  vy_est={latest_vel_est[1]:+.2f}  z={d.qpos[2]:.2f} m",
            ]
            for li, line in enumerate(lines):
                draw.text((22, 20 + li * 24), line, fill=(241, 245, 249, 255))
            if push_banner_ttl > 0:
                draw.rectangle([12, 134, 290, 166], fill=(220, 38, 38, 215))
                draw.text((22, 142), f"LATERAL PUSH: {args.push_mps:.1f} m/s!", fill=(255, 255, 255, 255))
                push_banner_ttl -= 1

            img.save(tmp_dir / f"f_{frame_idx:05d}.png")
            frame_idx += 1

        q_queue.append(latest_q_des.copy())
        active_q = q_queue.popleft()
        q_cur = np.array([d.qpos[a] for a in qpos_adr], dtype=np.float32)
        dq_cur = np.array([d.qvel[a] for a in dof_adr], dtype=np.float32)
        d.ctrl[:] = np.clip(kp * (active_q - q_cur) - kd * dq_cur, -tau_lim, tau_lim)
        mujoco.mj_step(m, d)

    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "50",
            "-i", str(tmp_dir / "f_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(out_path),
        ],
        check=True,
    )
    shutil.rmtree(tmp_dir)
    print(f"Rendered {frame_idx} frames -> {out_path}")


if __name__ == "__main__":
    main()
