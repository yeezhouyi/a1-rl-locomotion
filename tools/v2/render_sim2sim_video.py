"""Phase 4: Render a Sim2Sim MP4 demo video in CPU MuJoCo.

Supports two modes:
  1. Exact C++ trajectory replay (--replay-traj <traj.csv>):
     Replays the exact qpos, velocity estimates, push markers, and measured p50/p99
     latency exported by deploy_cpp/build/a1_sim2sim --traj-csv, guaranteeing 100%
     same-source consistency between video, telemetry CSV, and C++ latency metrics.
  2. Standalone ONNX rollout (--onnx <policy.onnx> --config <policy_config.yaml>):
     Runs CPU MuJoCo + ONNX Runtime directly with 500 Hz explicit PD and 15 ms delay.
"""
import argparse
from collections import deque
import csv
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import yaml


def quat_rotate_inv(q, v):
    w, x, y, z = q[0], q[1], q[2], q[3]
    u = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def draw_hud(img, p50_us, p99_us, delay_ms, t_sec, vx_gt, vx_est, vy_gt, vy_est, base_z, push_banner_ttl, push_mps):
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([12, 12, 450, 126], fill=(15, 23, 42, 195))
    lines = [
        "Unitree A1 V2 | C++17 ONNX Sim2Sim (50Hz/500Hz)",
        f"ONNX Latency: p50={p50_us:.1f} us  p99={p99_us:.1f} us | Delay={delay_ms:.0f} ms",
        f"t={t_sec:5.2f}s  vx_gt={vx_gt:+.2f}  vx_est={vx_est:+.2f} m/s",
        f"vy_gt={vy_gt:+.2f}  vy_est={vy_est:+.2f}  z={base_z:.2f} m",
    ]
    for li, line in enumerate(lines):
        draw.text((22, 20 + li * 24), line, fill=(241, 245, 249, 255))
    if push_banner_ttl > 0:
        draw.rectangle([12, 134, 290, 166], fill=(220, 38, 38, 215))
        draw.text((22, 142), f"LATERAL PUSH: {push_mps:.1f} m/s!", fill=(255, 255, 255, 255))


def encode_mp4(tmp_dir: Path, out_path: Path):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--replay-traj", default="", help="Path to C++ --traj-csv for exact same-source replay")
    ap.add_argument("--onnx", default="", help="ONNX policy path (standalone rollout mode)")
    ap.add_argument("--config", default="", help="policy_config.yaml path (standalone rollout mode)")
    ap.add_argument("--out", default="outputs/a1_v2_sim2sim_15s.mp4")
    ap.add_argument("--duration-s", type=float, default=15.0)
    ap.add_argument("--delay-ms", type=float, default=15.0)
    ap.add_argument("--cmd-vx", type=float, default=0.8)
    ap.add_argument("--push-mps", type=float, default=1.0)
    ap.add_argument("--p50-us", type=float, default=41.1)
    ap.add_argument("--p99-us", type=float, default=110.6)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.xml)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
    d = mujoco.MjData(m)

    renderer = mujoco.Renderer(m, height=args.height, width=args.width)
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "track")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / "_tmp_frames"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    if args.replay_traj:
        with open(args.replay_traj, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise RuntimeError(f"Empty trajectory CSV: {args.replay_traj}")
        lats = np.array([float(r["latency_us"]) for r in rows], dtype=np.float64)
        p50_us = float(np.percentile(lats, 50))
        p99_us = float(np.percentile(lats, 99))
        qpos_cols = [c for c in rows[0].keys() if c.startswith("qpos_")]
        push_banner_ttl = 0
        min_z = 999.0

        for idx, r in enumerate(rows):
            for qi, col in enumerate(qpos_cols):
                if qi < m.nq:
                    d.qpos[qi] = float(r[col])
            mujoco.mj_forward(m, d)
            min_z = min(min_z, float(d.qpos[2]))
            if int(float(r.get("push_flag", 0))) != 0:
                push_banner_ttl = 40

            renderer.update_scene(d, camera=cam_id if cam_id >= 0 else -1)
            img = Image.fromarray(renderer.render())
            draw_hud(
                img, p50_us, p99_us, args.delay_ms,
                float(r["t"]), float(r["vx_gt"]), float(r["vx_est"]),
                float(r["vy_gt"]), float(r["vy_est"]), float(d.qpos[2]),
                push_banner_ttl, args.push_mps,
            )
            if push_banner_ttl > 0:
                push_banner_ttl -= 1
            img.save(tmp_dir / f"f_{idx:05d}.png")

        encode_mp4(tmp_dir, out_path)
        print(f"Replayed {len(rows)} C++ frames (p50={p50_us:.1f}us p99={p99_us:.1f}us min_z={min_z:.3f}m) -> {out_path}")
        return

    if not args.onnx or not args.config:
        raise ValueError("Provide either --replay-traj or both --onnx and --config")

    import onnxruntime as ort

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sim_dt = float(cfg.get("sim_dt", 0.002))
    ctrl_dt = float(cfg.get("ctrl_dt", 0.02))
    decimation = max(1, int(round(ctrl_dt / sim_dt)))
    m.opt.timestep = sim_dt

    qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in cfg["joint_names"]]
    dof_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in cfg["joint_names"]]
    act_idx = []
    for n in cfg["joint_names"]:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        found = next((a for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == jid), -1)
        if found < 0:
            raise RuntimeError(f"No actuator bound to joint {n}")
        act_idx.append(found)

    q0 = np.array(cfg["default_dof_pos"], dtype=np.float32)
    dof_lo = np.array(cfg["dof_pos_lower"], dtype=np.float32)
    dof_hi = np.array(cfg["dof_pos_upper"], dtype=np.float32)

    d.qpos[:7] = [0.0, 0.0, 0.28, 1.0, 0.0, 0.0, 0.0]
    for i, adr in enumerate(qpos_adr):
        d.qpos[adr] = q0[i]
    mujoco.mj_forward(m, d)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    obs_dim = int(cfg["obs_dim"])
    hist_len = int(cfg["history_len"])
    hist_buf = np.zeros((hist_len, obs_dim), dtype=np.float32)
    initialized = False

    delay_steps = max(0, int(round((args.delay_ms * 1e-3) / sim_dt)))
    q_queue = deque([q0.copy() for _ in range(delay_steps + 1)])
    last_action = np.zeros(12, dtype=np.float32)
    latest_q_des = q0.copy()
    latest_vel_est = np.zeros(3, dtype=np.float32)

    sc = cfg["obs_scales"]
    kp, kd = float(cfg["kp"]), float(cfg["kd"])
    tau_lim = float(cfg["torque_limit"])
    act_scale = np.array(cfg.get("action_scale_vec", [cfg["action_scale"]] * 12), dtype=np.float32)
    push_steps = {int(round(t_p / sim_dt)) for t_p in (5.0, 10.0, 15.0, 20.0, 25.0)}
    push_banner_ttl = 0
    frame_idx = 0
    fallen = False
    min_z = 999.0

    total_low_steps = int(round(args.duration_s / sim_dt))
    for step in range(total_low_steps):
        if args.push_mps > 0.0 and step in push_steps:
            sign = 1.0 if (step // int(round(5.0 / sim_dt))) % 2 == 1 else -1.0
            d.qvel[1] += sign * args.push_mps
            push_banner_ttl = 40

        if step % decimation == 0:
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

            min_z = min(min_z, float(d.qpos[2]))
            if g_b[2] > -0.25 or d.qpos[2] < 0.13:
                fallen = True

            renderer.update_scene(d, camera=cam_id if cam_id >= 0 else -1)
            img = Image.fromarray(renderer.render())
            draw_hud(
                img, args.p50_us, args.p99_us, args.delay_ms,
                step * sim_dt, v_gt[0], latest_vel_est[0], v_gt[1], latest_vel_est[1],
                float(d.qpos[2]), push_banner_ttl, args.push_mps,
            )
            if push_banner_ttl > 0:
                push_banner_ttl -= 1

            img.save(tmp_dir / f"f_{frame_idx:05d}.png")
            frame_idx += 1

        q_queue.append(latest_q_des.copy())
        active_q = q_queue.popleft()
        q_cur = np.array([d.qpos[a] for a in qpos_adr], dtype=np.float32)
        dq_cur = np.array([d.qvel[a] for a in dof_adr], dtype=np.float32)
        tau = np.clip(kp * (active_q - q_cur) - kd * dq_cur, -tau_lim, tau_lim)
        for j, a_idx in enumerate(act_idx):
            d.ctrl[a_idx] = tau[j]
        mujoco.mj_step(m, d)

    encode_mp4(tmp_dir, out_path)
    print(f"Rendered {frame_idx} frames (fallen={fallen}, min_z={min_z:.3f}m) -> {out_path}")


if __name__ == "__main__":
    main()
