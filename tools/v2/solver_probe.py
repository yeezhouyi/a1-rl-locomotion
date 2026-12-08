"""Solver iteration sensitivity probe: MJX Warp (iters in {4,12,20,50}) vs CPU MuJoCo (iters=100).

Measures both throughput (ctrl_steps/s) and trajectory fidelity (max|Delta q|
against CPU MuJoCo iterations=100 at sim_dt=0.002) over 200 control steps (4 s)
with identical sinusoidal joint targets and explicit PD control.

Usage:
  python -m tools.v2.solver_probe --envs 1024 --ctrl-steps 200 --sim-dt 0.002
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from tools.v2.config import DEFAULT_DOF_POS
from tools.v2.xml_builder import build_a1_v2_xml

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets" / "unitree_a1"


def run_cpu_reference(sim_dt: float, ctrl_steps: int, targets: np.ndarray) -> np.ndarray:
    nsub = int(round(0.02 / sim_dt))
    xml_s, assets = build_a1_v2_xml(ASSET, sim_dt=sim_dt, iterations=100, ls_iterations=50)
    m = mujoco.MjModel.from_xml_string(xml_s, assets=assets)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    q_traj = np.zeros((ctrl_steps, 12), dtype=np.float32)
    for t in range(ctrl_steps):
        q_des = targets[t]
        for _ in range(nsub):
            q = d.qpos[7:19]
            dq = d.qvel[6:18]
            d.ctrl[:] = np.clip(30.0 * (q_des - q) - 0.8 * dq, -33.5, 33.5)
            mujoco.mj_step(m, d)
        q_traj[t] = d.qpos[7:19]
    return q_traj


def run_warp_candidate(iters: int, sim_dt: float, envs: int, ctrl_steps: int, targets: np.ndarray):
    nsub = int(round(0.02 / sim_dt))
    xml_s, assets = build_a1_v2_xml(ASSET, sim_dt=sim_dt, iterations=iters, ls_iterations=max(10, iters))
    m = mujoco.MjModel.from_xml_string(xml_s, assets=assets)
    mx = mjx.put_model(m, impl="warp")
    d0 = mjx.make_data(m, impl="warp", naconmax=48 * envs, njmax=320)

    q0 = jp.array([0.0, 0.0, 0.28, 1.0, 0.0, 0.0, 0.0, *DEFAULT_DOF_POS], dtype=jp.float32)
    d0 = mjx.forward(mx, d0.replace(qpos=q0, qvel=jp.zeros(18, dtype=jp.float32)))
    batch = jax.vmap(lambda _: d0)(jp.arange(envs))

    def one_step(d, q_des):
        def substep(c, _):
            tau = jp.clip(30.0 * (q_des - c.qpos[7:19]) - 0.8 * c.qvel[6:18], -33.5, 33.5)
            return mjx.step(mx, c.replace(ctrl=tau)), None
        d, _ = jax.lax.scan(substep, d, None, length=nsub)
        return d, d.qpos[7:19]

    step_fn = jax.jit(jax.vmap(one_step, in_axes=(0, None)))

    # Warmup
    w_batch = batch
    for i in range(10):
        w_batch, _ = step_fn(w_batch, jp.asarray(targets[0]))
    jax.block_until_ready(w_batch.qpos)

    # Timed rollout from clean initial state
    q_traj = np.zeros((ctrl_steps, 12), dtype=np.float32)
    t0 = time.perf_counter()
    for t in range(ctrl_steps):
        batch, q_out = step_fn(batch, jp.asarray(targets[t]))
        q_traj[t] = np.asarray(q_out[0])
    jax.block_until_ready(batch.qpos)
    dt = time.perf_counter() - t0
    return q_traj, envs * ctrl_steps / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--ctrl-steps", type=int, default=200)
    ap.add_argument("--sim-dt", type=float, default=0.002)
    args = ap.parse_args()

    t_grid = np.arange(args.ctrl_steps, dtype=np.float32) * 0.02
    q0 = np.array(DEFAULT_DOF_POS, dtype=np.float32)
    targets = q0[None, :] + 0.15 * np.sin(2.0 * np.pi * 1.5 * t_grid[:, None]) * np.array(
        [0, 1, -1, 0, -1, 1, 0, -1, 1, 0, 1, -1], dtype=np.float32
    )[None, :]

    cpu_ref = run_cpu_reference(args.sim_dt, args.ctrl_steps, targets)
    rows = []
    for iters in (4, 12, 20, 50):
        warp_q, sps = run_warp_candidate(iters, args.sim_dt, args.envs, args.ctrl_steps, targets)
        diff = np.abs(warp_q - cpu_ref)
        rows.append({
            "iterations": iters,
            "ctrl_steps_per_s": round(sps, 1),
            "max_abs_dq_rad": round(float(diff.max()), 5),
            "mean_abs_dq_rad": round(float(diff.mean()), 5),
        })
    print(json.dumps({"sim_dt": args.sim_dt, "envs": args.envs, "results": rows}, indent=2))


if __name__ == "__main__":
    main()
