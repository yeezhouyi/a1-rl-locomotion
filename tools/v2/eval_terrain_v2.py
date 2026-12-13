"""Phase 2: Evaluate a V2/V2.1 policy across all 30 curriculum lanes (3 families x 10 levels).

Each environment is cleanly placed on its exact (family, level) lane with
mjx.forward() + recomputed obs / priv_obs / H-frame cold-start obs_hist so the
first control step sees true lane state with zero stale reset artifacts.

Traversal success criterion (matches Phase 2 plan):
  survived full horizon AND forward progress dx >= 0.80 * expected_dx
  (at cmd_vx=0.65 m/s, horizon=600 -> 12 s, expected_dx=7.80 m, threshold=6.24 m,
   which clears the full obstacle span of stairs [4.6 m], slopes [6.0 m], and blocks [6.0 m]).

Usage:
  python -m tools.v2.eval_terrain_v2 --run-dir outputs/v2_p2_curr_s0 --episodes-per-lane 32
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
from mujoco import mjx
import numpy as np
import yaml

from tools.v2.config import DEFAULT_DOF_POS, EnvConfig
from tools.v2.env_a1 import A1V2Env
from tools.v2.eval_v2 import _run_actor_from_params
from tools.v2.networks import load_checkpoint_npz, normalize_obs
from tools.v2.terrain_curriculum import (
    NUM_FAMILIES,
    NUM_LEVELS,
    lane_spawn_xy,
    stair_params,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "assets" / "unitree_a1"
FAMILY_NAMES = ("stairs", "slopes", "discrete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--episodes-per-lane", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=600, help="600 steps = 12 s at 50 Hz")
    ap.add_argument("--cmd-vx", type=float, default=0.65)
    ap.add_argument("--success-frac", type=float, default=0.80, help="Required fraction of expected_dx")
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--impl", default="warp", choices=["warp", "jax"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    pcfg = yaml.safe_load((run_dir / "policy_config.yaml").read_text(encoding="utf-8"))
    params, obs_stats, priv_stats = load_checkpoint_npz(run_dir / "latest.npz")

    total_envs = NUM_FAMILIES * NUM_LEVELS * args.episodes_per_lane
    env_cfg = EnvConfig(
        sim_dt=float(pcfg["sim_dt"]),
        history_len=int(pcfg.get("history_len", 6)),
        kp=float(pcfg.get("kp", 30.0)),
        kd=float(pcfg.get("kd", 0.8)),
        torque_limit=float(pcfg.get("torque_limit", 33.5)),
        torque_speed_limit=bool(pcfg.get("torque_speed_limit", False)),
        max_joint_vel=float(pcfg.get("max_joint_vel", 21.0)),
        action_scale=float(pcfg.get("action_scale", 0.5)),
        action_scale_vec=tuple(float(v) for v in pcfg.get("action_scale_vec", ())),
        default_dof_pos=tuple(float(v) for v in pcfg.get("default_dof_pos", DEFAULT_DOF_POS)),
        spawn_z=float(pcfg.get("spawn_z", 0.30)),
        impl=args.impl,
        terrain="curriculum",
    )
    env_cfg.dr.enabled = False
    env = A1V2Env(DEFAULT_ASSETS, env_cfg, num_envs=total_envs, terrain="curriculum")

    fixed_cmd_1d = jp.array([args.cmd_vx, 0.0, 0.0], dtype=jp.float32)

    def reset_on_lane(rng_i, fam_i, lvl_i):
        st = env.reset(rng_i)
        sx_i, sy_i = lane_spawn_xy(fam_i, lvl_i)
        sz_i = env.ground_height_fn(sx_i, sy_i) + env_cfg.spawn_z
        qpos = st.data.qpos.at[0].set(sx_i).at[1].set(sy_i).at[2].set(sz_i)
        qpos = qpos.at[3:7].set(jp.array([1.0, 0.0, 0.0, 0.0], dtype=jp.float32))
        data = mjx.forward(env.mx, st.data.replace(qpos=qpos, qvel=jp.zeros(18, dtype=jp.float32)))
        obs, obs_clean, priv_obs, v_gt, contacts = env._compute_obs(
            data, fixed_cmd_1d, st.last_action, st.dr_params, st.push_vel, st.rng
        )
        obs_hist = jp.broadcast_to(obs[None, :], (env_cfg.history_len, env_cfg.obs_dim))
        return st._replace(
            data=data,
            obs=obs,
            obs_clean=obs_clean,
            obs_hist=obs_hist,
            priv_obs=priv_obs,
            v_gt=v_gt,
            last_contact=contacts,
            cmd=fixed_cmd_1d,
        )

    vmap_reset_lane = jax.jit(jax.vmap(reset_on_lane))
    vmap_step = jax.jit(jax.vmap(env.step))

    fams = np.repeat(np.arange(NUM_FAMILIES, dtype=np.int32), NUM_LEVELS * args.episodes_per_lane)
    lvls = np.tile(np.repeat(np.arange(NUM_LEVELS, dtype=np.int32), args.episodes_per_lane), NUM_FAMILIES)
    sx_np = np.asarray(lane_spawn_xy(jp.asarray(fams), jp.asarray(lvls))[0])

    rng = jax.random.PRNGKey(args.seed)
    state = vmap_reset_lane(jax.random.split(rng, total_envs), jp.asarray(fams), jp.asarray(lvls))
    fixed_cmd = jp.broadcast_to(fixed_cmd_1d, (total_envs, 3))

    algo = pcfg["algo"]
    latent_dim = int(pcfg["latent_dim"])

    @jax.jit
    def _rollout(init_st):
        def _step(carry, _):
            st, alive = carry
            o_n = normalize_obs(st.obs, obs_stats)
            h_n = normalize_obs(st.obs_hist, obs_stats).reshape(total_envs, -1)
            p_n = normalize_obs(st.priv_obs, priv_stats)
            act, _ = _run_actor_from_params(algo, params, o_n, h_n, p_n, latent_dim)
            next_st, _ = vmap_step(st, act)
            next_st = next_st._replace(cmd=fixed_cmd)
            still_alive = alive * (1.0 - next_st.done)
            return (next_st, still_alive), None

        (final_st, final_alive), _ = jax.lax.scan(
            _step, (init_st, jp.ones((total_envs,), dtype=jp.float32)), None, length=args.horizon
        )
        return final_st.data.qpos[:, 0], final_alive

    final_x, final_alive = _rollout(state)
    dx = np.asarray(final_x) - sx_np
    alive_np = np.asarray(final_alive) > 0.5

    expected_dx = float(args.cmd_vx * args.horizon * env_cfg.ctrl_dt)
    dx_thresh = float(args.success_frac * expected_dx)
    success = (alive_np & (dx >= dx_thresh)).astype(np.float32)

    mat = np.zeros((NUM_FAMILIES, NUM_LEVELS), dtype=np.float32)
    dx_mat = np.zeros((NUM_FAMILIES, NUM_LEVELS), dtype=np.float32)
    for f in range(NUM_FAMILIES):
        for l in range(NUM_LEVELS):
            mask = (fams == f) & (lvls == l)
            mat[f, l] = float(success[mask].mean())
            dx_mat[f, l] = float(dx[mask].mean())

    riser_l8_cm = round(stair_params(7)[0] * 100.0, 1)  # Level 8 = 10.0 cm riser
    report = {
        "run_dir": str(run_dir),
        "algo": algo,
        "episodes_per_lane": args.episodes_per_lane,
        "cmd_vx_mps": args.cmd_vx,
        "horizon_s": round(args.horizon * env_cfg.ctrl_dt, 2),
        "expected_dx_m": round(expected_dx, 2),
        "success_frac": args.success_frac,
        "success_dx_threshold_m": round(dx_thresh, 2),
        "families": list(FAMILY_NAMES),
        "success_matrix": [[round(float(v), 4) for v in row] for row in mat],
        "mean_dx_matrix": [[round(float(v), 2) for v in row] for row in dx_mat],
        "stairs_10cm_level8_riser_cm": riser_l8_cm,
        "stairs_10cm_success_rate": round(float(mat[0, 7]), 4),
        "phase2_stairs_gate_85pct_pass": bool(mat[0, 7] >= 0.85),
    }
    out_path = Path(args.out) if args.out else (run_dir / "terrain_eval.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
