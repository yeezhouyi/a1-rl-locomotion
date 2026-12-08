"""Phase 2: Evaluate a V2 policy across all 30 curriculum lanes (3 families x 10 levels).

Writes terrain_eval.json containing success_matrix (3 x 10), per-family summary,
and specifically highlights the Phase 2 Gate: 10 cm stairs (Level 8, index 7: 10 cm riser)
traversal rate >= 85%.

Usage:
  python -m tools.v2.eval_terrain_v2 --run-dir outputs/v2_p2_curr_s0 --episodes-per-lane 32
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import yaml

from tools.v2.config import EnvConfig
from tools.v2.env_a1 import A1V2Env
from tools.v2.eval_v2 import _run_actor_from_params
from tools.v2.networks import load_checkpoint_npz, normalize_obs
from tools.v2.terrain_curriculum import (
    FAMILY_SPACING_X,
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
        impl=args.impl,
        terrain="curriculum",
    )
    env_cfg.dr.enabled = False
    env = A1V2Env(DEFAULT_ASSETS, env_cfg, num_envs=total_envs, terrain="curriculum")

    vmap_reset = jax.jit(jax.vmap(env.reset))
    vmap_step = jax.jit(jax.vmap(env.step))

    rng = jax.random.PRNGKey(args.seed)
    state = vmap_reset(jax.random.split(rng, total_envs))

    # Assign exact (family, level) spawn coordinates to each env slice
    fams = np.repeat(np.arange(NUM_FAMILIES), NUM_LEVELS * args.episodes_per_lane)
    lvls = np.tile(np.repeat(np.arange(NUM_LEVELS), args.episodes_per_lane), NUM_FAMILIES)
    sx, sy = lane_spawn_xy(jp.asarray(fams), jp.asarray(lvls))
    sz = env.ground_height_fn(sx, sy) + 0.30

    qpos = state.data.qpos.at[:, 0].set(sx).at[:, 1].set(sy).at[:, 2].set(sz)
    qpos = qpos.at[:, 3:7].set(jp.array([1.0, 0.0, 0.0, 0.0], dtype=jp.float32))
    data = jax.vmap(env.mx.__class__ and (lambda d: jax.lax.stop_gradient(d)))(state.data.replace(qpos=qpos))
    fixed_cmd = jp.broadcast_to(jp.array([args.cmd_vx, 0.0, 0.0], dtype=jp.float32), (total_envs, 3))
    state = state._replace(data=data, cmd=fixed_cmd)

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
    dx = np.asarray(final_x) - np.asarray(sx)
    alive_np = np.asarray(final_alive) > 0.5
    # Traversal success: survived full horizon AND advanced >= 5.0 m across obstacle zone
    success = (alive_np & (dx >= 5.0)).astype(np.float32)

    mat = np.zeros((NUM_FAMILIES, NUM_LEVELS), dtype=np.float32)
    for f in range(NUM_FAMILIES):
        for l in range(NUM_LEVELS):
            mask = (fams == f) & (lvls == l)
            mat[f, l] = float(success[mask].mean())

    riser_l8_cm = round(stair_params(7)[0] * 100.0, 1)  # Level 8 = 10.0 cm riser
    report = {
        "run_dir": str(run_dir),
        "algo": algo,
        "episodes_per_lane": args.episodes_per_lane,
        "families": list(FAMILY_NAMES),
        "success_matrix": [[round(float(v), 4) for v in row] for row in mat],
        "stairs_10cm_level8_riser_cm": riser_l8_cm,
        "stairs_10cm_success_rate": round(float(mat[0, 7]), 4),
        "phase2_stairs_gate_85pct_pass": bool(mat[0, 7] >= 0.85),
    }
    out_path = Path(args.out) if args.out else (run_dir / "terrain_eval.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
