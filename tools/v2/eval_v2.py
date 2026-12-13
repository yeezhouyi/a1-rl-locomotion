"""OOD Evaluation & Cold-Start Adaptation Benchmark for V2/V2.1 checkpoints.

Functional gate requires survival >= 0.90, lin_vel_rmse <= 0.25 m/s, and CoT <= 1.50;
mean_action_delta is logged as a continuous reporting metric (not a hard gate).
"""
import argparse
import json
from pathlib import Path
from typing import Dict

import jax
import jax.numpy as jp
import numpy as np
import yaml

from tools.v2.config import DEFAULT_DOF_POS, EnvConfig
from tools.v2.env_a1 import A1V2Env
from tools.v2.networks import (
    GaussianActorCritic,
    RMAStudentAdapter,
    load_checkpoint_npz,
    normalize_obs,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "assets" / "unitree_a1"

OOD_SCENARIOS = {
    "nominal":        dict(friction=0.80, payload=0.0, push_mag=0.0),
    "slippery_0.25":  dict(friction=0.25, payload=0.0, push_mag=0.0),
    "high_fric_1.25": dict(friction=1.25, payload=0.0, push_mag=0.0),
    "heavy_payload":  dict(friction=0.70, payload=1.5, push_mag=0.0),
    "push_1.0ms":     dict(friction=0.70, payload=0.0, push_mag=1.0),
}


def _has_terrain_decoder(params) -> bool:
    return "dec_terrain_fc0" in params.get("params", {})


def _run_actor_from_params(algo: str, params, obs_n, hist_n, priv_n, latent_dim: int):
    if algo == "rma_student":
        adapter = RMAStudentAdapter(latent_dim=latent_dim)
        z_hat = adapter.apply({"params": {"adapter": params["params"]["adapter"]}}, hist_n)
        x = jp.concatenate([obs_n, z_hat], axis=-1)
        for layer_name in ("Dense_0", "Dense_1", "Dense_2"):
            w = params["params"]["actor"][layer_name]["kernel"]
            b = params["params"]["actor"][layer_name]["bias"]
            x = jax.nn.elu(x @ w + b)
        w_out = params["params"]["actor"]["Dense_3"]["kernel"]
        b_out = params["params"]["actor"]["Dense_3"]["bias"]
        return x @ w_out + b_out, None

    model = GaussianActorCritic(
        algo=algo,
        latent_dim=latent_dim,
        terrain_decoder=_has_terrain_decoder(params),
    )
    out = model.apply(params, obs_n, hist_n, priv_n, jax.random.PRNGKey(0), deterministic=True)
    return out["mean"], out.get("v_hat", None)


def evaluate_scenario(
    algo: str,
    params,
    obs_stats,
    priv_stats,
    cfg: EnvConfig,
    latent_dim: int,
    num_episodes: int,
    horizon: int,
    friction: float,
    payload: float,
    push_mag: float,
    seed: int,
) -> Dict:
    env = A1V2Env(DEFAULT_ASSETS, cfg, num_envs=num_episodes, friction_override=friction)
    vmap_reset = jax.jit(jax.vmap(env.reset))
    vmap_step = jax.jit(jax.vmap(env.step))

    rng = jax.random.PRNGKey(seed)
    state = vmap_reset(jax.random.split(rng, num_episodes))

    dr_override = state.dr_params.at[:, 0].set(friction).at[:, 1].set(payload)
    fixed_cmd = jp.broadcast_to(jp.array([0.8, 0.0, 0.0], dtype=jp.float32), (num_episodes, 3))
    state = state._replace(dr_params=dr_override, cmd=fixed_cmd)

    @jax.jit
    def _rollout(init_state):
        def _step(carry, t):
            st, alive = carry
            if push_mag > 0.0:
                do_push = (t == 150)
                qvel_pushed = st.data.qvel.at[:, 1].add(push_mag)
                data_p = st.data.replace(qvel=jp.where(do_push, qvel_pushed, st.data.qvel))
                st = st._replace(data=data_p)

            o_n = normalize_obs(st.obs, obs_stats)
            h_n = normalize_obs(st.obs_hist, obs_stats).reshape(num_episodes, -1)
            p_n = normalize_obs(st.priv_obs, priv_stats)

            action, v_hat = _run_actor_from_params(algo, params, o_n, h_n, p_n, latent_dim)
            next_st, _ = vmap_step(st, action)
            next_st = next_st._replace(cmd=fixed_cmd)
            still_alive = alive * (1.0 - next_st.done)

            vel_est_abs = jp.abs(v_hat - st.v_gt) if v_hat is not None else jp.zeros((num_episodes, 3))
            step_out = {
                "alive": still_alive,
                "lin_vel_err": next_st.metrics["lin_vel_err"],
                "yaw_err": next_st.metrics["yaw_err"],
                "cot_num": next_st.metrics["cot_num"],
                "cot_den": next_st.metrics["cot_den"],
                "action_delta": next_st.metrics["action_delta"],
                "torque_sat": next_st.metrics["torque_sat"],
                "vel_est_abs": vel_est_abs,
            }
            return (next_st, still_alive), step_out

        _, trace = jax.lax.scan(_step, (init_state, jp.ones((num_episodes,), dtype=jp.float32)), jp.arange(horizon))
        return trace

    trace = _rollout(state)
    alive = np.asarray(trace["alive"])
    mask = np.maximum(alive, 0.0)
    mask_sum = max(float(mask.sum()), 1e-6)

    survival_rate = float(alive[-1].mean())
    lin_vel_rmse = float(np.sqrt((np.asarray(trace["lin_vel_err"]) ** 2 * mask).sum() / mask_sum))
    yaw_rmse = float(np.sqrt((np.asarray(trace["yaw_err"]) ** 2 * mask).sum() / mask_sum))
    cot = float((np.asarray(trace["cot_num"]) * mask).sum() / max((np.asarray(trace["cot_den"]) * mask).sum(), 1e-6))
    mean_action_delta = float((np.asarray(trace["action_delta"]) * mask).sum() / mask_sum)
    torque_sat_ratio = float((np.asarray(trace["torque_sat"]) * mask).sum() / mask_sum)

    cold_steps = min(50, horizon)
    cold_curve = np.asarray(trace["lin_vel_err"])[:cold_steps].mean(axis=1)
    below = np.where(cold_curve < 0.15)[0]
    cold_conv_s = float(below[0] * cfg.ctrl_dt) if len(below) > 0 else float(cold_steps * cfg.ctrl_dt)

    vel_est_mae = None
    if algo == "asym_est":
        ve = np.asarray(trace["vel_est_abs"])
        vel_est_mae = float((ve.mean(axis=-1) * mask).sum() / mask_sum)

    gate_pass = bool(survival_rate >= 0.90 and lin_vel_rmse <= 0.25 and cot <= 1.50)

    return {
        "gate_pass": gate_pass,
        "survival_rate": round(survival_rate, 4),
        "lin_vel_rmse_mps": round(lin_vel_rmse, 4),
        "yaw_rmse_radps": round(yaw_rmse, 4),
        "cot": round(cot, 4),
        "mean_action_delta": round(mean_action_delta, 4),
        "torque_sat_ratio": round(torque_sat_ratio, 4),
        "cold_start_convergence_s": round(cold_conv_s, 3),
        "cold_start_curve_50steps": [round(float(x), 4) for x in cold_curve],
        "vel_est_mae_mps": round(vel_est_mae, 4) if vel_est_mae is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=500)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--impl", default="warp", choices=["warp", "jax"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    pcfg = yaml.safe_load((run_dir / "policy_config.yaml").read_text(encoding="utf-8"))
    params, obs_stats, priv_stats = load_checkpoint_npz(run_dir / "latest.npz")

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
    )
    env_cfg.dr.enabled = False

    results = {
        "algo": pcfg["algo"],
        "history_len": env_cfg.history_len,
        "run_dir": str(run_dir),
        "scenarios": {},
    }
    for name, sc in OOD_SCENARIOS.items():
        results["scenarios"][name] = evaluate_scenario(
            algo=pcfg["algo"],
            params=params,
            obs_stats=obs_stats,
            priv_stats=priv_stats,
            cfg=env_cfg,
            latent_dim=int(pcfg["latent_dim"]),
            num_episodes=args.episodes,
            horizon=args.horizon,
            friction=sc["friction"],
            payload=sc["payload"],
            push_mag=sc["push_mag"],
            seed=args.seed,
        )

    out_path = Path(args.out) if args.out else (run_dir / "eval_ood.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
