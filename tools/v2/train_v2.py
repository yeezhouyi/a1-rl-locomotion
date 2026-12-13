"""End-to-end JAX/MJX + Flax + Optax trainer for V2/V2.1 Phase 1 & Phase 2."""
import argparse
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np
import optax

from tools.v2.config import (
    DEFAULT_PER_JOINT_ACTION_SCALE,
    UPRIGHT_DOF_POS,
    EnvConfig,
    TrainConfig,
    export_policy_config_yaml,
)
from tools.v2.env_a1 import A1V2Env, EnvState
from tools.v2.networks import (
    GaussianActorCritic,
    RMAStudentAdapter,
    RunningStats,
    gaussian_entropy,
    gaussian_log_prob,
    init_running_stats,
    load_checkpoint_npz,
    normalize_obs,
    save_checkpoint_npz,
    update_running_stats,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "assets" / "unitree_a1"


class Transition(NamedTuple):
    obs: jp.ndarray
    obs_hist: jp.ndarray
    priv_obs: jp.ndarray
    action: jp.ndarray
    log_prob: jp.ndarray
    value: jp.ndarray
    reward: jp.ndarray
    done: jp.ndarray
    v_gt: jp.ndarray
    next_obs_gt: jp.ndarray
    contacts_gt: jp.ndarray
    h_scan_gt: jp.ndarray
    vae_eps: jp.ndarray


def compute_gae(rewards, values, dones, last_val, gamma: float, gae_lambda: float):
    def _body(carry, x):
        gae, next_val = carry
        rew, val, done = x
        nonterm = 1.0 - done
        delta = rew + gamma * next_val * nonterm - val
        gae = delta + gamma * gae_lambda * nonterm * gae
        return (gae, val), gae

    _, adv = jax.lax.scan(
        _body,
        (jp.zeros_like(last_val), last_val),
        (rewards, values, dones),
        reverse=True,
    )
    return adv, adv + values


def _norm_hist(obs_hist: jp.ndarray, obs_stats: RunningStats) -> jp.ndarray:
    normed = normalize_obs(obs_hist, obs_stats)
    return normed.reshape(*obs_hist.shape[:-2], -1)


def _select_autoreset(fresh_states: EnvState, next_states: EnvState, done_mask: jp.ndarray, num_envs: int) -> EnvState:
    def _select(fresh, curr):
        if fresh.ndim == 0 or fresh.shape[0] != num_envs:
            return curr
        shape = (num_envs,) + (1,) * (fresh.ndim - 1)
        return jp.where(done_mask.reshape(shape) > 0.5, fresh, curr)

    return jax.tree_util.tree_map(_select, fresh_states, next_states)


def train_ppo_family(
    env_cfg: EnvConfig,
    train_cfg: TrainConfig,
    out_dir: Path,
    use_friction_dr: bool,
    init_ckpt: str = "",
    start_level: int = 0,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    export_policy_config_yaml(out_dir / "policy_config.yaml", env_cfg, train_cfg)

    env = A1V2Env(DEFAULT_ASSETS, env_cfg, num_envs=train_cfg.num_envs, terrain=env_cfg.terrain)
    rng = jax.random.PRNGKey(train_cfg.seed)
    rng, k_mod, k_rst, k_net = jax.random.split(rng, 4)

    if use_friction_dr and env_cfg.dr.enabled:
        mx_batched, mx_in_axes, frictions = env.make_randomized_models(k_mod)
    else:
        mx_batched, mx_in_axes = env.mx, None
        frictions = jp.full((train_cfg.num_envs,), 0.8, dtype=jp.float32)

    vmap_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, mx_in_axes, 0, None, 0, 0, 0)))
    # Family-bound curriculum: each env trains one terrain family (0=stairs, 1=slopes, 2=discrete)
    # Orthogonal 20% anchor slots (idx % 5 == 0; gcd(3, 5) == 1) uniformly sample [0..9] to prevent forgetting.
    env_families = jp.arange(train_cfg.num_envs, dtype=jp.int32) % 3
    is_anchor_env = (jp.arange(train_cfg.num_envs, dtype=jp.int32) % 5) == 0
    vmap_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, mx_in_axes, None)))

    def step_with_autoreset(states: EnvState, actions: jp.ndarray, reset_rng: jp.ndarray, progress: jp.ndarray):
        next_states, rewards = vmap_step(states, actions, mx_batched, progress)
        next_obs_clean = next_states.obs_clean

        k_rst_split, k_wrap, k_anchor = jax.random.split(reset_rng, 3)
        if env_cfg.terrain == "curriculum":
            dx = next_states.data.qpos[:, 0] - next_states.spawn_x
            exp_dx = jp.maximum(next_states.expected_dx, 1.0)
            survived_full = next_states.step_count >= env_cfg.episode_length
            promote = survived_full & (dx >= 0.50 * exp_dx)
            demote = (~survived_full) | (dx < 0.30 * exp_dx)
            delta_lvl = jp.where(promote, 1, jp.where(demote, -1, 0)).astype(jp.int32)
            raw_next = next_states.terrain_level + delta_lvl
            # legged_gym wrap-around: mastered envs (>9) uniformly revisit [0, 9]
            rand_wrap = jax.random.randint(k_wrap, (train_cfg.num_envs,), 0, 10)
            curr_next = jp.where(raw_next > 9, rand_wrap, jp.clip(raw_next, 0, 9))
            # 20% permanent uniform-level anchor envs per family prevent low-level forgetting
            rand_anchor = jax.random.randint(k_anchor, (train_cfg.num_envs,), 0, 10)
            next_levels = jp.where(is_anchor_env, rand_anchor, curr_next)
        else:
            next_levels = next_states.terrain_level

        reset_keys = jax.random.split(k_rst_split, train_cfg.num_envs)
        fresh_states = vmap_reset(
            reset_keys, mx_batched, frictions, progress, next_levels, env_families, is_anchor_env
        )
        final_states = _select_autoreset(fresh_states, next_states, next_states.done, train_cfg.num_envs)
        return final_states, rewards, next_states.done, next_obs_clean

    model = GaussianActorCritic(
        algo=train_cfg.algo,
        action_dim=env_cfg.action_dim,
        latent_dim=train_cfg.latent_dim,
        obs_dim=env_cfg.obs_dim,
        terrain_decoder=train_cfg.terrain_decoder,
        scan_dim=env_cfg.scan_nx * env_cfg.scan_ny,
    )
    if init_ckpt:
        params, obs_stats, priv_stats = load_checkpoint_npz(Path(init_ckpt))
        print(f"[V2] Warm-started from {init_ckpt}", flush=True)
    else:
        dummy_obs = jp.zeros((1, env_cfg.obs_dim))
        dummy_hist = jp.zeros((1, env_cfg.obs_dim * env_cfg.history_len))
        dummy_priv = jp.zeros((1, env_cfg.priv_dim))
        params = model.init(k_net, dummy_obs, dummy_hist, dummy_priv, k_net)
        obs_stats = init_running_stats(env_cfg.obs_dim)
        priv_stats = init_running_stats(env_cfg.priv_dim)

    steps_per_update = train_cfg.num_envs * train_cfg.unroll_length
    num_updates = max(1, train_cfg.total_steps // steps_per_update)
    total_grad_steps = num_updates * train_cfg.num_epochs * train_cfg.num_minibatches

    schedule = optax.cosine_decay_schedule(
        init_value=train_cfg.learning_rate,
        decay_steps=max(1, total_grad_steps),
        alpha=train_cfg.lr_end / train_cfg.learning_rate,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(train_cfg.max_grad_norm),
        optax.adam(learning_rate=schedule, eps=1e-5),
    )
    opt_state = optimizer.init(params)

    k_rst_init, k_anchor_init = jax.random.split(k_rst, 2)
    base_init = jp.full((train_cfg.num_envs,), int(np.clip(start_level, 0, 9)), dtype=jp.int32)
    rand_init = jax.random.randint(k_anchor_init, (train_cfg.num_envs,), 0, 10)
    init_levels = jp.where(is_anchor_env & (env_cfg.terrain == "curriculum"), rand_init, base_init)
    env_state = vmap_reset(
        jax.random.split(k_rst_init, train_cfg.num_envs),
        mx_batched,
        frictions,
        jp.float32(0.0),
        init_levels,
        env_families,
        is_anchor_env,
    )

    def make_update_step(stop_est_grad: bool):
        @jax.jit
        def _update(params, opt_state, env_state, obs_stats, priv_stats, rng, progress):
            def _rollout_step(carry, _):
                st, r = carry
                r, k_act, k_vae, k_rst_step = jax.random.split(r, 4)
                o_n = normalize_obs(st.obs, obs_stats)
                h_n = _norm_hist(st.obs_hist, obs_stats)
                p_n = normalize_obs(st.priv_obs, priv_stats)

                vae_eps = jax.random.normal(k_vae, (train_cfg.num_envs, train_cfg.latent_dim))
                out = model.apply(
                    params, o_n, h_n, p_n, k_vae, stop_est_grad=stop_est_grad, vae_eps=vae_eps
                )
                std = jp.exp(out["log_std"])
                action = out["mean"] + std * jax.random.normal(k_act, out["mean"].shape)
                log_prob = gaussian_log_prob(action, out["mean"], out["log_std"])

                next_st, reward, done, next_obs_clean = step_with_autoreset(st, action, k_rst_step, progress)
                next_o_n = normalize_obs(next_obs_clean, obs_stats)

                # Extract raw contacts (4D) and local terrain height scan (45D) from unnormalized priv_obs
                contacts_gt = st.priv_obs[:, 48:52]
                h_scan_gt = st.priv_obs[:, 63:108]

                trans = Transition(
                    obs=o_n,
                    obs_hist=h_n,
                    priv_obs=p_n,
                    action=action,
                    log_prob=log_prob,
                    value=out["value"],
                    reward=reward,
                    done=done,
                    v_gt=st.v_gt,
                    next_obs_gt=next_o_n,
                    contacts_gt=contacts_gt,
                    h_scan_gt=h_scan_gt,
                    vae_eps=vae_eps,
                )
                return (next_st, r), (trans, next_st.obs, next_st.priv_obs, next_st.metrics)

            rng, k_roll, k_boot, k_upd = jax.random.split(rng, 4)
            (env_state, _), (traj, raw_obs, raw_priv, step_metrics) = jax.lax.scan(
                _rollout_step, (env_state, k_roll), None, length=train_cfg.unroll_length
            )

            obs_stats_new = update_running_stats(obs_stats, raw_obs)
            priv_stats_new = update_running_stats(priv_stats, raw_priv)

            last_out = model.apply(
                params,
                normalize_obs(env_state.obs, obs_stats),
                _norm_hist(env_state.obs_hist, obs_stats),
                normalize_obs(env_state.priv_obs, priv_stats),
                k_boot,
                stop_est_grad=stop_est_grad,
                deterministic=True,
            )
            adv, returns = compute_gae(
                traj.reward, traj.value, traj.done, last_out["value"],
                train_cfg.gamma, train_cfg.gae_lambda,
            )
            adv = (adv - jp.mean(adv)) / (jp.std(adv) + 1e-8)

            batch_size = train_cfg.unroll_length * train_cfg.num_envs
            mb_size = batch_size // train_cfg.num_minibatches

            flat_traj = jax.tree_util.tree_map(lambda x: x.reshape((batch_size,) + x.shape[2:]), traj)
            flat_adv = adv.reshape((batch_size,))
            flat_ret = returns.reshape((batch_size,))

            ent_coef = jp.where(progress < 0.20, train_cfg.ent_coef, 0.002)

            def _loss_fn(p, mb_tr, mb_adv, mb_ret, k_mb):
                out = model.apply(
                    p,
                    mb_tr.obs,
                    mb_tr.obs_hist,
                    mb_tr.priv_obs,
                    k_mb,
                    stop_est_grad=stop_est_grad,
                    vae_eps=mb_tr.vae_eps,
                )
                new_lp = gaussian_log_prob(mb_tr.action, out["mean"], out["log_std"])
                log_ratio = new_lp - mb_tr.log_prob
                ratio = jp.exp(log_ratio)
                approx_kl = jp.mean((ratio - 1.0) - log_ratio)
                clip_frac = jp.mean((jp.abs(ratio - 1.0) > train_cfg.clip_eps).astype(jp.float32))

                pg1 = ratio * mb_adv
                pg2 = jp.clip(ratio, 1.0 - train_cfg.clip_eps, 1.0 + train_cfg.clip_eps) * mb_adv
                pg_loss = -jp.mean(jp.minimum(pg1, pg2))

                vf_loss = 0.5 * jp.mean(jp.square(out["value"] - mb_ret))
                ent = jp.mean(gaussian_entropy(out["log_std"]))

                vel_loss = jp.float32(0.0)
                rec_loss = jp.float32(0.0)
                vae_kl = jp.float32(0.0)
                vel_mae = jp.float32(0.0)
                contact_loss = jp.float32(0.0)
                height_loss = jp.float32(0.0)

                if train_cfg.algo == "asym_est":
                    vel_loss = jp.mean(jp.sum(jp.square(out["v_hat"] - mb_tr.v_gt), axis=-1))
                    vel_mae = jp.mean(jp.abs(out["v_hat"] - mb_tr.v_gt))
                    rec_loss = jp.mean(jp.square(out["o_next_hat"] - mb_tr.next_obs_gt))
                    vae_kl = -0.5 * jp.mean(
                        jp.sum(
                            1.0 + out["z_logvar"] - jp.square(out["z_mu"]) - jp.exp(out["z_logvar"]),
                            axis=-1,
                        )
                    )
                    if train_cfg.terrain_decoder:
                        contact_loss = jp.mean(
                            optax.sigmoid_binary_cross_entropy(out["contact_logits"], mb_tr.contacts_gt)
                        )
                        height_loss = jp.mean(jp.square(out["h_scan_hat"] - mb_tr.h_scan_gt))

                est_loss = (
                    train_cfg.est_vel_coef * vel_loss
                    + train_cfg.est_rec_coef * rec_loss
                    + train_cfg.est_kl_coef * vae_kl
                    + train_cfg.est_contact_coef * contact_loss
                    + train_cfg.est_height_coef * height_loss
                )
                total = pg_loss + train_cfg.vf_coef * vf_loss - ent_coef * ent + est_loss
                aux_info = {
                    "pg_loss": pg_loss,
                    "vf_loss": vf_loss,
                    "entropy": ent,
                    "approx_kl": approx_kl,
                    "clip_frac": clip_frac,
                    "vel_loss": vel_loss,
                    "vel_mae": vel_mae,
                    "rec_loss": rec_loss,
                    "vae_kl": vae_kl,
                    "contact_loss": contact_loss,
                    "height_loss": height_loss,
                }
                return total, aux_info

            grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

            def _epoch(carry, _):
                p, os_, r_ = carry
                r_, k_perm, k_mbs = jax.random.split(r_, 3)
                perm = jax.random.permutation(k_perm, batch_size)
                mb_keys = jax.random.split(k_mbs, train_cfg.num_minibatches)

                def _minibatch(c, idx_and_key):
                    p_, os__ = c
                    idx, km = idx_and_key
                    mb_tr = jax.tree_util.tree_map(lambda x: x[idx], flat_traj)
                    (_, info), grads = grad_fn(p_, mb_tr, flat_adv[idx], flat_ret[idx], km)
                    updates, os__ = optimizer.update(grads, os__, p_)
                    p_ = optax.apply_updates(p_, updates)
                    return (p_, os__), info

                indices = perm.reshape((train_cfg.num_minibatches, mb_size))
                (p, os_), infos = jax.lax.scan(_minibatch, (p, os_), (indices, mb_keys))
                return (p, os_, r_), jax.tree_util.tree_map(jp.mean, infos)

            (params, opt_state, _), epoch_infos = jax.lax.scan(
                _epoch, (params, opt_state, k_upd), None, length=train_cfg.num_epochs
            )
            train_info = jax.tree_util.tree_map(jp.mean, epoch_infos)
            train_info["mean_reward"] = jp.mean(traj.reward)
            train_info["done_rate"] = jp.mean(traj.done)
            train_info["lin_vel_err"] = jp.mean(step_metrics["lin_vel_err"])
            train_info["yaw_err"] = jp.mean(step_metrics["yaw_err"])
            train_info["action_delta"] = jp.mean(step_metrics["action_delta"])
            train_info["torque_sat"] = jp.mean(step_metrics["torque_sat"])
            train_info["undesired_contact"] = jp.mean(step_metrics["undesired_contact"])
            lvls_f = env_state.terrain_level.astype(jp.float32)
            non_anchor = (~is_anchor_env).astype(jp.float32)
            train_info["terrain_level_mean"] = jp.sum(lvls_f * non_anchor) / jp.maximum(jp.sum(non_anchor), 1.0)
            train_info["terrain_level_max"] = jp.max(lvls_f)
            for fam_i, fam_key in ((0, "lvl_stairs"), (1, "lvl_slopes"), (2, "lvl_discrete")):
                m_f = ((env_families == fam_i) & (~is_anchor_env)).astype(jp.float32)
                train_info[fam_key] = jp.sum(lvls_f * m_f) / jp.maximum(jp.sum(m_f), 1.0)
            return params, opt_state, env_state, obs_stats_new, priv_stats_new, rng, train_info

        return _update

    update_stop_grad = make_update_step(stop_est_grad=True)
    update_full_grad = make_update_step(stop_est_grad=False)
    stop_grad_cutoff = 0 if init_ckpt else int(num_updates * train_cfg.est_stop_grad_frac)

    t0 = time.perf_counter()
    t_steady = None
    progress_path = out_dir / "progress.jsonl"
    print(f"[V2] algo={train_cfg.algo} terrain={env_cfg.terrain} ep_len={env_cfg.episode_length} "
          f"H={env_cfg.history_len} envs={train_cfg.num_envs} sim_dt={env_cfg.sim_dt} "
          f"spawn_z={env_cfg.spawn_z} stance_h={env_cfg.rewards.use_stance_height} "
          f"t_dec={train_cfg.terrain_decoder} omni={env_cfg.omni_curriculum} "
          f"ts_lim={env_cfg.torque_speed_limit} start_level={start_level} "
          f"updates={num_updates} total_steps={num_updates * steps_per_update}", flush=True)

    for u in range(1, num_updates + 1):
        progress = jp.float32((u - 1) / max(1, num_updates - 1))
        fn = update_stop_grad if (train_cfg.algo == "asym_est" and u <= stop_grad_cutoff) else update_full_grad
        params, opt_state, env_state, obs_stats, priv_stats, rng, info = fn(
            params, opt_state, env_state, obs_stats, priv_stats, rng, progress
        )
        if u == 1:
            jax.block_until_ready(info["mean_reward"])
            t_steady = time.perf_counter()
        if u == 1 or u % train_cfg.log_interval_updates == 0 or u == num_updates:
            now = time.perf_counter()
            elapsed = now - t0
            steps_done = u * steps_per_update
            steady_sps = ((u - 1) * steps_per_update / max(now - t_steady, 1e-6)) if (u > 1 and t_steady) else 0.0
            row = {
                "update": u,
                "steps": int(steps_done),
                "progress": round(float(progress), 3),
                "elapsed_s": round(elapsed, 2),
                "sps": round(steps_done / max(elapsed, 1e-6), 1),
                "steady_sps": round(steady_sps, 1),
                "stop_est_grad": bool(train_cfg.algo == "asym_est" and u <= stop_grad_cutoff),
                **{k: round(float(v), 5) for k, v in info.items()},
            }
            with progress_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

        if u % train_cfg.save_interval_updates == 0 or u == num_updates:
            save_checkpoint_npz(out_dir / "latest.npz", params, obs_stats, priv_stats)

    p_loaded, os_loaded, ps_loaded = load_checkpoint_npz(out_dir / "latest.npz")
    k_chk = jax.random.PRNGKey(2026)
    o_chk = jax.random.normal(k_chk, (16, env_cfg.obs_dim))
    h_chk = jax.random.normal(k_chk, (16, env_cfg.obs_dim * env_cfg.history_len))
    pr_chk = jax.random.normal(k_chk, (16, env_cfg.priv_dim))
    ref = model.apply(params, o_chk, h_chk, pr_chk, k_chk, deterministic=True)["mean"]
    got = model.apply(p_loaded, o_chk, h_chk, pr_chk, k_chk, deterministic=True)["mean"]
    max_err = float(jp.max(jp.abs(ref - got)))
    assert max_err < 1e-5, f"Checkpoint parity failed: {max_err}"
    print(f"[V2] Done. Saved {out_dir / 'latest.npz'} (restore max_abs_err={max_err:.2e})", flush=True)


def train_rma_student(
    env_cfg: EnvConfig,
    train_cfg: TrainConfig,
    teacher_ckpt: Path,
    out_dir: Path,
    use_friction_dr: bool,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    export_policy_config_yaml(out_dir / "policy_config.yaml", env_cfg, train_cfg)

    t_params, obs_stats, priv_stats = load_checkpoint_npz(teacher_ckpt)
    teacher = GaussianActorCritic(
        algo="rma_teacher",
        action_dim=env_cfg.action_dim,
        latent_dim=train_cfg.latent_dim,
        obs_dim=env_cfg.obs_dim,
    )
    adapter = RMAStudentAdapter(latent_dim=train_cfg.latent_dim)

    env = A1V2Env(DEFAULT_ASSETS, env_cfg, num_envs=train_cfg.num_envs, terrain=env_cfg.terrain)
    rng = jax.random.PRNGKey(train_cfg.seed)
    rng, k_mod, k_rst, k_adp = jax.random.split(rng, 4)

    if use_friction_dr and env_cfg.dr.enabled:
        mx_batched, mx_in_axes, frictions = env.make_randomized_models(k_mod)
    else:
        mx_batched, mx_in_axes = env.mx, None
        frictions = jp.full((train_cfg.num_envs,), 0.8, dtype=jp.float32)

    vmap_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, mx_in_axes, 0)))
    vmap_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, mx_in_axes)))

    adp_params = adapter.init(k_adp, jp.zeros((1, env_cfg.obs_dim * env_cfg.history_len)))
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(5e-4))
    opt_state = opt.init(adp_params)

    env_state = vmap_reset(jax.random.split(k_rst, train_cfg.num_envs), mx_batched, frictions)
    steps_per_update = train_cfg.num_envs * train_cfg.unroll_length
    num_updates = max(1, train_cfg.total_steps // steps_per_update)

    @jax.jit
    def _dagger_update(adp_p, os_, st, r):
        def _rollout(carry, _):
            s, r_ = carry
            r_, k_rst_s, k_d = jax.random.split(r_, 3)
            o_n = normalize_obs(s.obs, obs_stats)
            h_n = _norm_hist(s.obs_hist, obs_stats)
            p_n = normalize_obs(s.priv_obs, priv_stats)

            z_gt = teacher.apply(t_params, o_n, h_n, p_n, k_d, deterministic=True)["z_gt"]
            z_hat = adapter.apply(adp_p, h_n)
            x = jp.concatenate([o_n, z_hat], axis=-1)
            for layer_name in ("Dense_0", "Dense_1", "Dense_2"):
                w = t_params["params"]["actor"][layer_name]["kernel"]
                b = t_params["params"]["actor"][layer_name]["bias"]
                x = jax.nn.elu(x @ w + b)
            w_out = t_params["params"]["actor"]["Dense_3"]["kernel"]
            b_out = t_params["params"]["actor"]["Dense_3"]["bias"]
            action = x @ w_out + b_out

            next_s, _ = vmap_step(s, action, mx_batched)
            fresh = vmap_reset(jax.random.split(k_rst_s, train_cfg.num_envs), mx_batched, frictions)
            next_s = _select_autoreset(fresh, next_s, next_s.done, train_cfg.num_envs)
            return (next_s, r_), (h_n, z_gt)

        r, k_r = jax.random.split(r)
        (st, _), (h_batch, z_batch) = jax.lax.scan(_rollout, (st, k_r), None, length=train_cfg.unroll_length)
        h_flat = h_batch.reshape((-1, h_batch.shape[-1]))
        z_flat = z_batch.reshape((-1, z_batch.shape[-1]))

        def _loss(p):
            pred = adapter.apply(p, h_flat)
            return jp.mean(jp.sum(jp.square(pred - z_flat), axis=-1))

        loss, grads = jax.value_and_grad(_loss)(adp_p)
        updates, os_ = opt.update(grads, os_, adp_p)
        adp_p = optax.apply_updates(adp_p, updates)
        return adp_p, os_, st, r, loss

    t0 = time.perf_counter()
    for u in range(1, num_updates + 1):
        adp_params, opt_state, env_state, rng, loss = _dagger_update(adp_params, opt_state, env_state, rng)
        if u == 1 or u % train_cfg.log_interval_updates == 0 or u == num_updates:
            row = {
                "update": u,
                "steps": int(u * steps_per_update),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "latent_mse": round(float(loss), 6),
            }
            with (out_dir / "progress.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

    merged_params = {
        "params": {
            "actor": t_params["params"]["actor"],
            "adapter": adp_params["params"]["adapter"],
        }
    }
    save_checkpoint_npz(out_dir / "latest.npz", merged_params, obs_stats, priv_stats)
    print(f"[V2] RMA Student done -> {out_dir / 'latest.npz'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="asym_est", choices=["dr_ppo", "oracle", "rma_teacher", "rma_student", "asym_est"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--sim-dt", type=float, default=0.002)
    ap.add_argument("--episode-length", type=int, default=0)
    ap.add_argument("--history-len", type=int, default=None)
    ap.add_argument("--solver-iterations", type=int, default=12)
    ap.add_argument("--ls-iterations", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--impl", default="warp", choices=["warp", "jax"])
    ap.add_argument("--terrain", default="flat", choices=["flat", "curriculum"])
    ap.add_argument("--stair-boost", action="store_true", help="Enable one-sided 12cm clearance + balanced feet_air_time=0.45")
    ap.add_argument("--per-joint-scale", action="store_true", help="Use per-joint action_scale (hip=0.30, thigh=0.70, calf=0.75)")
    ap.add_argument("--upright-trot", action="store_true", help="Legacy V2.0 gait shaping: base_height=-25, pose=-0.30, feet_air_time=0.60, trot_gait=0.35")
    ap.add_argument("--upright-stance", action="store_true", help="V2.1 P0: upright default_dof_pos (0,0.72,-1.44), spawn_z=0.34, stance-relative height (base_height=-7.0)")
    ap.add_argument("--terrain-decoder", action="store_true", help="V2.1 P1: DreamWaQ auxiliary contact + h_scan decoder heads (training-only)")
    ap.add_argument("--omni-curriculum", action="store_true", help="V2.1 P2: omnidirectional + zero-vel drills on 20%% anchor envs")
    ap.add_argument("--torque-speed-limit", action="store_true", help="V2.1 P2: linear motor torque-speed envelope (max_joint_vel=21 rad/s)")
    ap.add_argument("--v21-unified", action="store_true", help="V2.1 all-in-one preset: P0 upright-stance + per-joint-scale + stair-boost + P1 H=10 + terrain-decoder + P2 omni-curriculum + torque-speed-limit")
    ap.add_argument("--start-level", type=int, default=0, help="Initial curriculum level [0..9]")
    ap.add_argument("--no-friction-dr", action="store_true")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--teacher-ckpt", default="")
    args = ap.parse_args()

    ep_len = args.episode_length if args.episode_length > 0 else (600 if args.terrain == "curriculum" else 1000)
    hist_len = args.history_len if args.history_len is not None else (10 if args.v21_unified else 6)

    env_cfg = EnvConfig(
        sim_dt=args.sim_dt,
        episode_length=ep_len,
        history_len=hist_len,
        solver_iterations=args.solver_iterations,
        ls_iterations=args.ls_iterations,
        terrain=args.terrain,
        impl=args.impl,
    )

    if args.v21_unified:
        env_cfg.default_dof_pos = UPRIGHT_DOF_POS
        env_cfg.spawn_z = 0.34
        env_cfg.action_scale_vec = DEFAULT_PER_JOINT_ACTION_SCALE
        env_cfg.omni_curriculum = True
        env_cfg.torque_speed_limit = True
        env_cfg.rewards.use_stance_height = True
        env_cfg.rewards.base_height = -7.0
        env_cfg.rewards.orientation = -5.0
        env_cfg.rewards.pose = -0.45
        env_cfg.rewards.stand_still = -2.0
        env_cfg.rewards.undesired_contact = -2.5
        env_cfg.rewards.calf_fold = -5.0
        env_cfg.rewards.one_sided_clearance = True
        env_cfg.rewards.max_foot_height = 0.12
        env_cfg.rewards.feet_air_time = 0.45
        env_cfg.rewards.trot_gait = 0.25

    if args.stair_boost:
        env_cfg.rewards.one_sided_clearance = True
        env_cfg.rewards.max_foot_height = 0.12
        env_cfg.rewards.feet_air_time = 0.45
    if args.upright_stance:
        env_cfg.default_dof_pos = UPRIGHT_DOF_POS
        env_cfg.spawn_z = 0.34
        env_cfg.rewards.use_stance_height = True
        env_cfg.rewards.base_height = -7.0
    if args.upright_trot:
        env_cfg.rewards.base_height = -25.0
        env_cfg.rewards.pose = -0.30
        env_cfg.rewards.feet_air_time = 0.60
        env_cfg.rewards.trot_gait = 0.35
    if args.per_joint_scale:
        env_cfg.action_scale_vec = DEFAULT_PER_JOINT_ACTION_SCALE
    if args.omni_curriculum:
        env_cfg.omni_curriculum = True
    if args.torque_speed_limit:
        env_cfg.torque_speed_limit = True

    train_cfg = TrainConfig(
        algo=args.algo,
        seed=args.seed,
        num_envs=args.envs,
        total_steps=args.steps,
        terrain_decoder=bool(args.terrain_decoder or args.v21_unified),
    )
    out_dir = Path(args.out)

    if args.algo == "rma_student":
        if not args.teacher_ckpt:
            ap.error("--teacher-ckpt is required for --algo rma_student")
        train_rma_student(env_cfg, train_cfg, Path(args.teacher_ckpt), out_dir, not args.no_friction_dr)
    else:
        train_ppo_family(
            env_cfg,
            train_cfg,
            out_dir,
            not args.no_friction_dr,
            init_ckpt=args.init_ckpt,
            start_level=args.start_level,
        )


if __name__ == "__main__":
    main()
