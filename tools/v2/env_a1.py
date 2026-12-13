"""Vectorized JAX/MJX (Warp-ready) Unitree A1 locomotion environment for V2/V2.1."""
from pathlib import Path
from typing import Callable, Dict, NamedTuple, Optional, Tuple
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx

from tools.v2.config import (
    DOF_POS_LOWER,
    DOF_POS_UPPER,
    EnvConfig,
)
from tools.v2.xml_builder import build_a1_v2_xml


def quat_rotate_inv(q: jp.ndarray, v: jp.ndarray) -> jp.ndarray:
    w = q[0]
    u = q[1:4]
    t = 2.0 * jp.cross(-u, v)
    return v + w * t + jp.cross(-u, t)


def quat_to_yaw(q: jp.ndarray) -> jp.ndarray:
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class EnvState(NamedTuple):
    data: mjx.Data
    obs: jp.ndarray
    obs_hist: jp.ndarray
    priv_obs: jp.ndarray
    v_gt: jp.ndarray
    obs_clean: jp.ndarray
    last_action: jp.ndarray
    prev_last_action: jp.ndarray
    delayed_action: jp.ndarray
    cmd: jp.ndarray
    dr_params: jp.ndarray
    action_delay: jp.ndarray
    push_vel: jp.ndarray
    next_push_step: jp.ndarray
    feet_air_time: jp.ndarray
    last_contact: jp.ndarray
    terrain_level: jp.ndarray
    is_anchor: jp.ndarray
    spawn_x: jp.ndarray
    expected_dx: jp.ndarray
    step_count: jp.ndarray
    episode_return: jp.ndarray
    done: jp.ndarray
    rng: jp.ndarray
    metrics: Dict[str, jp.ndarray]


class A1V2Env:
    def __init__(
        self,
        asset_root: Path,
        cfg: EnvConfig,
        num_envs: int = 1024,
        ground_height_fn: Optional[Callable[[jp.ndarray, jp.ndarray], jp.ndarray]] = None,
        friction_override: Optional[float] = None,
        terrain: str = "flat",
    ):
        self.cfg = cfg
        self.num_envs = num_envs
        self.terrain = terrain
        if ground_height_fn is not None:
            self.ground_height_fn = ground_height_fn
        elif terrain == "curriculum":
            from tools.v2.terrain_curriculum import curriculum_ground_height
            self.ground_height_fn = curriculum_ground_height
        elif terrain == "composite":
            from tools.v2.terrain_curriculum import composite_ground_height
            self.ground_height_fn = composite_ground_height
        else:
            self.ground_height_fn = lambda x, y: jp.zeros_like(x)

        xml_str, assets = build_a1_v2_xml(
            asset_root,
            sim_dt=cfg.sim_dt,
            terrain=terrain,
            iterations=cfg.solver_iterations,
            ls_iterations=cfg.ls_iterations,
            default_dof_pos=cfg.default_dof_pos,
            spawn_z=cfg.spawn_z,
        )
        self.mj_model = mujoco.MjModel.from_xml_string(xml_str, assets=assets)
        if friction_override is not None:
            self.mj_model.geom_friction[:, 0] = friction_override

        self.impl = cfg.impl
        if self.impl != "jax":
            self.mx = mjx.put_model(self.mj_model, impl=self.impl)
            if hasattr(self.mx.opt, "_impl") and hasattr(self.mx.opt._impl, "warn_overflow"):
                self.mx = self.mx.replace(
                    opt=self.mx.opt.replace(_impl=self.mx.opt._impl.replace(warn_overflow=0))
                )
            self._data_template = mjx.make_data(
                self.mj_model,
                impl=self.impl,
                naconmax=48 * num_envs,
                njmax=320,
            )
        else:
            self.mx = mjx.put_model(self.mj_model)
            self._data_template = mjx.make_data(self.mx)

        self.trunk_body_id = int(self.mj_model.body("trunk").id)
        self.floor_geom_id = int(self.mj_model.geom("floor").id)
        self.foot_site_ids = jp.array(
            [int(self.mj_model.site(f"{leg}_foot_site").id) for leg in ("FR", "FL", "RR", "RL")],
            dtype=jp.int32,
        )
        self.contact_sensor_adrs = jp.array(
            [
                int(self.mj_model.sensor_adr[self.mj_model.sensor(f"{leg}_contact_found").id])
                for leg in ("FR", "FL", "RR", "RL")
            ],
            dtype=jp.int32,
        )
        self.undesired_contact_adrs = jp.array(
            [
                int(self.mj_model.sensor_adr[self.mj_model.sensor(f"{leg}_{part}_contact_found").id])
                for leg in ("FR", "FL", "RR", "RL")
                for part in ("thigh", "calf")
            ],
            dtype=jp.int32,
        )

        self.q0 = jp.array(cfg.default_dof_pos, dtype=jp.float32)
        self.dof_lower = jp.array(DOF_POS_LOWER, dtype=jp.float32)
        self.dof_upper = jp.array(DOF_POS_UPPER, dtype=jp.float32)
        self.action_scale_vec = jp.array(cfg.action_scale_12, dtype=jp.float32)
        self.soft_lower = self.q0 + 0.95 * (self.dof_lower - self.q0)
        self.soft_upper = self.q0 + 0.95 * (self.dof_upper - self.q0)
        self.total_mass = float(jp.sum(self.mj_model.body_mass))

        xs = (jp.arange(cfg.scan_nx) - (cfg.scan_nx - 1) / 2.0) * cfg.scan_dx
        ys = (jp.arange(cfg.scan_ny) - (cfg.scan_ny - 1) / 2.0) * cfg.scan_dy
        gx, gy = jp.meshgrid(xs, ys, indexing="ij")
        self.scan_offsets_x = gx.reshape(-1)
        self.scan_offsets_y = gy.reshape(-1)

    def make_randomized_models(self, rng: jp.ndarray) -> Tuple[mjx.Model, object, jp.ndarray]:
        if not self.cfg.dr.enabled:
            return self.mx, None, jp.full((self.num_envs,), 0.8, dtype=jp.float32)

        lo, hi = self.cfg.dr.friction_range
        frictions = jax.random.uniform(rng, (self.num_envs,), minval=lo, maxval=hi)
        base_friction = self.mx.geom_friction

        def _set_friction(mu):
            return base_friction.at[self.floor_geom_id, 0].set(mu)

        batched_friction = jax.vmap(_set_friction)(frictions)
        mx_batched = self.mx.replace(geom_friction=batched_friction)
        in_axes = jax.tree_util.tree_map(lambda _: None, self.mx)
        in_axes = in_axes.replace(geom_friction=0)
        return mx_batched, in_axes, frictions

    def _sample_command(
        self,
        rng: jp.ndarray,
        progress: jp.ndarray,
        is_anchor: jp.ndarray = jp.bool_(False),
    ) -> jp.ndarray:
        ramp = jp.clip((progress - 0.30) / 0.40, 0.0, 1.0)
        k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(rng, 8)

        if self.terrain == "curriculum":
            vx_lo = 0.25 + ramp * (0.40 - 0.25)
            vx_hi = 0.55 + ramp * (0.90 - 0.55)
            vy_lane = 0.15 if self.cfg.omni_curriculum else 0.08
            wz_lane = 0.25 if self.cfg.omni_curriculum else 0.12
            lane_cmd = jp.array(
                [
                    jax.random.uniform(k1, (), minval=vx_lo, maxval=vx_hi),
                    jax.random.uniform(k2, (), minval=-vy_lane, maxval=vy_lane),
                    jax.random.uniform(k3, (), minval=-wz_lane, maxval=wz_lane),
                ],
                dtype=jp.float32,
            )
            if not self.cfg.omni_curriculum:
                return lane_cmd

            # Anchor envs (20%) drill full omnidirectional tracking + zero-velocity stand-still
            # without disrupting the 80% lane-progression envs.
            omni_vx = jax.random.uniform(k4, (), minval=-0.40 * ramp, maxval=0.55 + 0.45 * ramp)
            omni_vy = jax.random.uniform(k5, (), minval=-0.35 * ramp - 0.08, maxval=0.35 * ramp + 0.08)
            omni_wz = jax.random.uniform(k6, (), minval=-0.80 * ramp - 0.12, maxval=0.80 * ramp + 0.12)
            is_stop = jax.random.bernoulli(k7, ramp * 0.15)
            omni_cmd = jp.where(is_stop, jp.zeros(3, dtype=jp.float32), jp.array([omni_vx, omni_vy, omni_wz], dtype=jp.float32))
            return jp.where(is_anchor, omni_cmd, lane_cmd)

        vx_lo = 0.15 + ramp * (self.cfg.cmd_vx_range[0] - 0.15)
        vx_hi = 0.45 + ramp * (self.cfg.cmd_vx_range[1] - 0.45)
        vy_max = 0.10 + ramp * (self.cfg.cmd_vy_range[1] - 0.10)
        wz_max = 0.20 + ramp * (self.cfg.cmd_wz_range[1] - 0.20)
        stop_prob = ramp * self.cfg.cmd_stop_prob

        vx = jax.random.uniform(k1, (), minval=vx_lo, maxval=vx_hi)
        vy = jax.random.uniform(k2, (), minval=-vy_max, maxval=vy_max)
        wz = jax.random.uniform(k3, (), minval=-wz_max, maxval=wz_max)
        is_stop = jax.random.bernoulli(k8, stop_prob)
        cmd = jp.array([vx, vy, wz], dtype=jp.float32)
        return jp.where(is_stop, jp.zeros(3, dtype=jp.float32), cmd)

    def _sample_dr(self, rng: jp.ndarray, friction_val: jp.ndarray) -> Tuple[jp.ndarray, jp.ndarray]:
        dr = self.cfg.dr
        if not dr.enabled:
            params = jp.array([friction_val, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=jp.float32)
            return params, jp.int32(0)

        ks = jax.random.split(rng, 7)
        payload = jax.random.uniform(ks[0], (), minval=dr.payload_mass_range[0], maxval=dr.payload_mass_range[1])
        com = jax.random.uniform(ks[1], (3,), minval=dr.com_offset_range[0], maxval=dr.com_offset_range[1])
        kp_s = jax.random.uniform(ks[2], (), minval=dr.kp_scale_range[0], maxval=dr.kp_scale_range[1])
        kd_s = jax.random.uniform(ks[3], (), minval=dr.kd_scale_range[0], maxval=dr.kd_scale_range[1])
        tau_s = jax.random.uniform(ks[4], (), minval=dr.torque_scale_range[0], maxval=dr.torque_scale_range[1])
        delay = jax.random.randint(ks[5], (), 0, dr.max_action_delay_steps + 1)
        params = jp.array(
            [friction_val, payload, com[0], com[1], com[2], kp_s, kd_s, tau_s],
            dtype=jp.float32,
        )
        return params, delay

    def _compute_obs(
        self,
        data: mjx.Data,
        cmd: jp.ndarray,
        last_action: jp.ndarray,
        dr_params: jp.ndarray,
        push_vel: jp.ndarray,
        rng: jp.ndarray,
    ) -> Tuple[jp.ndarray, jp.ndarray, jp.ndarray, jp.ndarray, jp.ndarray]:
        sc = self.cfg.obs_scales
        quat = data.qpos[3:7]
        v_gt = quat_rotate_inv(quat, data.qvel[0:3])
        omega_b = data.qvel[3:6]
        g_b = quat_rotate_inv(quat, jp.array([0.0, 0.0, -1.0], dtype=jp.float32))
        q_rel = data.qpos[7:19] - self.q0
        dq = data.qvel[6:18]

        cmd_scaled = jp.array(
            [cmd[0] * sc.cmd_lin_vel, cmd[1] * sc.cmd_lin_vel, cmd[2] * sc.cmd_ang_vel],
            dtype=jp.float32,
        )

        obs_clean = jp.concatenate([
            omega_b * sc.ang_vel,
            g_b * sc.gravity,
            cmd_scaled,
            q_rel * sc.dof_pos,
            dq * sc.dof_vel,
            last_action * sc.action,
        ])
        obs_clean = jp.clip(obs_clean, -sc.obs_clip, sc.obs_clip)

        dr = self.cfg.dr
        lvl = dr.noise_level if dr.enabled else 0.0
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        n_omega = jax.random.normal(k1, (3,)) * (dr.gyro_noise * lvl * sc.ang_vel)
        n_grav = jax.random.normal(k2, (3,)) * (dr.gravity_noise * lvl * sc.gravity)
        n_q = jax.random.normal(k3, (12,)) * (dr.dof_pos_noise * lvl * sc.dof_pos)
        n_dq = jax.random.normal(k4, (12,)) * (dr.dof_vel_noise * lvl * sc.dof_vel)
        noise = jp.concatenate([n_omega, n_grav, jp.zeros(3), n_q, n_dq, jp.zeros(12)])
        obs_noisy = jp.clip(obs_clean + noise, -sc.obs_clip, sc.obs_clip)

        contact_raw = data.sensordata[self.contact_sensor_adrs]
        contacts = (contact_raw > 0.0).astype(jp.float32)

        yaw = quat_to_yaw(quat)
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        wx = data.qpos[0] + cy * self.scan_offsets_x - sy * self.scan_offsets_y
        wy = data.qpos[1] + sy * self.scan_offsets_x + cy * self.scan_offsets_y
        h_scan = jp.clip(data.qpos[2] - self.ground_height_fn(wx, wy), -1.0, 1.0)

        priv_obs = jp.concatenate([
            obs_clean,
            v_gt,
            contacts,
            dr_params,
            push_vel,
            h_scan,
        ])

        return obs_noisy, obs_clean, priv_obs, v_gt, contacts

    def reset(
        self,
        rng: jp.ndarray,
        mx: Optional[mjx.Model] = None,
        friction_val: Optional[jp.ndarray] = None,
        progress: jp.ndarray = jp.float32(1.0),
        terrain_level: jp.ndarray = jp.int32(0),
        terrain_family: jp.ndarray = jp.int32(-1),
        is_anchor: jp.ndarray = jp.bool_(False),
    ) -> EnvState:
        mx = self.mx if mx is None else mx
        mu = jp.float32(0.8) if friction_val is None else jp.float32(friction_val)
        lvl = jp.clip(jp.asarray(terrain_level, dtype=jp.int32), 0, 9)
        anchor_flag = jp.asarray(is_anchor, dtype=jp.bool_)

        k_pos, k_yaw, k_q, k_cmd, k_dr, k_push, k_obs, k_next = jax.random.split(rng, 8)
        if self.terrain == "curriculum":
            from tools.v2.terrain_curriculum import NUM_FAMILIES, lane_spawn_xy
            fam_rand = jax.random.randint(k_pos, (), 0, NUM_FAMILIES)
            fam_in = jp.asarray(terrain_family, dtype=jp.int32)
            fam = jp.where(fam_in >= 0, jp.clip(fam_in, 0, NUM_FAMILIES - 1), fam_rand)
            x, y = lane_spawn_xy(fam, lvl)
            yaw = jax.random.uniform(k_yaw, (), minval=-0.10, maxval=0.10)
        else:
            xy = jax.random.uniform(k_pos, (2,), minval=-0.25, maxval=0.25)
            x, y = xy[0], xy[1]
            yaw = jax.random.uniform(k_yaw, (), minval=-jp.pi, maxval=jp.pi)

        quat = jp.array([jp.cos(yaw * 0.5), 0.0, 0.0, jp.sin(yaw * 0.5)], dtype=jp.float32)

        q_init = self.q0 + jax.random.uniform(k_q, (12,), minval=-0.05, maxval=0.05)
        q_init = jp.clip(q_init, self.dof_lower, self.dof_upper)
        z0 = self.ground_height_fn(x, y) + self.cfg.spawn_z

        qpos = jp.concatenate([jp.array([x, y, z0], dtype=jp.float32), quat, q_init])
        qvel = jp.zeros(18, dtype=jp.float32)
        ctrl = jp.zeros(12, dtype=jp.float32)

        data = self._data_template.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(mx, data)

        cmd = self._sample_command(k_cmd, progress, anchor_flag)
        dr_params, action_delay = self._sample_dr(k_dr, mu)
        last_action = jp.zeros(12, dtype=jp.float32)
        push_vel = jp.zeros(3, dtype=jp.float32)

        obs, obs_clean, priv_obs, v_gt, contacts = self._compute_obs(
            data, cmd, last_action, dr_params, push_vel, k_obs
        )
        obs_hist = jp.broadcast_to(obs[None, :], (self.cfg.history_len, self.cfg.obs_dim))

        p_lo, p_hi = self.cfg.dr.push_interval_steps
        next_push = jax.random.randint(k_push, (), p_lo, p_hi + 1)

        metrics = {
            "lin_vel_err": jp.float32(0.0),
            "yaw_err": jp.float32(0.0),
            "cot_num": jp.float32(0.0),
            "cot_den": jp.float32(1e-6),
            "action_delta": jp.float32(0.0),
            "torque_sat": jp.float32(0.0),
            "stumble": jp.float32(0.0),
            "undesired_contact": jp.float32(0.0),
        }

        return EnvState(
            data=data,
            obs=obs,
            obs_hist=obs_hist,
            priv_obs=priv_obs,
            v_gt=v_gt,
            obs_clean=obs_clean,
            last_action=last_action,
            prev_last_action=last_action,
            delayed_action=last_action,
            cmd=cmd,
            dr_params=dr_params,
            action_delay=action_delay,
            push_vel=push_vel,
            next_push_step=next_push,
            feet_air_time=jp.zeros(4, dtype=jp.float32),
            last_contact=contacts,
            terrain_level=lvl,
            is_anchor=anchor_flag,
            spawn_x=jp.float32(x),
            expected_dx=jp.float32(0.0),
            step_count=jp.int32(0),
            episode_return=jp.float32(0.0),
            done=jp.float32(0.0),
            rng=k_next,
            metrics=metrics,
        )

    def step(
        self,
        state: EnvState,
        action: jp.ndarray,
        mx: Optional[mjx.Model] = None,
        progress: jp.ndarray = jp.float32(1.0),
    ) -> Tuple[EnvState, jp.ndarray]:
        mx = self.mx if mx is None else mx
        action = jp.clip(action, -1.0, 1.0)

        eff_action = jp.where(state.action_delay > 0, state.delayed_action, action)
        q_des = jp.clip(self.q0 + self.action_scale_vec * eff_action, self.dof_lower, self.dof_upper)

        kp = self.cfg.kp * state.dr_params[5]
        kd = self.cfg.kd * state.dr_params[6]
        tau_scale = state.dr_params[7]
        tau_lim = self.cfg.torque_limit

        payload_m = state.dr_params[1]
        com_off = state.dr_params[2:5]
        f_payload = jp.array([0.0, 0.0, -payload_m * 9.81], dtype=jp.float32)
        t_payload = jp.cross(com_off, f_payload)
        xfrc = state.data.xfrc_applied.at[self.trunk_body_id, :3].set(f_payload)
        xfrc = xfrc.at[self.trunk_body_id, 3:6].set(t_payload)
        data = state.data.replace(xfrc_applied=xfrc)

        k_push_dir, k_push_mag, k_push_int, k_cmd, k_obs, k_next = jax.random.split(state.rng, 6)
        do_push = (
            self.cfg.dr.enabled
            & self.cfg.dr.push_enabled
            & (progress >= 0.25)
            & (state.step_count >= state.next_push_step)
        )
        angle = jax.random.uniform(k_push_dir, (), minval=-jp.pi, maxval=jp.pi)
        mag = jax.random.uniform(
            k_push_mag,
            (),
            minval=self.cfg.dr.push_vel_range[0],
            maxval=self.cfg.dr.push_vel_range[1],
        )
        impulse = jp.array([mag * jp.cos(angle), mag * jp.sin(angle), 0.0], dtype=jp.float32)
        new_qvel = jp.where(do_push, data.qvel.at[:3].add(impulse), data.qvel)
        data = data.replace(qvel=new_qvel)

        p_lo, p_hi = self.cfg.dr.push_interval_steps
        next_push_step = jp.where(
            do_push,
            state.step_count + jax.random.randint(k_push_int, (), p_lo, p_hi + 1),
            state.next_push_step,
        )
        push_vel = jp.where(do_push, impulse, state.push_vel * 0.9)

        use_ts_limit = self.cfg.torque_speed_limit
        max_jvel = self.cfg.max_joint_vel

        def substep(d, _):
            q = d.qpos[7:19]
            dq = d.qvel[6:18]
            raw_tau = (kp * (q_des - q) - kd * dq) * tau_scale
            if use_ts_limit:
                tau_hi = tau_lim * (1.0 - jp.clip(jp.maximum(dq, 0.0) / max_jvel, 0.0, 1.0))
                tau_lo = -tau_lim * (1.0 - jp.clip(jp.maximum(-dq, 0.0) / max_jvel, 0.0, 1.0))
                tau = jp.clip(raw_tau, tau_lo, tau_hi)
            else:
                tau = jp.clip(raw_tau, -tau_lim, tau_lim)
            d = mjx.step(mx, d.replace(ctrl=tau))
            return d, (tau, dq)

        data, (taus, dqs) = jax.lax.scan(substep, data, None, length=self.cfg.n_substeps)
        mean_tau = jp.mean(taus, axis=0)
        mean_power = jp.mean(jp.sum(jp.abs(taus * dqs), axis=-1))
        pos_power = jp.mean(jp.sum(jp.maximum(taus * dqs, 0.0), axis=-1))

        step_count = state.step_count + 1
        expected_dx = state.expected_dx + jp.maximum(state.cmd[0], 0.0) * self.cfg.ctrl_dt
        resample = (step_count % self.cfg.cmd_resample_steps) == 0
        new_cmd = self._sample_command(k_cmd, progress, state.is_anchor)
        cmd = jp.where(resample, new_cmd, state.cmd)

        obs, obs_clean, priv_obs, v_gt, contacts = self._compute_obs(
            data, cmd, action, state.dr_params, push_vel, k_obs
        )
        obs_hist = jp.concatenate([state.obs_hist[1:], obs[None, :]], axis=0)

        rw = self.cfg.rewards
        sigma = 0.35 - (0.35 - rw.tracking_sigma) * jp.clip(progress / 0.50, 0.0, 1.0)
        quat = data.qpos[3:7]
        g_b = quat_rotate_inv(quat, jp.array([0.0, 0.0, -1.0], dtype=jp.float32))
        omega_b = data.qvel[3:6]

        lin_vel_err_sq = jp.sum(jp.square(cmd[:2] - v_gt[:2]))
        yaw_err_sq = jp.square(cmd[2] - omega_b[2])
        r_lin = jp.exp(-lin_vel_err_sq / sigma)
        r_ang = jp.exp(-yaw_err_sq / sigma)

        r_lin_z = jp.square(v_gt[2])
        r_ang_xy = jp.sum(jp.square(omega_b[:2]))
        r_orient = jp.sum(jp.square(g_b[:2]))

        foot_pos = data.site_xpos[self.foot_site_ids]
        foot_ground_z = self.ground_height_fn(foot_pos[:, 0], foot_pos[:, 1])
        if rw.use_stance_height:
            stance_sum = jp.sum(contacts)
            stance_z = jp.sum(contacts * foot_ground_z) / jp.maximum(stance_sum, 1.0)
            terrain_z = jp.where(stance_sum > 0.5, stance_z, jp.mean(foot_ground_z))
        else:
            terrain_z = jp.mean(foot_ground_z)
        rel_base_z = data.qpos[2] - terrain_z
        r_height = jp.square(rel_base_z - rw.target_base_height)

        first_contact = (state.feet_air_time > 0.0) & (contacts > 0.5)
        feet_air_time = state.feet_air_time + self.cfg.ctrl_dt
        moving = (jp.linalg.norm(cmd[:2]) > 0.05) | (jp.abs(cmd[2]) > 0.05)
        r_air = jp.sum((feet_air_time - 0.25) * first_contact) * moving.astype(jp.float32)
        feet_air_time = feet_air_time * (1.0 - contacts)

        # Optional diagonal trot shaping: FR+RL vs FL+RR in-phase,
        # the two diagonal pairs anti-phase. Inactive when rw.trot_gait == 0.0.
        diag_sync = (1.0 - jp.abs(contacts[0] - contacts[3])) + (1.0 - jp.abs(contacts[1] - contacts[2]))
        diag_anti = jp.abs(contacts[0] - contacts[1]) + jp.abs(contacts[2] - contacts[3])
        r_trot = 0.25 * (diag_sync + diag_anti) * moving.astype(jp.float32)

        foot_rel_z = foot_pos[:, 2] - foot_ground_z
        swing = 1.0 - contacts
        if rw.one_sided_clearance:
            # Penalize only under-lifting below target clearance; never penalize lifting higher
            r_clearance = jp.sum(jp.square(jp.maximum(rw.max_foot_height - foot_rel_z, 0.0)) * swing)
        else:
            r_clearance = jp.sum(jp.square(foot_rel_z - rw.max_foot_height) * swing)

        foot_vel_xy = jp.linalg.norm(
            (foot_pos[:, :2] - state.data.site_xpos[self.foot_site_ids][:, :2]) / self.cfg.ctrl_dt,
            axis=-1,
        )
        stumble_flag = jp.any((contacts > 0.5) & (foot_vel_xy > 1.2)).astype(jp.float32)
        undesired_hits = jp.sum((data.sensordata[self.undesired_contact_adrs] > 0.0).astype(jp.float32))

        d1 = action - state.last_action
        d2 = action - 2.0 * state.last_action + state.prev_last_action
        r_act_rate = jp.sum(jp.square(d1))
        r_act_2nd = jp.sum(jp.square(d2))

        r_torques = jp.sum(jp.square(mean_tau))
        q = data.qpos[7:19]
        out_of_limits = jp.maximum(self.soft_lower - q, 0.0) + jp.maximum(q - self.soft_upper, 0.0)
        r_limits = jp.sum(out_of_limits)
        r_pose = jp.sum(jp.square(q - self.q0))
        r_calf_fold = jp.sum(jp.square(jp.maximum(-2.20 - q[2::3], 0.0)))
        r_stand = jp.sum(jp.square(q - self.q0)) * (1.0 - moving.astype(jp.float32))

        bad_orient = g_b[2] > -0.25
        low_base = rel_base_z < 0.13
        has_nan = jp.any(jp.isnan(data.qpos)) | jp.any(jp.isnan(data.qvel))
        terminated = bad_orient | low_base | has_nan
        truncated = step_count >= self.cfg.episode_length
        done = (terminated | truncated).astype(jp.float32)

        reward = (
            rw.tracking_lin_vel * r_lin
            + rw.tracking_ang_vel * r_ang
            + rw.lin_vel_z * r_lin_z
            + rw.ang_vel_xy * r_ang_xy
            + rw.orientation * r_orient
            + rw.base_height * r_height
            + rw.feet_air_time * r_air
            + rw.trot_gait * r_trot
            + rw.feet_clearance * r_clearance
            + rw.stumble * stumble_flag
            + rw.undesired_contact * undesired_hits
            + rw.calf_fold * r_calf_fold
            + rw.action_rate * r_act_rate
            + rw.action_smoothness_2nd * r_act_2nd
            + rw.torques * r_torques
            + rw.power * mean_power
            + rw.dof_pos_limits * r_limits
            + rw.pose * r_pose
            + rw.stand_still * r_stand
            + rw.termination * terminated.astype(jp.float32)
        ) * self.cfg.ctrl_dt
        reward = jp.where(has_nan, jp.float32(-10.0), reward)

        step_dist = jp.linalg.norm(v_gt[:2]) * self.cfg.ctrl_dt
        cot_num = pos_power * self.cfg.ctrl_dt
        cot_den = (self.total_mass + payload_m) * 9.81 * jp.maximum(step_dist, 1e-6)
        torque_sat = jp.mean((jp.abs(taus) >= 0.98 * tau_lim).astype(jp.float32))

        metrics = {
            "lin_vel_err": jp.sqrt(lin_vel_err_sq),
            "yaw_err": jp.abs(cmd[2] - omega_b[2]),
            "cot_num": cot_num,
            "cot_den": cot_den,
            "action_delta": jp.linalg.norm(d1),
            "torque_sat": torque_sat,
            "stumble": stumble_flag,
            "undesired_contact": undesired_hits,
        }

        next_state = EnvState(
            data=data,
            obs=obs,
            obs_hist=obs_hist,
            priv_obs=priv_obs,
            v_gt=v_gt,
            obs_clean=obs_clean,
            last_action=action,
            prev_last_action=state.last_action,
            delayed_action=action,
            cmd=cmd,
            dr_params=state.dr_params,
            action_delay=state.action_delay,
            push_vel=push_vel,
            next_push_step=next_push_step,
            feet_air_time=feet_air_time,
            last_contact=contacts,
            terrain_level=state.terrain_level,
            is_anchor=state.is_anchor,
            spawn_x=state.spawn_x,
            expected_dx=expected_dx,
            step_count=step_count,
            episode_return=state.episode_return + reward,
            done=done,
            rng=k_next,
            metrics=metrics,
        )
        return next_state, reward
