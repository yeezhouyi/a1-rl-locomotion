"""Unified V2/V2.1 configuration and policy_config.yaml exporter.

Single source of truth shared between JAX/MJX training, Python OOD evaluation,
PyTorch/ONNX export, and Phase 3 C++17 deployment.
Frozen Phase 1 baseline (fix2): Kp=30.0, Kd=0.8 (explicit PD aligned with V1-GPU),
sim_dt=0.002, action_rate=-0.15, action_smoothness_2nd=-0.05, max_foot_height=0.10.
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Tuple
import yaml


JOINT_NAMES: Tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

DEFAULT_DOF_POS: Tuple[float, ...] = (
    0.0, 0.9, -1.8,
    0.0, 0.9, -1.8,
    0.0, 0.9, -1.8,
    0.0, 0.9, -1.8,
)

# V2.1 upright stance: rigid height 0.321 m, loaded equilibrium ~0.28 m (spawn_z=0.34 m)
UPRIGHT_DOF_POS: Tuple[float, ...] = (
    0.0, 0.72, -1.44,
    0.0, 0.72, -1.44,
    0.0, 0.72, -1.44,
    0.0, 0.72, -1.44,
)

DOF_POS_LOWER: Tuple[float, ...] = (
    -0.802851, -1.0472, -2.69653,
    -0.802851, -1.0472, -2.69653,
    -0.802851, -1.0472, -2.69653,
    -0.802851, -1.0472, -2.69653,
)

DEFAULT_PER_JOINT_ACTION_SCALE: Tuple[float, ...] = (
    0.30, 0.70, 0.75,
    0.30, 0.70, 0.75,
    0.30, 0.70, 0.75,
    0.30, 0.70, 0.75,
)

DOF_POS_UPPER: Tuple[float, ...] = (
    0.802851, 4.18879, -0.916298,
    0.802851, 4.18879, -0.916298,
    0.802851, 4.18879, -0.916298,
    0.802851, 4.18879, -0.916298,
)


@dataclass
class ObsScales:
    ang_vel: float = 0.25
    gravity: float = 1.0
    cmd_lin_vel: float = 1.0
    cmd_ang_vel: float = 1.0
    dof_pos: float = 1.0
    dof_vel: float = 0.05
    action: float = 1.0
    obs_clip: float = 10.0


@dataclass
class DRConfig:
    enabled: bool = True
    friction_range: Tuple[float, float] = (0.35, 1.25)
    kp_scale_range: Tuple[float, float] = (0.85, 1.15)
    kd_scale_range: Tuple[float, float] = (0.85, 1.15)
    torque_scale_range: Tuple[float, float] = (0.88, 1.12)
    payload_mass_range: Tuple[float, float] = (-1.0, 1.5)
    com_offset_range: Tuple[float, float] = (-0.04, 0.04)
    max_action_delay_steps: int = 1
    push_enabled: bool = True
    push_interval_steps: Tuple[int, int] = (250, 400)
    push_vel_range: Tuple[float, float] = (0.5, 1.2)
    noise_level: float = 1.0
    gyro_noise: float = 0.15
    gravity_noise: float = 0.04
    dof_pos_noise: float = 0.02
    dof_vel_noise: float = 1.0


@dataclass
class RewardWeights:
    tracking_lin_vel: float = 3.0
    tracking_ang_vel: float = 1.2
    tracking_sigma: float = 0.15
    lin_vel_z: float = -1.0
    ang_vel_xy: float = -0.05
    orientation: float = -3.0
    base_height: float = -2.0
    target_base_height: float = 0.28
    use_stance_height: bool = False  # True via --upright-stance: height relative to stance feet
    feet_air_time: float = 0.4
    trot_gait: float = 0.0  # >0 via --upright-trot / --v21-unified: diagonal trot phase shaping
    feet_clearance: float = -0.5
    max_foot_height: float = 0.10
    one_sided_clearance: bool = False  # True via --stair-boost: penalize only under-lifting
    stumble: float = -1.5
    undesired_contact: float = 0.0  # <0 via --v21-unified: penalize thigh/calf knee ground contact
    calf_fold: float = 0.0          # <0 via --v21-unified: soft guard against calf over-folding (< -2.20 rad)
    action_rate: float = -0.15
    action_smoothness_2nd: float = -0.05
    torques: float = -0.0002
    power: float = -0.001
    dof_pos_limits: float = -1.5
    pose: float = -0.15
    stand_still: float = -0.5
    termination: float = -20.0


@dataclass
class EnvConfig:
    sim_dt: float = 0.002
    ctrl_dt: float = 0.02
    solver_iterations: int = 12
    ls_iterations: int = 20
    terrain: str = "flat"
    episode_length: int = 1000
    history_len: int = 6
    obs_dim: int = 45
    action_dim: int = 12
    priv_dim: int = 108
    scan_nx: int = 9
    scan_ny: int = 5
    scan_dx: float = 0.12
    scan_dy: float = 0.10
    kp: float = 30.0
    kd: float = 0.8
    torque_limit: float = 33.5
    torque_speed_limit: bool = False  # True via --torque-speed-limit: linear motor torque-speed envelope
    max_joint_vel: float = 21.0       # Unitree A1 nominal no-load joint speed (rad/s)
    action_scale: float = 0.5
    action_scale_vec: Tuple[float, ...] = ()
    default_dof_pos: Tuple[float, ...] = DEFAULT_DOF_POS
    spawn_z: float = 0.30
    omni_curriculum: bool = False     # True via --omni-curriculum: omni + zero-vel drills on anchor envs
    cmd_vx_range: Tuple[float, float] = (-0.6, 1.2)
    cmd_vy_range: Tuple[float, float] = (-0.4, 0.4)
    cmd_wz_range: Tuple[float, float] = (-0.8, 0.8)
    cmd_stop_prob: float = 0.10
    cmd_resample_steps: int = 250
    impl: str = "warp"
    obs_scales: ObsScales = field(default_factory=ObsScales)
    dr: DRConfig = field(default_factory=DRConfig)
    rewards: RewardWeights = field(default_factory=RewardWeights)

    @property
    def n_substeps(self) -> int:
        return int(round(self.ctrl_dt / self.sim_dt))

    @property
    def action_scale_12(self) -> Tuple[float, ...]:
        if len(self.action_scale_vec) == 12:
            return tuple(float(v) for v in self.action_scale_vec)
        return (float(self.action_scale),) * 12


@dataclass
class TrainConfig:
    algo: str = "asym_est"
    seed: int = 0
    num_envs: int = 1024
    total_steps: int = 30_000_000
    unroll_length: int = 24
    num_minibatches: int = 8
    num_epochs: int = 4
    learning_rate: float = 3e-4
    lr_end: float = 5e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 1.0
    latent_dim: int = 16
    est_vel_coef: float = 1.0
    est_rec_coef: float = 0.2
    est_kl_coef: float = 0.01
    terrain_decoder: bool = False  # True via --terrain-decoder: aux contact + h_scan decoder heads
    est_contact_coef: float = 0.2
    est_height_coef: float = 0.5
    est_stop_grad_frac: float = 0.20
    log_interval_updates: int = 10
    save_interval_updates: int = 100


def export_policy_config_yaml(
    path: Path,
    env_cfg: EnvConfig,
    train_cfg: TrainConfig,
) -> Path:
    """Write policy_config.yaml shared verbatim by Python and C++17 deploy."""
    payload: Dict = {
        "schema_version": 2,
        "algo": train_cfg.algo,
        "terrain": env_cfg.terrain,
        "obs_dim": env_cfg.obs_dim,
        "history_len": env_cfg.history_len,
        "history_flat_dim": env_cfg.obs_dim * env_cfg.history_len,
        "action_dim": env_cfg.action_dim,
        "latent_dim": train_cfg.latent_dim,
        "terrain_decoder": bool(train_cfg.terrain_decoder),
        "ctrl_dt": env_cfg.ctrl_dt,
        "sim_dt": env_cfg.sim_dt,
        "solver_iterations": env_cfg.solver_iterations,
        "kp": env_cfg.kp,
        "kd": env_cfg.kd,
        "torque_limit": env_cfg.torque_limit,
        "torque_speed_limit": bool(env_cfg.torque_speed_limit),
        "max_joint_vel": float(env_cfg.max_joint_vel),
        "action_scale": env_cfg.action_scale,
        "action_scale_vec": list(env_cfg.action_scale_12),
        "spawn_z": float(env_cfg.spawn_z),
        "joint_names": list(JOINT_NAMES),
        "default_dof_pos": list(env_cfg.default_dof_pos),
        "dof_pos_lower": list(DOF_POS_LOWER),
        "dof_pos_upper": list(DOF_POS_UPPER),
        "obs_scales": asdict(env_cfg.obs_scales),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path
