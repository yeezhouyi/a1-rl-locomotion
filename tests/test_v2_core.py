"""Pure-CPU unit tests for V2/V2.1 configuration, terrain geometry, and C++ deployment contracts."""
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import yaml

from tools.v2.config import (
    DEFAULT_PER_JOINT_ACTION_SCALE,
    DEFAULT_DOF_POS,
    DOF_POS_LOWER,
    DOF_POS_UPPER,
    JOINT_NAMES,
    UPRIGHT_DOF_POS,
    EnvConfig,
    TrainConfig,
    export_policy_config_yaml,
)
from tools.v2.terrain_curriculum import (
    NUM_LEVELS,
    STAIR_NUM_STEPS,
    append_composite_course_geoms,
    append_curriculum_geoms,
    append_single_lane_geoms,
    composite_ground_height,
    curriculum_ground_height,
    discrete_amp_m,
    lane_center_xy,
    slope_angle_rad,
    stair_params,
)


def test_v2_env_config_contracts():
    cfg = EnvConfig()
    assert cfg.obs_dim == 45
    assert cfg.priv_dim == 108
    assert cfg.action_dim == 12
    assert abs(cfg.sim_dt - 0.002) < 1e-9
    assert abs(cfg.ctrl_dt - 0.02) < 1e-9
    assert abs(cfg.kp - 30.0) < 1e-6
    assert abs(cfg.kd - 0.8) < 1e-6
    assert len(JOINT_NAMES) == 12
    for q0, lo, hi in zip(DEFAULT_DOF_POS, DOF_POS_LOWER, DOF_POS_UPPER):
        assert lo < q0 < hi
    for q0, lo, hi in zip(UPRIGHT_DOF_POS, DOF_POS_LOWER, DOF_POS_UPPER):
        assert lo < q0 < hi


def test_v21_policy_config_export_roundtrip():
    env_cfg = EnvConfig(
        history_len=10,
        default_dof_pos=UPRIGHT_DOF_POS,
        spawn_z=0.34,
        action_scale_vec=DEFAULT_PER_JOINT_ACTION_SCALE,
        torque_speed_limit=True,
    )
    train_cfg = TrainConfig(terrain_decoder=True)
    with tempfile.TemporaryDirectory() as tmp:
        out_path = export_policy_config_yaml(Path(tmp) / "policy_config.yaml", env_cfg, train_cfg)
        loaded = yaml.safe_load(out_path.read_text(encoding="utf-8"))
        assert loaded["history_len"] == 10
        assert loaded["history_flat_dim"] == 450
        assert abs(loaded["spawn_z"] - 0.34) < 1e-6
        assert loaded["terrain_decoder"] is True
        assert loaded["torque_speed_limit"] is True
        assert loaded["default_dof_pos"][1] == 0.72
        assert loaded["default_dof_pos"][2] == -1.44


def test_terrain_curriculum_geom_count_and_height_consistency():
    world = ET.Element("worldbody")
    count = append_curriculum_geoms(world)
    assert count == 260
    assert len(list(world)) == 260

    # Verify analytical curriculum_ground_height matches XML box top surfaces across all 10 levels
    for lvl in range(NUM_LEVELS):
        # Family 0: Stairs summit
        x0, y0 = lane_center_xy(0, lvl)
        riser, tread = stair_params(lvl)
        summit_x = x0 + 1.2 + STAIR_NUM_STEPS * tread + 0.5
        h_st = float(curriculum_ground_height(np.float32(summit_x), np.float32(y0)))
        assert np.isclose(h_st, STAIR_NUM_STEPS * riser, atol=1e-4)

        # Family 1: Slopes summit & midpoint
        x1, y1 = lane_center_xy(1, lvl)
        ang = slope_angle_rad(lvl)
        peak_h = 2.4 * np.tan(ang)
        h_sl_top = float(curriculum_ground_height(np.float32(x1 + 1.2 + 2.4 + 0.6), np.float32(y1)))
        assert np.isclose(h_sl_top, peak_h, atol=1e-4)
        h_sl_mid = float(curriculum_ground_height(np.float32(x1 + 1.2 + 1.2), np.float32(y1)))
        assert np.isclose(h_sl_mid, 0.5 * peak_h, atol=1e-4)

        # Family 2: Discrete alternating blocks
        x2, y2 = lane_center_xy(2, lvl)
        amp = discrete_amp_m(lvl)
        h_b0 = float(curriculum_ground_height(np.float32(x2 + 1.2 + 0.3), np.float32(y2)))
        h_b1 = float(curriculum_ground_height(np.float32(x2 + 1.2 + 0.9), np.float32(y2)))
        assert np.isclose(h_b0, amp, atol=1e-4)
        assert np.isclose(h_b1, 0.45 * amp, atol=1e-4)

    # Outside lane width should return 0.0
    x0, y0 = lane_center_xy(0, 0)
    assert float(curriculum_ground_height(np.float32(x0 + 2.5), np.float32(y0 + 1.5))) == 0.0


def test_composite_course_geoms_and_height():
    world = ET.Element("worldbody")
    count = append_composite_course_geoms(world)
    assert count == 26  # 3 slope + 10 discrete + 13 stairs
    assert len(list(world)) == 26

    # Flat runway
    assert float(composite_ground_height(np.float32(2.0), np.float32(0.0))) == 0.0
    # 15 deg slope summit at x=7.0
    peak_h = 2.4 * np.tan(np.deg2rad(15.0))
    assert np.isclose(float(composite_ground_height(np.float32(7.0), np.float32(0.0))), peak_h, atol=1e-4)
    # Discrete block 0 (5 cm) & block 1 (2.25 cm)
    assert np.isclose(float(composite_ground_height(np.float32(11.5), np.float32(0.0))), 0.05, atol=1e-4)
    assert np.isclose(float(composite_ground_height(np.float32(12.1), np.float32(0.0))), 0.0225, atol=1e-4)
    # 8.5 cm stairs summit (6 * 0.085 = 0.51 m) at x=20.5
    assert np.isclose(float(composite_ground_height(np.float32(20.5), np.float32(0.0))), 0.51, atol=1e-4)
    # Open finish zone
    assert float(composite_ground_height(np.float32(25.0), np.float32(0.0))) == 0.0
    # Outside 3.2 m lane width
    assert float(composite_ground_height(np.float32(7.0), np.float32(2.0))) == 0.0


def test_cpp_main_deployment_contracts():
    main_cpp = Path("deploy_cpp/src/main.cpp").read_text(encoding="utf-8")
    assert "OnnxPolicyRunner policy(onnx_path, cfg.history_len)" in main_cpp
    assert "FixedRingBuffer" in main_cpp
    assert "std::deque" not in main_cpp
    assert "actuator_trnid" in main_cpp
    assert "step_pos_power_w" in main_cpp
    assert "cfg.spawn_z" in main_cpp
    assert "composite_demo" in main_cpp


def test_per_joint_action_scale_and_single_lane_geoms():
    cfg_scalar = EnvConfig()
    assert cfg_scalar.action_scale_12 == (0.5,) * 12

    cfg_vec = EnvConfig(action_scale_vec=DEFAULT_PER_JOINT_ACTION_SCALE)
    assert len(cfg_vec.action_scale_12) == 12
    assert cfg_vec.action_scale_12[0] == 0.30
    assert cfg_vec.action_scale_12[1] == 0.70
    assert cfg_vec.action_scale_12[2] == 0.75

    # Single-lane deployment geoms: stairs=13 boxes, slope=3 boxes, discrete=10 boxes
    for fam, expected_count in ((0, 13), (1, 3), (2, 10)):
        w = ET.Element("worldbody")
        assert append_single_lane_geoms(w, fam, 5) == expected_count
        assert len(list(w)) == expected_count
