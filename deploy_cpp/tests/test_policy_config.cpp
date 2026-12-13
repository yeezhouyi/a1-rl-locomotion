#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

#include "policy_config.hpp"

int main() {
  const std::string tmp_path = "tmp_test_policy_config.yaml";
  {
    std::ofstream out(tmp_path);
    out << "# Test policy config with inline comments and nested keys\n";
    out << "obs_dim: 45  # proprioception\n";
    out << "history_len: 10 # H=10 ablation\n";
    out << "action_dim: 12\n";
    out << "ctrl_dt: 0.02\n";
    out << "sim_dt: 0.002\n";
    out << "kp: 30.0\n";
    out << "kd: 0.8\n";
    out << "torque_limit: 33.5\n";
    out << "torque_speed_limit: true\n";
    out << "max_joint_vel: 21.0\n";
    out << "spawn_z: 0.34\n";
    out << "action_scale: 0.5\n";
    out << "action: 99.0  # unrelated top-level key must NOT overwrite obs_scales.action\n";
    out << "obs_scales:\n";
    out << "  ang_vel: 0.25\n";
    out << "  gravity: 1.0\n";
    out << "  cmd_lin_vel: 1.0\n";
    out << "  cmd_ang_vel: 0.5\n";
    out << "  dof_pos: 1.0\n";
    out << "  dof_vel: 0.05\n";
    out << "  action: 1.25  # nested action scale\n";
    out << "  obs_clip: 10.0\n";
    out << "action_scale_vec: [0.30, 0.70, 0.75, 0.30, 0.70, 0.75, 0.30, 0.70, 0.75, 0.30, 0.70, 0.75]\n";
    out << "default_dof_pos: [0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44, 0.0, 0.72, -1.44]\n";
  }

  const a1v2::PolicyConfig cfg = a1v2::LoadPolicyConfigYaml(tmp_path);
  std::remove(tmp_path.c_str());

  assert(cfg.obs_dim == 45);
  assert(cfg.history_len == 10);
  assert(cfg.action_dim == 12);
  assert(std::fabs(cfg.ctrl_dt - 0.02f) < 1e-6f);
  assert(std::fabs(cfg.sim_dt - 0.002f) < 1e-6f);
  assert(cfg.torque_speed_limit);
  assert(std::fabs(cfg.max_joint_vel - 21.0f) < 1e-6f);
  assert(std::fabs(cfg.spawn_z - 0.34f) < 1e-6f);
  assert(std::fabs(cfg.scale_cmd_ang_vel - 0.5f) < 1e-6f);
  assert(std::fabs(cfg.scale_action - 1.25f) < 1e-6f);
  assert(std::fabs(cfg.obs_clip - 10.0f) < 1e-6f);
  assert(std::fabs(cfg.default_dof_pos[1] - 0.72f) < 1e-6f);
  assert(std::fabs(cfg.default_dof_pos[2] - (-1.44f)) < 1e-6f);
  assert(cfg.has_action_scale_vec);
  assert(std::fabs(cfg.action_scale_vec[0] - 0.30f) < 1e-6f);
  assert(std::fabs(cfg.action_scale_vec[1] - 0.70f) < 1e-6f);
  assert(std::fabs(cfg.action_scale_vec[2] - 0.75f) < 1e-6f);

  std::cout << "test_policy_config PASSED\n";
  return 0;
}
