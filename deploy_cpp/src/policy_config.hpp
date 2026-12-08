#pragma once

#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace a1v2 {

// Explicit joint index mapping from policy order to MuJoCo XML order.
// Verified at startup against mj_name2id(m, mjOBJ_JOINT, joint_names[i]).
constexpr std::array<int, 12> kSimToMujocoOrder = {
    0, 1, 2,   // FR: hip, thigh, calf
    3, 4, 5,   // FL: hip, thigh, calf
    6, 7, 8,   // RR: hip, thigh, calf
    9, 10, 11  // RL: hip, thigh, calf
};

struct PolicyConfig {
  int obs_dim = 45;
  int history_len = 6;
  int action_dim = 12;
  float ctrl_dt = 0.02f;
  float sim_dt = 0.002f;
  float kp = 30.0f;
  float kd = 0.8f;
  float torque_limit = 33.5f;
  float action_scale = 0.5f;

  float scale_ang_vel = 0.25f;
  float scale_gravity = 1.0f;
  float scale_cmd_lin_vel = 1.0f;
  float scale_cmd_ang_vel = 1.0f;
  float scale_dof_pos = 1.0f;
  float scale_dof_vel = 0.05f;
  float scale_action = 1.0f;
  float obs_clip = 10.0f;

  std::array<std::string, 12> joint_names = {
      "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
      "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
      "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
      "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"};
  std::array<float, 12> default_dof_pos = {
      0.0f, 0.9f, -1.8f, 0.0f, 0.9f, -1.8f,
      0.0f, 0.9f, -1.8f, 0.0f, 0.9f, -1.8f};
  std::array<float, 12> dof_pos_lower = {
      -0.802851f, -1.0472f, -2.69653f, -0.802851f, -1.0472f, -2.69653f,
      -0.802851f, -1.0472f, -2.69653f, -0.802851f, -1.0472f, -2.69653f};
  std::array<float, 12> dof_pos_upper = {
      0.802851f, 4.18879f, -0.916298f, 0.802851f, 4.18879f, -0.916298f,
      0.802851f, 4.18879f, -0.916298f, 0.802851f, 4.18879f, -0.916298f};
};

inline std::string Trim(const std::string& s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

inline PolicyConfig LoadPolicyConfigYaml(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open policy_config.yaml: " + path);
  }
  PolicyConfig cfg;
  std::string line;
  std::string current_list;
  int list_idx = 0;

  while (std::getline(in, line)) {
    const std::string t = Trim(line);
    if (t.empty() || t[0] == '#') continue;

    if (t.rfind("- ", 0) == 0) {
      std::string val = Trim(t.substr(2));
      if (list_idx < 12) {
        if (current_list == "joint_names") cfg.joint_names[list_idx] = val;
        else if (current_list == "default_dof_pos") cfg.default_dof_pos[list_idx] = std::stof(val);
        else if (current_list == "dof_pos_lower") cfg.dof_pos_lower[list_idx] = std::stof(val);
        else if (current_list == "dof_pos_upper") cfg.dof_pos_upper[list_idx] = std::stof(val);
      }
      ++list_idx;
      continue;
    }

    const auto colon = t.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = Trim(t.substr(0, colon));
    const std::string val = Trim(t.substr(colon + 1));

    if (val.empty()) {
      current_list = key;
      list_idx = 0;
      continue;
    }
    current_list.clear();

    if (key == "obs_dim") cfg.obs_dim = std::stoi(val);
    else if (key == "history_len") cfg.history_len = std::stoi(val);
    else if (key == "action_dim") cfg.action_dim = std::stoi(val);
    else if (key == "ctrl_dt") cfg.ctrl_dt = std::stof(val);
    else if (key == "sim_dt") cfg.sim_dt = std::stof(val);
    else if (key == "kp") cfg.kp = std::stof(val);
    else if (key == "kd") cfg.kd = std::stof(val);
    else if (key == "torque_limit") cfg.torque_limit = std::stof(val);
    else if (key == "action_scale") cfg.action_scale = std::stof(val);
    else if (key == "ang_vel") cfg.scale_ang_vel = std::stof(val);
    else if (key == "gravity") cfg.scale_gravity = std::stof(val);
    else if (key == "cmd_lin_vel") cfg.scale_cmd_lin_vel = std::stof(val);
    else if (key == "cmd_ang_vel") cfg.scale_cmd_ang_vel = std::stof(val);
    else if (key == "dof_pos") cfg.scale_dof_pos = std::stof(val);
    else if (key == "dof_vel") cfg.scale_dof_vel = std::stof(val);
    else if (key == "action") cfg.scale_action = std::stof(val);
    else if (key == "obs_clip") cfg.obs_clip = std::stof(val);
  }
  return cfg;
}

}  // namespace a1v2
