#pragma once

#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace a1v2 {

// Default joint index mapping from policy order to MuJoCo XML order.
// main.cpp dynamically resolves actuator indices via mj_name2id + actuator_trnid.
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
  bool torque_speed_limit = false;
  float max_joint_vel = 21.0f;
  float spawn_z = 0.28f;
  float action_scale = 0.5f;
  std::array<float, 12> action_scale_vec = {
      0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f,
      0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
  bool has_action_scale_vec = false;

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

inline std::string StripInlineComment(const std::string& s) {
  bool in_single = false;
  bool in_double = false;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\'' && !in_double) in_single = !in_single;
    else if (s[i] == '"' && !in_single) in_double = !in_double;
    else if (s[i] == '#' && !in_single && !in_double) {
      return s.substr(0, i);
    }
  }
  return s;
}

inline std::string Unquote(const std::string& s) {
  if (s.size() >= 2 &&
      ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

inline bool ParseBool(const std::string& s) {
  return s == "true" || s == "True" || s == "TRUE" || s == "1";
}

inline std::vector<std::string> ParseFlowList(const std::string& val) {
  std::vector<std::string> out;
  if (val.size() < 2 || val.front() != '[' || val.back() != ']') return out;
  std::stringstream ss(val.substr(1, val.size() - 2));
  std::string item;
  while (std::getline(ss, item, ',')) {
    const std::string t = Unquote(Trim(item));
    if (!t.empty()) out.push_back(t);
  }
  return out;
}

inline PolicyConfig LoadPolicyConfigYaml(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open policy_config.yaml: " + path);
  }
  PolicyConfig cfg;
  std::string raw_line;
  std::string current_section;
  int section_indent = -1;
  std::string current_list;
  int list_idx = 0;

  while (std::getline(in, raw_line)) {
    const std::string no_comment = StripInlineComment(raw_line);
    const std::string t = Trim(no_comment);
    if (t.empty()) continue;

    const int indent = static_cast<int>(no_comment.find_first_not_of(" \t"));

    if (t.rfind("- ", 0) == 0) {
      const std::string val = Unquote(Trim(t.substr(2)));
      if (list_idx < 12) {
        if (current_list == "joint_names") cfg.joint_names[list_idx] = val;
        else if (current_list == "default_dof_pos") cfg.default_dof_pos[list_idx] = std::stof(val);
        else if (current_list == "dof_pos_lower") cfg.dof_pos_lower[list_idx] = std::stof(val);
        else if (current_list == "dof_pos_upper") cfg.dof_pos_upper[list_idx] = std::stof(val);
        else if (current_list == "action_scale_vec") { cfg.action_scale_vec[list_idx] = std::stof(val); cfg.has_action_scale_vec = true; }
      }
      ++list_idx;
      continue;
    }

    const auto colon = t.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = Trim(t.substr(0, colon));
    const std::string val = Unquote(Trim(t.substr(colon + 1)));

    if (indent <= section_indent) {
      current_section.clear();
      section_indent = -1;
    }

    if (val.empty()) {
      current_section = key;
      section_indent = indent;
      current_list = key;
      list_idx = 0;
      continue;
    }
    current_list.clear();

    if (val.front() == '[' && val.back() == ']') {
      const auto items = ParseFlowList(val);
      const size_t n = std::min<size_t>(items.size(), 12);
      for (size_t i = 0; i < n; ++i) {
        if (key == "joint_names") cfg.joint_names[i] = items[i];
        else if (key == "default_dof_pos") cfg.default_dof_pos[i] = std::stof(items[i]);
        else if (key == "dof_pos_lower") cfg.dof_pos_lower[i] = std::stof(items[i]);
        else if (key == "dof_pos_upper") cfg.dof_pos_upper[i] = std::stof(items[i]);
        else if (key == "action_scale_vec") { cfg.action_scale_vec[i] = std::stof(items[i]); cfg.has_action_scale_vec = true; }
      }
      continue;
    }

    const std::string full_key = current_section.empty() ? key : (current_section + "." + key);

    if (full_key == "obs_dim") cfg.obs_dim = std::stoi(val);
    else if (full_key == "history_len") cfg.history_len = std::stoi(val);
    else if (full_key == "action_dim") cfg.action_dim = std::stoi(val);
    else if (full_key == "ctrl_dt") cfg.ctrl_dt = std::stof(val);
    else if (full_key == "sim_dt") cfg.sim_dt = std::stof(val);
    else if (full_key == "kp") cfg.kp = std::stof(val);
    else if (full_key == "kd") cfg.kd = std::stof(val);
    else if (full_key == "torque_limit") cfg.torque_limit = std::stof(val);
    else if (full_key == "torque_speed_limit") cfg.torque_speed_limit = ParseBool(val);
    else if (full_key == "max_joint_vel") cfg.max_joint_vel = std::stof(val);
    else if (full_key == "spawn_z") cfg.spawn_z = std::stof(val);
    else if (full_key == "action_scale") { cfg.action_scale = std::stof(val); if (!cfg.has_action_scale_vec) cfg.action_scale_vec.fill(cfg.action_scale); }
    else if (full_key == "obs_scales.ang_vel") cfg.scale_ang_vel = std::stof(val);
    else if (full_key == "obs_scales.gravity") cfg.scale_gravity = std::stof(val);
    else if (full_key == "obs_scales.cmd_lin_vel") cfg.scale_cmd_lin_vel = std::stof(val);
    else if (full_key == "obs_scales.cmd_ang_vel") cfg.scale_cmd_ang_vel = std::stof(val);
    else if (full_key == "obs_scales.dof_pos") cfg.scale_dof_pos = std::stof(val);
    else if (full_key == "obs_scales.dof_vel") cfg.scale_dof_vel = std::stof(val);
    else if (full_key == "obs_scales.action") cfg.scale_action = std::stof(val);
    else if (full_key == "obs_scales.obs_clip") cfg.obs_clip = std::stof(val);
  }
  return cfg;
}

}  // namespace a1v2
