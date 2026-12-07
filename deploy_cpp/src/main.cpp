// Phase 3: C++17 Async Dual-Frequency Sim2Sim Runner (50 Hz ONNX + 500 Hz PD in CPU MuJoCo)

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "onnx_policy.hpp"
#include "policy_config.hpp"

namespace {

inline std::array<float, 3> QuatRotateInv(const double* q, const double* v) {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double tx = 2.0 * (-y * v[2] + z * v[1]);
  const double ty = 2.0 * (-z * v[0] + x * v[2]);
  const double tz = 2.0 * (-x * v[1] + y * v[0]);
  return {
      static_cast<float>(v[0] + w * tx + (-y * tz + z * ty)),
      static_cast<float>(v[1] + w * ty + (-z * tx + x * tz)),
      static_cast<float>(v[2] + w * tz + (-x * ty + y * tx)),
  };
}

inline float Clamp(float v, float lo, float hi) {
  return std::max(lo, std::min(hi, v));
}

}  // namespace

int main(int argc, char** argv) {
  std::string xml_path = "models/a1_sim2sim.xml";
  std::string onnx_path = "models/a1_policy.onnx";
  std::string cfg_path = "models/policy_config.yaml";
  std::string csv_path = "sim2sim_telemetry.csv";
  double delay_ms = 15.0;
  double duration_s = 15.0;
  double cmd_vx = 0.8;
  double push_mps = 1.0;

  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const std::string v = argv[i + 1];
    if (k == "--xml") xml_path = v;
    else if (k == "--onnx") onnx_path = v;
    else if (k == "--config") cfg_path = v;
    else if (k == "--csv") csv_path = v;
    else if (k == "--delay-ms") delay_ms = std::stod(v);
    else if (k == "--duration-s") duration_s = std::stod(v);
    else if (k == "--cmd-vx") cmd_vx = std::stod(v);
    else if (k == "--push-mps") push_mps = std::stod(v);
  }

  const a1v2::PolicyConfig cfg = a1v2::LoadPolicyConfigYaml(cfg_path);
  char err[1024] = {0};
  mjModel* m = mj_loadXML(xml_path.c_str(), nullptr, err, sizeof(err));
  if (!m) {
    std::cerr << "MuJoCo XML load error: " << err << "\n";
    return 1;
  }
  m->opt.timestep = 0.002;
  mjData* d = mj_makeData(m);

  std::array<int, 12> qpos_adr{};
  std::array<int, 12> dof_adr{};
  for (int i = 0; i < 12; ++i) {
    const int jid = mj_name2id(m, mjOBJ_JOINT, cfg.joint_names[i].c_str());
    if (jid < 0) {
      std::cerr << "Missing joint in MuJoCo XML: " << cfg.joint_names[i] << "\n";
      return 1;
    }
    qpos_adr[i] = m->jnt_qposadr[jid];
    dof_adr[i] = m->jnt_dofadr[jid];
  }

  d->qpos[0] = 0.0; d->qpos[1] = 0.0; d->qpos[2] = 0.28;
  d->qpos[3] = 1.0; d->qpos[4] = 0.0; d->qpos[5] = 0.0; d->qpos[6] = 0.0;
  for (int i = 0; i < 12; ++i) d->qpos[qpos_adr[i]] = cfg.default_dof_pos[i];
  mj_forward(m, d);

  a1v2::OnnxPolicyRunner policy(onnx_path);

  const int delay_steps = std::max(0, static_cast<int>(std::lround(delay_ms / 2.0)));
  std::deque<std::array<float, 12>> q_des_queue;
  for (int i = 0; i <= delay_steps; ++i) q_des_queue.push_back(cfg.default_dof_pos);

  std::array<float, 12> last_action{};
  std::array<float, 12> latest_q_des = cfg.default_dof_pos;
  std::array<float, 3> latest_vel_est{};

  std::mt19937 rng(2026);
  std::normal_distribution<float> n01(0.0f, 1.0f);

  std::ofstream csv(csv_path);
  csv << "t,vx_gt,vy_gt,vz_gt,vx_est,vy_est,vz_est,base_z,latency_us,pos_power_w\n";

  std::vector<double> latencies_us;
  const int total_low_steps = static_cast<int>(duration_s / 0.002);
  bool fallen = false;

  for (int step = 0; step < total_low_steps; ++step) {
    const double t_sec = step * 0.002;

    if (push_mps > 0.0 && (step == 2500 || step == 5000)) {
      const double sign = (step == 2500) ? 1.0 : -1.0;
      d->qvel[1] += sign * push_mps;
    }

    double lat_us = 0.0;
    if (step % 10 == 0) {
      const double g_world[3] = {0.0, 0.0, -1.0};
      const auto g_b = QuatRotateInv(d->qpos + 3, g_world);
      const auto v_gt = QuatRotateInv(d->qpos + 3, d->qvel);

      std::array<float, 45> obs{};
      for (int j = 0; j < 3; ++j) {
        obs[j] = Clamp((static_cast<float>(d->qvel[3 + j]) + 0.05f * n01(rng)) * cfg.scale_ang_vel,
                       -cfg.obs_clip, cfg.obs_clip);
      }
      for (int j = 0; j < 3; ++j) {
        obs[3 + j] = Clamp((g_b[j] + 0.01f * n01(rng)) * cfg.scale_gravity, -cfg.obs_clip, cfg.obs_clip);
      }
      obs[6] = static_cast<float>(cmd_vx) * cfg.scale_cmd_lin_vel;
      obs[7] = 0.0f;
      obs[8] = 0.0f;
      for (int j = 0; j < 12; ++j) {
        const float q = static_cast<float>(d->qpos[qpos_adr[j]]);
        const float dq = static_cast<float>(d->qvel[dof_adr[j]]);
        obs[9 + j] = Clamp((q - cfg.default_dof_pos[j]) * cfg.scale_dof_pos, -cfg.obs_clip, cfg.obs_clip);
        obs[21 + j] = Clamp(dq * cfg.scale_dof_vel, -cfg.obs_clip, cfg.obs_clip);
        obs[33 + j] = Clamp(last_action[j] * cfg.scale_action, -cfg.obs_clip, cfg.obs_clip);
      }

      std::array<float, 12> action{};
      lat_us = policy.Step(obs, action, latest_vel_est);
      latencies_us.push_back(lat_us);
      last_action = action;

      for (int j = 0; j < 12; ++j) {
        latest_q_des[j] = Clamp(cfg.default_dof_pos[j] + cfg.action_scale * action[j],
                                cfg.dof_pos_lower[j], cfg.dof_pos_upper[j]);
      }

      if (g_b[2] > -0.25f || d->qpos[2] < 0.13) fallen = true;
      csv << t_sec << "," << v_gt[0] << "," << v_gt[1] << "," << v_gt[2] << ","
          << latest_vel_est[0] << "," << latest_vel_est[1] << "," << latest_vel_est[2] << ","
          << d->qpos[2] << "," << lat_us << ",0\n";
    }

    q_des_queue.push_back(latest_q_des);
    const auto active_q_des = q_des_queue.front();
    q_des_queue.pop_front();

    for (int j = 0; j < 12; ++j) {
      const int mj_idx = a1v2::kSimToMujocoOrder[j];
      const float q = static_cast<float>(d->qpos[qpos_adr[j]]);
      const float dq = static_cast<float>(d->qvel[dof_adr[j]]);
      const float tau = Clamp(cfg.kp * (active_q_des[j] - q) - cfg.kd * dq,
                              -cfg.torque_limit, cfg.torque_limit);
      d->ctrl[mj_idx] = static_cast<double>(tau);
    }

    mj_step(m, d);
  }

  std::sort(latencies_us.begin(), latencies_us.end());
  const double p50 = latencies_us[latencies_us.size() / 2];
  const double p99 = latencies_us[static_cast<size_t>(latencies_us.size() * 0.99)];

  std::cout << "Sim2Sim complete | fallen=" << (fallen ? "true" : "false")
            << " | delay_ms=" << delay_ms
            << " | p50_us=" << p50 << " | p99_us=" << p99
            << " | csv=" << csv_path << "\n";

  mj_deleteData(d);
  mj_deleteModel(m);
  return fallen ? 2 : 0;
}
