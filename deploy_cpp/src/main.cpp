#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "onnx_policy.hpp"
#include "policy_config.hpp"

namespace {

inline float Clamp(float v, float lo, float hi) {
  return std::max(lo, std::min(hi, v));
}

// Rotate vector v from world frame into body frame via inverse quaternion q=[w,x,y,z].
inline std::array<float, 3> QuatRotateInv(const double* q, const double* v) {
  const double w = q[0], x = -q[1], y = -q[2], z = -q[3];
  const double tx = 2.0 * (y * v[2] - z * v[1]);
  const double ty = 2.0 * (z * v[0] - x * v[2]);
  const double tz = 2.0 * (x * v[1] - y * v[0]);
  return {
      static_cast<float>(v[0] + w * tx + (y * tz - z * ty)),
      static_cast<float>(v[1] + w * ty + (z * tx - x * tz)),
      static_cast<float>(v[2] + w * tz + (x * ty - y * tx)),
  };
}

// Strict zero-heap-allocation fixed-capacity ring buffer for actuator delay simulation.
template <typename T, std::size_t Capacity>
class FixedRingBuffer {
 public:
  void Reset(std::size_t count, const T& value) {
    if (count == 0 || count > Capacity) {
      throw std::runtime_error("FixedRingBuffer capacity exceeded");
    }
    head_ = 0;
    size_ = count;
    for (std::size_t i = 0; i < count; ++i) {
      buf_[i] = value;
    }
  }

  T PushPop(const T& next_val) {
    const T oldest = buf_[head_];
    buf_[head_] = next_val;
    head_ = (head_ + 1) % size_;
    return oldest;
  }

 private:
  std::array<T, Capacity> buf_{};
  std::size_t head_ = 0;
  std::size_t size_ = 1;
};

}  // namespace

int main(int argc, char** argv) {
  std::string xml_path = "models/a1_sim2sim.xml";
  std::string onnx_path = "models/a1_policy.onnx";
  std::string cfg_path = "models/policy_config.yaml";
  std::string csv_path = "sim2sim_telemetry.csv";
  std::string traj_csv_path;
  std::string cmd_schedule = "constant";
  double delay_ms = 15.0;
  double duration_s = 15.0;
  double cmd_vx = 0.8;
  double cmd_vy = 0.0;
  double cmd_wz = 0.0;
  double push_mps = 1.0;
  double noise_scale = 1.0;

  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const std::string v = argv[i + 1];
    if (k == "--xml") xml_path = v;
    else if (k == "--onnx") onnx_path = v;
    else if (k == "--config") cfg_path = v;
    else if (k == "--csv") csv_path = v;
    else if (k == "--traj-csv") traj_csv_path = v;
    else if (k == "--cmd-schedule") cmd_schedule = v;
    else if (k == "--delay-ms") delay_ms = std::stod(v);
    else if (k == "--duration-s") duration_s = std::stod(v);
    else if (k == "--cmd-vx") cmd_vx = std::stod(v);
    else if (k == "--cmd-vy") cmd_vy = std::stod(v);
    else if (k == "--cmd-wz") cmd_wz = std::stod(v);
    else if (k == "--push-mps") push_mps = std::stod(v);
    else if (k == "--noise-scale") noise_scale = std::stod(v);
  }

  const a1v2::PolicyConfig cfg = a1v2::LoadPolicyConfigYaml(cfg_path);
  const double sim_dt = static_cast<double>(cfg.sim_dt);
  const double ctrl_dt = static_cast<double>(cfg.ctrl_dt);
  const int decimation = std::max(1, static_cast<int>(std::lround(ctrl_dt / sim_dt)));

  char err[1024] = {0};
  mjModel* m = mj_loadXML(xml_path.c_str(), nullptr, err, sizeof(err));
  if (!m) {
    std::cerr << "MuJoCo XML load error: " << err << "\n";
    return 1;
  }
  m->opt.timestep = sim_dt;
  mjData* d = mj_makeData(m);

  std::array<int, 12> qpos_adr{};
  std::array<int, 12> dof_adr{};
  std::array<int, 12> act_idx{};
  act_idx.fill(-1);

  for (int i = 0; i < 12; ++i) {
    const int jid = mj_name2id(m, mjOBJ_JOINT, cfg.joint_names[i].c_str());
    if (jid < 0) {
      std::cerr << "Missing joint in MuJoCo XML: " << cfg.joint_names[i] << "\n";
      return 1;
    }
    qpos_adr[i] = m->jnt_qposadr[jid];
    dof_adr[i] = m->jnt_dofadr[jid];

    // Resolve actuator index dynamically by joint transmission (XML-order independent).
    for (int a = 0; a < m->nu; ++a) {
      if (m->actuator_trntype[a] == mjTRN_JOINT && m->actuator_trnid[2 * a] == jid) {
        act_idx[i] = a;
        break;
      }
    }
    if (act_idx[i] < 0) {
      std::cerr << "Missing actuator for joint in MuJoCo XML: " << cfg.joint_names[i] << "\n";
      return 1;
    }
  }

  d->qpos[0] = 0.0;
  d->qpos[1] = 0.0;
  d->qpos[2] = static_cast<double>(cfg.spawn_z);
  d->qpos[3] = 1.0; d->qpos[4] = 0.0; d->qpos[5] = 0.0; d->qpos[6] = 0.0;
  for (int i = 0; i < 12; ++i) d->qpos[qpos_adr[i]] = cfg.default_dof_pos[i];
  mj_forward(m, d);

  a1v2::OnnxPolicyRunner policy(onnx_path, cfg.history_len);

  const int delay_steps = std::max(0, static_cast<int>(std::lround((delay_ms * 1e-3) / sim_dt)));
  FixedRingBuffer<std::array<float, 12>, 256> q_des_ring;
  q_des_ring.Reset(static_cast<std::size_t>(delay_steps + 1), cfg.default_dof_pos);

  std::array<float, 12> last_action{};
  std::array<float, 12> latest_q_des = cfg.default_dof_pos;
  std::array<float, 3> latest_vel_est{};

  std::mt19937 rng(2026);
  std::normal_distribution<float> n01(0.0f, 1.0f);

  std::ofstream csv(csv_path);
  csv << "t,vx_gt,vy_gt,vz_gt,vx_est,vy_est,vz_est,base_z,latency_us,pos_power_w\n";

  std::ofstream traj_csv;
  if (!traj_csv_path.empty()) {
    traj_csv.open(traj_csv_path);
    traj_csv << "t,vx_gt,vy_gt,vx_est,vy_est,push_flag,latency_us";
    for (int i = 0; i < m->nq; ++i) traj_csv << ",qpos_" << i;
    traj_csv << "\n";
  }

  const int total_low_steps = static_cast<int>(std::lround(duration_s / sim_dt));
  const bool is_composite_demo = (cmd_schedule == "composite_demo");
  const int push1_step = static_cast<int>(std::lround((is_composite_demo ? 3.5 : 5.0) / sim_dt));
  const int push2_step = static_cast<int>(std::lround(10.0 / sim_dt));

  std::vector<double> latencies_us;
  latencies_us.reserve(static_cast<std::size_t>(total_low_steps / decimation + 2));

  bool fallen = false;
  double accum_pos_power_w = 0.0;
  int power_samples = 0;
  int push_flag = 0;

  for (int step = 0; step < total_low_steps; ++step) {
    const double t_sec = step * sim_dt;

    if (push_mps > 0.0) {
      if (step == push1_step) {
        d->qvel[1] += push_mps;
        push_flag = 1;
      } else if (!is_composite_demo && step == push2_step) {
        d->qvel[1] -= push_mps;
        push_flag = -1;
      }
    }

    double lat_us = 0.0;
    if (step % decimation == 0) {
      double cur_vx = cmd_vx;
      double cur_vy = cmd_vy;
      double cur_wz = cmd_wz;
      if (is_composite_demo) {
        // One-shot showcase schedule:
        // 0..34s: traverse flat+push -> 15 deg slope -> +/-5 cm blocks -> 8.5 cm stairs -> flat finish
        // 34..37s: sidestep + left yaw turn on open finish zone
        // 37..39s: counter-turn + right sidestep
        // 39s..end: emergency stop & zero-velocity stand-still
        if (t_sec >= 39.0) {
          cur_vx = 0.0; cur_vy = 0.0; cur_wz = 0.0;
        } else if (t_sec >= 37.0) {
          cur_vx = 0.0; cur_vy = -0.25; cur_wz = -0.50;
        } else if (t_sec >= 34.0) {
          cur_vx = 0.20; cur_vy = 0.25; cur_wz = 0.50;
        }
      }

      const double g_world[3] = {0.0, 0.0, -1.0};
      const auto g_b = QuatRotateInv(d->qpos + 3, g_world);
      const auto v_gt = QuatRotateInv(d->qpos + 3, d->qvel);

      const float ns = static_cast<float>(noise_scale);
      std::array<float, 45> obs{};
      for (int j = 0; j < 3; ++j) {
        obs[j] = Clamp((static_cast<float>(d->qvel[3 + j]) + 0.05f * ns * n01(rng)) * cfg.scale_ang_vel,
                       -cfg.obs_clip, cfg.obs_clip);
      }
      for (int j = 0; j < 3; ++j) {
        obs[3 + j] = Clamp((g_b[j] + 0.01f * ns * n01(rng)) * cfg.scale_gravity, -cfg.obs_clip, cfg.obs_clip);
      }
      obs[6] = static_cast<float>(cur_vx) * cfg.scale_cmd_lin_vel;
      obs[7] = static_cast<float>(cur_vy) * cfg.scale_cmd_lin_vel;
      obs[8] = static_cast<float>(cur_wz) * cfg.scale_cmd_ang_vel;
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
        latest_q_des[j] = Clamp(cfg.default_dof_pos[j] + cfg.action_scale_vec[j] * action[j],
                                cfg.dof_pos_lower[j], cfg.dof_pos_upper[j]);
      }

      if (g_b[2] > -0.25f || d->qpos[2] < 0.13) fallen = true;
      const double mean_pos_power_w = (power_samples > 0) ? (accum_pos_power_w / power_samples) : 0.0;
      accum_pos_power_w = 0.0;
      power_samples = 0;

      csv << t_sec << "," << v_gt[0] << "," << v_gt[1] << "," << v_gt[2] << ","
          << latest_vel_est[0] << "," << latest_vel_est[1] << "," << latest_vel_est[2] << ","
          << d->qpos[2] << "," << lat_us << "," << mean_pos_power_w << "\n";

      if (traj_csv.is_open()) {
        traj_csv << t_sec << "," << v_gt[0] << "," << v_gt[1] << ","
                 << latest_vel_est[0] << "," << latest_vel_est[1] << ","
                 << push_flag << "," << lat_us;
        for (int i = 0; i < m->nq; ++i) traj_csv << "," << d->qpos[i];
        traj_csv << "\n";
      }
      push_flag = 0;
    }

    const auto active_q_des = q_des_ring.PushPop(latest_q_des);

    double step_pos_power_w = 0.0;
    for (int j = 0; j < 12; ++j) {
      const float q = static_cast<float>(d->qpos[qpos_adr[j]]);
      const float dq = static_cast<float>(d->qvel[dof_adr[j]]);
      float tau_hi = cfg.torque_limit;
      float tau_lo = -cfg.torque_limit;
      if (cfg.torque_speed_limit && cfg.max_joint_vel > 0.0f) {
        const float pos_ratio = Clamp(std::max(dq, 0.0f) / cfg.max_joint_vel, 0.0f, 1.0f);
        const float neg_ratio = Clamp(std::max(-dq, 0.0f) / cfg.max_joint_vel, 0.0f, 1.0f);
        tau_hi = cfg.torque_limit * (1.0f - pos_ratio);
        tau_lo = -cfg.torque_limit * (1.0f - neg_ratio);
      }
      const float tau = Clamp(cfg.kp * (active_q_des[j] - q) - cfg.kd * dq, tau_lo, tau_hi);
      d->ctrl[act_idx[j]] = static_cast<double>(tau);
      const double p_j = static_cast<double>(tau) * static_cast<double>(dq);
      if (p_j > 0.0) step_pos_power_w += p_j;
    }
    accum_pos_power_w += step_pos_power_w;
    ++power_samples;

    mj_step(m, d);
  }

  std::sort(latencies_us.begin(), latencies_us.end());
  const double p50 = latencies_us[latencies_us.size() / 2];
  const double p99 = latencies_us[static_cast<std::size_t>(latencies_us.size() * 0.99)];

  std::cout << "Sim2Sim complete | fallen=" << (fallen ? "true" : "false")
            << " | hist_len=" << cfg.history_len
            << " | sim_dt=" << sim_dt
            << " | spawn_z=" << cfg.spawn_z
            << " | schedule=" << cmd_schedule
            << " | delay_ms=" << delay_ms
            << " | p50_us=" << p50 << " | p99_us=" << p99
            << " | csv=" << csv_path << "\n";

  mj_deleteData(d);
  mj_deleteModel(m);
  return fallen ? 2 : 0;
}
