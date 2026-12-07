#pragma once

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace a1v2 {

class OnnxPolicyRunner {
 public:
  static constexpr int kObsDim = 45;
  static constexpr int kHistLen = 6;
  static constexpr int kFlatDim = kObsDim * kHistLen;  // 270
  static constexpr int kActDim = 12;
  static constexpr int kVelDim = 3;

  explicit OnnxPolicyRunner(const std::string& onnx_path)
      : env_(ORT_LOGGING_LEVEL_WARNING, "a1_v2"),
        mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);

    input_shape_ = {1, kFlatDim};
    act_shape_ = {1, kActDim};
    vel_shape_ = {1, kVelDim};

    input_tensor_ = Ort::Value::CreateTensor<float>(
        mem_info_, hist_buf_.data(), hist_buf_.size(), input_shape_.data(), input_shape_.size());
    output_tensors_.push_back(Ort::Value::CreateTensor<float>(
        mem_info_, act_buf_.data(), act_buf_.size(), act_shape_.data(), act_shape_.size()));
    output_tensors_.push_back(Ort::Value::CreateTensor<float>(
        mem_info_, vel_buf_.data(), vel_buf_.size(), vel_shape_.data(), vel_shape_.size()));
  }

  void ResetColdStart(const std::array<float, kObsDim>& init_obs) {
    for (int h = 0; h < kHistLen; ++h) {
      std::copy(init_obs.begin(), init_obs.end(), hist_buf_.begin() + h * kObsDim);
    }
    initialized_ = true;
  }

  double Step(const std::array<float, kObsDim>& obs,
              std::array<float, kActDim>& out_action,
              std::array<float, kVelDim>& out_vel_est) {
    if (!initialized_) {
      ResetColdStart(obs);
    } else {
      std::memmove(hist_buf_.data(), hist_buf_.data() + kObsDim,
                   sizeof(float) * (kFlatDim - kObsDim));
      std::copy(obs.begin(), obs.end(), hist_buf_.begin() + (kFlatDim - kObsDim));
    }

    const auto t0 = std::chrono::steady_clock::now();
    session_->Run(Ort::RunOptions{nullptr},
                  input_names_.data(), &input_tensor_, 1,
                  output_names_.data(), output_tensors_.data(), 2);
    const auto t1 = std::chrono::steady_clock::now();

    out_action = act_buf_;
    out_vel_est = vel_buf_;
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
  }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_info_;
  std::unique_ptr<Ort::Session> session_;

  std::array<float, kFlatDim> hist_buf_{};
  std::array<float, kActDim> act_buf_{};
  std::array<float, kVelDim> vel_buf_{};

  std::array<int64_t, 2> input_shape_{};
  std::array<int64_t, 2> act_shape_{};
  std::array<int64_t, 2> vel_shape_{};

  Ort::Value input_tensor_{nullptr};
  std::vector<Ort::Value> output_tensors_;

  std::array<const char*, 1> input_names_{"obs_hist"};
  std::array<const char*, 2> output_names_{"action", "vel_est"};
  bool initialized_ = false;
};

}  // namespace a1v2
