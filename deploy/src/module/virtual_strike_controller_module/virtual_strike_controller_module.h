// Copyright (c) 2026, AgiBot Inc.
// All rights reserved.

#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "aimrt_module_cpp_interface/channel/channel_handle.h"
#include "aimrt_module_cpp_interface/executor/timer.h"
#include "aimrt_module_cpp_interface/module_base.h"
#include "imu.pb.h"
#include "joint_command.pb.h"
#include "joint_state.pb.h"
#include "pelvis_pose.pb.h"
#include "onnxruntime_cxx_api.h"

namespace aimrt_mujoco_sim::virtual_strike_controller_module {

class VirtualStrikeControllerModule final : public aimrt::ModuleBase {
 public:
  VirtualStrikeControllerModule() = default;
  ~VirtualStrikeControllerModule() override;

  struct Options {
    std::string executor = "controller_thread";
    std::string policy_path;
    std::string deploy_config_path;
    uint32_t seed = 20260721;
    uint32_t max_state_age_ms = 100;
    uint32_t max_state_skew_ms = 20;
    bool alternate_clips = true;
    float post_strike_cutoff_time_to_strike_min = -1.4F;
    float post_strike_cutoff_time_to_strike_max = -0.9F;
    float target_position_x_min = 0.35F;
    float target_position_x_max = 0.40F;
    float forehand_target_position_y_min = -0.60F;
    float forehand_target_position_y_max = -0.30F;
    float backhand_target_position_y_min = 0.00F;
    float backhand_target_position_y_max = 0.40F;
    float target_position_z_min = 0.90F;
    float target_position_z_max = 1.20F;
    float target_velocity_x_min = 0.50F;
    float target_velocity_x_max = 2.00F;
    float target_velocity_y_min = -0.50F;
    float target_velocity_y_max = 0.50F;
    float target_velocity_z_min = 0.00F;
    float target_velocity_z_max = 1.00F;
  };

  aimrt::ModuleInfo Info() const override { return aimrt::ModuleInfo{.name = "VirtualStrikeControllerModule"}; }
  bool Initialize(aimrt::CoreRef core) override;
  bool Start() override;
  void Shutdown() override;

 private:
  struct JointSample {
    double position = 0.0;
    double velocity = 0.0;
  };
  struct StreamStamp {
    bool valid = false;
    std::chrono::system_clock::time_point received_at{};
  };
  struct StateCache {
    std::unordered_map<std::string, JointSample> joints;
    std::array<double, 3> angular_velocity{};
    std::array<double, 4> pose_xyzw{};
    std::array<double, 3> position_w{};
    std::array<StreamStamp, 6> stamps{};
  };
  struct Target {
    size_t clip = 0;
    int frame = 0;
    int cutoff_frame = 0;
    std::array<float, 3> position_w{};
    std::array<float, 3> velocity_w{};
  };

  bool LoadDeploymentConfig();
  bool LoadOnnxPolicy();
  void OnJointState(size_t stream_index, const std::shared_ptr<const aimrt::protocols::sensor::JointStateArray>& msg);
  void OnImu(const std::shared_ptr<const aimrt::protocols::sensor::ImuState>& msg);
  void OnPose(const std::shared_ptr<const aimrt_mujoco_sim::protocols::PelvisPoseState>& msg);
  void ControlTick();
  bool SnapshotReady(StateCache& snapshot);
  void SampleTarget(size_t clip);
  std::array<float, 104> BuildObservation(const StateCache& state) const;
  std::array<float, 29> RunPolicy(const std::array<float, 104>& observation, int global_time_step);
  void PublishCommands(const std::array<float, 29>* actions);
  void PublishGroup(const std::string& topic, const std::vector<std::string>& names,
                    const std::array<float, 29>* actions);
  void PublishSafeHold();
  void LogInvalidStateThrottled(const char* reason);

  aimrt::CoreRef core_;
  Options options_;
  aimrt::executor::ExecutorRef executor_;
  std::shared_ptr<aimrt::executor::TimerBase> timer_;

  std::array<aimrt::channel::SubscriberRef, 6> subscribers_;
  std::unordered_map<std::string, aimrt::channel::PublisherRef> publishers_;

  std::mutex state_mutex_;
  StateCache state_cache_;
  std::chrono::system_clock::time_point last_invalid_log_{};

  std::vector<std::string> all_joint_names_;
  std::vector<std::string> policy_joint_names_;
  std::unordered_map<std::string, size_t> full_joint_index_;
  std::unordered_map<std::string, size_t> policy_joint_index_;
  std::vector<float> defaults_;
  std::vector<float> stiffness_;
  std::vector<float> damping_;
  std::vector<float> action_offsets_;
  std::vector<float> action_scales_;
  std::unordered_map<std::string, std::vector<std::string>> command_groups_;

  std::array<float, 29> last_action_{};
  Target target_;
  std::array<int, 2> clip_lengths_{114, 114};
  std::array<int, 2> clip_offsets_{0, 114};
  std::mt19937 rng_;

  std::unique_ptr<Ort::Env> ort_env_;
  std::unique_ptr<Ort::SessionOptions> ort_session_options_;
  std::unique_ptr<Ort::Session> ort_session_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
};

}  // namespace aimrt_mujoco_sim::virtual_strike_controller_module
