// Copyright (c) 2023, AgiBot Inc.
// All rights reserved.

#pragma once

#include "mujoco_sim_module/global.h"
#include "mujoco_sim_module/subscriber/subscriber_base.h"

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include "aimrt_module_protobuf_interface/channel/protobuf_channel.h"
#include "aimrt_module_protobuf_interface/util/protobuf_tools.h"
#include "joint_command.pb.h"


namespace aimrt_mujoco_sim::mujoco_sim_module::subscriber {
class JointActuatorSubscriberBase : public SubscriberBase {
 public:
  struct Options {
    struct Joint {
      std::string name;
      std::string bind_joint;
    };
    std::vector<Joint> joints;
  };

 public:
  JointActuatorSubscriberBase() = default;
  virtual ~JointActuatorSubscriberBase() = default;

  virtual void Initialize(YAML::Node options_node) = 0;
  virtual std::string_view Type() const noexcept = 0;

  void Start() override;
  void Shutdown() override;

  void SetMjModel(const mjModel* m) override;
  void SetSubscriberHandle(aimrt::channel::SubscriberRef subscriber_handle) override { subscriber_ = subscriber_handle; }

  // The caller owns Simulate::mtx and therefore has exclusive mutable access to d.
  void ApplyCtrlDataLocked(mjData* d) override;
  bool HasValidCommand() const noexcept override {
    return has_valid_command_.load(std::memory_order_acquire);
  }

 protected:
  struct CommandSetpoint {
    double position = 0.0;
    double velocity = 0.0;
    double effort = 0.0;
    double stiffness = 0.0;
    double damping = 0.0;
  };

  struct ActuatorMetadata {
    int32_t actuator_id = -1;
    int32_t qpos_addr = -1;
    int32_t qvel_addr = -1;
    std::string type;
    bool ctrl_limited = false;
    double ctrl_min = 0.0;
    double ctrl_max = 0.0;
  };

  void InitializeBase(YAML::Node options_node);
  void RegisterActuatorMetadata();
  bool CacheValidatedSetpoints(std::vector<CommandSetpoint> setpoints);

 protected:
  Options options_;
  std::atomic_bool stop_flag_{true};

  const mjModel* m_ = nullptr;
  aimrt::channel::SubscriberRef subscriber_;

  size_t joint_num_ = 0;
  std::vector<std::string> joint_names_vec_;
  std::vector<ActuatorMetadata> actuator_metadata_vec_;

  std::mutex command_mutex_;
  std::vector<CommandSetpoint> latest_setpoints_;
  std::atomic_bool has_valid_command_{false};
};

class JointActuatorSubscriber : public JointActuatorSubscriberBase {
 public:
  JointActuatorSubscriber() = default;
  ~JointActuatorSubscriber() override = default;

  void Initialize(YAML::Node options_node) override;
  std::string_view Type() const noexcept override { return "joint_actuator"; }

 protected:
  bool ProcessCommand(const aimrt::protocols::sensor::JointCommandArray& commands);

 private:
  void EventHandle(const std::shared_ptr<const aimrt::protocols::sensor::JointCommandArray>& commands);
};

}  // namespace aimrt_mujoco_sim::mujoco_sim_module::subscriber
