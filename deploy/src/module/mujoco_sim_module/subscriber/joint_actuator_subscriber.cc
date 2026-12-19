// Copyright (c) 2023, AgiBot Inc.
// All rights reserved.

#include "mujoco_sim_module/subscriber/joint_actuator_subscriber.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "mujoco_sim_module/common/xmodel_reader.h"

namespace YAML {
template <>
struct convert<aimrt_mujoco_sim::mujoco_sim_module::subscriber::JointActuatorSubscriberBase::Options> {
  using Options = aimrt_mujoco_sim::mujoco_sim_module::subscriber::JointActuatorSubscriberBase::Options;
  static Node encode(const Options& rhs) {
    Node node;

    node["joints"] = YAML::Node();
    for (const auto& joint : rhs.joints) {
      Node joint_node;
      joint_node["name"] = joint.name;
      joint_node["bind_joint"] = joint.bind_joint;
      node["joints"].push_back(joint_node);
    }

    return node;
  }

  static bool decode(const Node& node, Options& rhs) {
    if (node["joints"] && node["joints"].IsSequence()) {
      for (const auto& joint_node : node["joints"]) {
        auto joint_node_options = Options::Joint{
            .name = joint_node["name"].as<std::string>(),
            .bind_joint = joint_node["bind_joint"].as<std::string>()};

        rhs.joints.emplace_back(std::move(joint_node_options));
      }
    }
    return true;
  }
};
}  // namespace YAML

namespace aimrt_mujoco_sim::mujoco_sim_module::subscriber {

void JointActuatorSubscriberBase::Start() {
  std::scoped_lock lock(command_mutex_);
  latest_setpoints_.clear();
  has_valid_command_.store(false, std::memory_order_release);
  stop_flag_.store(false, std::memory_order_release);
}

void JointActuatorSubscriberBase::Shutdown() {
  stop_flag_.store(true, std::memory_order_release);
  std::scoped_lock lock(command_mutex_);
  latest_setpoints_.clear();
  has_valid_command_.store(false, std::memory_order_release);
}

void JointActuatorSubscriberBase::SetMjModel(const mjModel* m) { m_ = m; }

void JointActuatorSubscriberBase::ApplyCtrlDataLocked(mjData* d) {
  if (d == nullptr || joint_num_ == 0) return;

  std::vector<CommandSetpoint> setpoints;
  {
    std::scoped_lock lock(command_mutex_);
    if (latest_setpoints_.size() != joint_num_) return;
    setpoints = latest_setpoints_;
  }

  for (size_t i = 0; i < joint_num_; ++i) {
    const auto& metadata = actuator_metadata_vec_[i];
    const auto& setpoint = setpoints[i];
    double ctrl = 0.0;

    if (metadata.type == "position") {
      ctrl = setpoint.position;
    } else if (metadata.type == "velocity") {
      ctrl = setpoint.velocity;
    } else if (metadata.type == "motor") {
      const double position = d->qpos[metadata.qpos_addr];
      const double velocity = d->qvel[metadata.qvel_addr];
      ctrl = setpoint.effort + setpoint.stiffness * (setpoint.position - position) +
             setpoint.damping * (setpoint.velocity - velocity);
    } else {
      AIMRT_WARN("Unsupported actuator type '{}' for topic '{}', joint '{}'.", metadata.type, subscriber_.GetTopic(),
                 joint_names_vec_[i]);
      continue;
    }

    if (!std::isfinite(ctrl)) {
      AIMRT_WARN("Non-finite control derived for topic '{}', joint '{}'; applying zero torque.", subscriber_.GetTopic(),
                 joint_names_vec_[i]);
      ctrl = 0.0;
    }
    if (metadata.ctrl_limited) ctrl = std::clamp(ctrl, metadata.ctrl_min, metadata.ctrl_max);
    d->ctrl[metadata.actuator_id] = ctrl;
  }
}

void JointActuatorSubscriberBase::RegisterActuatorMetadata() {
  AIMRT_CHECK_ERROR_THROW(m_ != nullptr, "MuJoCo model was not set for actuator subscriber '{}'.", subscriber_.GetTopic());

  actuator_metadata_vec_.clear();
  joint_names_vec_.clear();
  actuator_metadata_vec_.reserve(options_.joints.size());
  joint_names_vec_.reserve(options_.joints.size());

  for (const auto& joint : options_.joints) {
    const int32_t actuator_id = common::GetJointActIdByJointName(m_, joint.bind_joint).value_or(-1);
    AIMRT_CHECK_ERROR_THROW(actuator_id >= 0 && actuator_id < m_->nu,
                            "Cannot resolve actuator for topic '{}', joint '{}'.", subscriber_.GetTopic(),
                            joint.bind_joint);

    const std::string actuator_type = common::GetJointActTypeByJointName(m_, joint.bind_joint).value_or("");
    AIMRT_CHECK_ERROR_THROW(actuator_type == "position" || actuator_type == "velocity" || actuator_type == "motor",
                            "Unsupported actuator type '{}' for topic '{}', joint '{}'.", actuator_type,
                            subscriber_.GetTopic(), joint.bind_joint);

    const int32_t joint_id = m_->actuator_trnid[static_cast<ptrdiff_t>(actuator_id * 2)];
    AIMRT_CHECK_ERROR_THROW(joint_id >= 0 && joint_id < m_->njnt,
                            "Invalid transmission joint for actuator '{}'.", actuator_id);

    const bool ctrl_limited = m_->actuator_ctrllimited[actuator_id] != 0;
    const double ctrl_min = m_->actuator_ctrlrange[static_cast<ptrdiff_t>(actuator_id * 2)];
    const double ctrl_max = m_->actuator_ctrlrange[static_cast<ptrdiff_t>(actuator_id * 2 + 1)];
    AIMRT_CHECK_ERROR_THROW(!ctrl_limited || (std::isfinite(ctrl_min) && std::isfinite(ctrl_max) && ctrl_min <= ctrl_max),
                            "Invalid control range [{}, {}] for actuator '{}'.", ctrl_min, ctrl_max, actuator_id);

    actuator_metadata_vec_.emplace_back(ActuatorMetadata{
        .actuator_id = actuator_id,
        .qpos_addr = m_->jnt_qposadr[joint_id],
        .qvel_addr = m_->jnt_dofadr[joint_id],
        .type = actuator_type,
        .ctrl_limited = ctrl_limited,
        .ctrl_min = ctrl_min,
        .ctrl_max = ctrl_max});
    joint_names_vec_.emplace_back(joint.name);
  }

  joint_num_ = actuator_metadata_vec_.size();
  AIMRT_CHECK_ERROR_THROW(joint_num_ == options_.joints.size() && joint_num_ > 0,
                          "No actuator metadata configured for topic '{}'.", subscriber_.GetTopic());
}

void JointActuatorSubscriberBase::InitializeBase(YAML::Node options_node) {
  if (options_node && !options_node.IsNull()) options_ = options_node.as<Options>();

  RegisterActuatorMetadata();
  options_node = options_;
}

bool JointActuatorSubscriberBase::CacheValidatedSetpoints(std::vector<CommandSetpoint> setpoints) {
  if (setpoints.size() != joint_num_) return false;

  std::scoped_lock lock(command_mutex_);
  if (stop_flag_.load(std::memory_order_acquire)) return false;
  latest_setpoints_ = std::move(setpoints);
  has_valid_command_.store(true, std::memory_order_release);
  return true;
}

void JointActuatorSubscriber::Initialize(YAML::Node options_node) {
  InitializeBase(options_node);

  AIMRT_CHECK_ERROR_THROW(aimrt::channel::Subscribe<aimrt::protocols::sensor::JointCommandArray>(
                              subscriber_,
                              std::bind(&JointActuatorSubscriber::EventHandle, this, std::placeholders::_1)),
                          "Subscribe failed.");
}

void JointActuatorSubscriber::EventHandle(
    const std::shared_ptr<const aimrt::protocols::sensor::JointCommandArray>& commands) {
  if (!ProcessCommand(*commands)) {
    AIMRT_DEBUG("Discarded command for stopped topic '{}'.", subscriber_.GetTopic());
  }
}

bool JointActuatorSubscriber::ProcessCommand(const aimrt::protocols::sensor::JointCommandArray& commands) {
  if (stop_flag_.load(std::memory_order_acquire)) [[unlikely]] return false;

  if (commands.joints_size() != static_cast<int>(joint_num_)) [[unlikely]] {
    AIMRT_WARN("Invalid command for topic '{}': expected {} joints, got {}.", subscriber_.GetTopic(), joint_num_,
               commands.joints_size());
    return true;
  }

  std::vector<CommandSetpoint> candidate_setpoints(joint_num_);
  std::vector<bool> seen(joint_num_, false);

  for (const auto& command : commands.joints()) {
    if (!std::isfinite(command.position()) || !std::isfinite(command.velocity()) || !std::isfinite(command.effort()) ||
        !std::isfinite(command.stiffness()) || !std::isfinite(command.damping())) {
      AIMRT_WARN("Invalid non-finite command value for topic '{}', joint '{}'.", subscriber_.GetTopic(), command.name());
      return true;
    }

    const auto itr = std::ranges::find(joint_names_vec_, command.name());
    if (itr == joint_names_vec_.end()) [[unlikely]] {
      AIMRT_WARN("Invalid command for topic '{}': unknown joint '{}'.", subscriber_.GetTopic(), command.name());
      return true;
    }
    const size_t joint_idx = std::distance(joint_names_vec_.begin(), itr);
    if (seen[joint_idx]) [[unlikely]] {
      AIMRT_WARN("Invalid command for topic '{}': duplicate joint '{}'.", subscriber_.GetTopic(), command.name());
      return true;
    }
    seen[joint_idx] = true;
    candidate_setpoints[joint_idx] = CommandSetpoint{
        .position = command.position(),
        .velocity = command.velocity(),
        .effort = command.effort(),
        .stiffness = command.stiffness(),
        .damping = command.damping()};
  }

  if (std::ranges::find(seen, false) != seen.end()) [[unlikely]] {
    AIMRT_WARN("Invalid command for topic '{}': missing configured joints.", subscriber_.GetTopic());
    return true;
  }

  return CacheValidatedSetpoints(std::move(candidate_setpoints));
}

}  // namespace aimrt_mujoco_sim::mujoco_sim_module::subscriber
