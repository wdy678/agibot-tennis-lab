// Copyright (c) 2026, AgiBot Inc.
// All rights reserved.

#include "virtual_strike_controller_module/virtual_strike_controller_module.h"
#include "virtual_strike_controller_module/global.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <utility>

#include "aimrt_module_protobuf_interface/channel/protobuf_channel.h"
#include "onnxruntime_cxx_api.h"
#include "yaml-cpp/yaml.h"

namespace YAML {
template <>
struct convert<aimrt_mujoco_sim::virtual_strike_controller_module::VirtualStrikeControllerModule::Options> {
  using Options = aimrt_mujoco_sim::virtual_strike_controller_module::VirtualStrikeControllerModule::Options;

  static bool decode(const Node& node, Options& rhs) {
    if (!node.IsMap()) return false;
    if (node["executor"]) rhs.executor = node["executor"].as<std::string>();
    rhs.policy_path = node["policy_path"].as<std::string>();
    rhs.deploy_config_path = node["deploy_config_path"].as<std::string>();
    if (node["seed"]) rhs.seed = node["seed"].as<uint32_t>();
    if (node["max_state_age_ms"]) rhs.max_state_age_ms = node["max_state_age_ms"].as<uint32_t>();
    if (node["max_state_skew_ms"]) rhs.max_state_skew_ms = node["max_state_skew_ms"].as<uint32_t>();
    if (node["alternate_clips"]) rhs.alternate_clips = node["alternate_clips"].as<bool>();
    if (node["post_strike_cutoff_time_to_strike_min"])
      rhs.post_strike_cutoff_time_to_strike_min = node["post_strike_cutoff_time_to_strike_min"].as<float>();
    if (node["post_strike_cutoff_time_to_strike_max"])
      rhs.post_strike_cutoff_time_to_strike_max = node["post_strike_cutoff_time_to_strike_max"].as<float>();
    if (node["target_position_x_min"]) rhs.target_position_x_min = node["target_position_x_min"].as<float>();
    if (node["target_position_x_max"]) rhs.target_position_x_max = node["target_position_x_max"].as<float>();
    if (node["forehand_target_position_y_min"])
      rhs.forehand_target_position_y_min = node["forehand_target_position_y_min"].as<float>();
    if (node["forehand_target_position_y_max"])
      rhs.forehand_target_position_y_max = node["forehand_target_position_y_max"].as<float>();
    if (node["backhand_target_position_y_min"])
      rhs.backhand_target_position_y_min = node["backhand_target_position_y_min"].as<float>();
    if (node["backhand_target_position_y_max"])
      rhs.backhand_target_position_y_max = node["backhand_target_position_y_max"].as<float>();
    if (node["target_position_z_min"]) rhs.target_position_z_min = node["target_position_z_min"].as<float>();
    if (node["target_position_z_max"]) rhs.target_position_z_max = node["target_position_z_max"].as<float>();
    if (node["target_velocity_x_min"]) rhs.target_velocity_x_min = node["target_velocity_x_min"].as<float>();
    if (node["target_velocity_x_max"]) rhs.target_velocity_x_max = node["target_velocity_x_max"].as<float>();
    if (node["target_velocity_y_min"]) rhs.target_velocity_y_min = node["target_velocity_y_min"].as<float>();
    if (node["target_velocity_y_max"]) rhs.target_velocity_y_max = node["target_velocity_y_max"].as<float>();
    if (node["target_velocity_z_min"]) rhs.target_velocity_z_min = node["target_velocity_z_min"].as<float>();
    if (node["target_velocity_z_max"]) rhs.target_velocity_z_max = node["target_velocity_z_max"].as<float>();
    return true;
  }
};
}  // namespace YAML

namespace aimrt_mujoco_sim::virtual_strike_controller_module {

VirtualStrikeControllerModule::~VirtualStrikeControllerModule() = default;

namespace {
constexpr std::array<const char*, 4> kJointStateTopics{
    "/body_drive/waist_joint_state", "/body_drive/neck_joint_state", "/body_drive/arm_joint_state",
    "/body_drive/leg_joint_state"};
constexpr const char* kImuTopic = "/body_drive/pelvis_imu/data";
constexpr const char* kPoseTopic = "/body_drive/pelvis_pose";
constexpr std::array<const char*, 4> kCommandTopics{
    "/body_drive/waist_joint_command", "/body_drive/neck_joint_command", "/body_drive/arm_joint_command",
    "/body_drive/leg_joint_command"};

bool IsFinite(double value) { return std::isfinite(value); }

std::vector<float> ReadFloatList(const YAML::Node& node, const char* field) {
  const auto values = node[field];
  if (!values || !values.IsSequence()) throw std::runtime_error(std::string("Missing sequence: ") + field);
  std::vector<float> result;
  result.reserve(values.size());
  for (const auto& value : values) result.emplace_back(value.as<float>());
  return result;
}

std::vector<std::string> ReadStringList(const YAML::Node& node, const char* field) {
  const auto values = node[field];
  if (!values || !values.IsSequence()) throw std::runtime_error(std::string("Missing sequence: ") + field);
  std::vector<std::string> result;
  result.reserve(values.size());
  for (const auto& value : values) result.emplace_back(value.as<std::string>());
  return result;
}
}  // namespace

bool VirtualStrikeControllerModule::Initialize(aimrt::CoreRef core) {
  try {
    core_ = core;
    SetLogger(core_.GetLogger());
    const auto cfg_path = core_.GetConfigurator().GetConfigFilePath();
    AIMRT_INFO("Loading module configuration from '{}'.", cfg_path);
    options_ = YAML::LoadFile(std::string(cfg_path)).as<Options>();
    rng_.seed(options_.seed);
    AIMRT_CHECK_ERROR_THROW(
        std::isfinite(options_.post_strike_cutoff_time_to_strike_min) &&
            std::isfinite(options_.post_strike_cutoff_time_to_strike_max) &&
            options_.post_strike_cutoff_time_to_strike_min <= options_.post_strike_cutoff_time_to_strike_max &&
            options_.post_strike_cutoff_time_to_strike_max <= 0.0F,
        "Expected finite cutoff times satisfying minimum <= maximum <= 0.");
    const std::array<std::pair<float, float>, 6> target_ranges{{
        {options_.target_position_x_min, options_.target_position_x_max},
        {options_.forehand_target_position_y_min, options_.forehand_target_position_y_max},
        {options_.backhand_target_position_y_min, options_.backhand_target_position_y_max},
        {options_.target_position_z_min, options_.target_position_z_max},
        {options_.target_velocity_x_min, options_.target_velocity_x_max},
        {options_.target_velocity_y_min, options_.target_velocity_y_max},
    }};
    for (const auto& [minimum, maximum] : target_ranges) {
      AIMRT_CHECK_ERROR_THROW(
          std::isfinite(minimum) && std::isfinite(maximum) && minimum <= maximum,
          "Expected finite target ranges satisfying minimum <= maximum.");
    }
    AIMRT_CHECK_ERROR_THROW(
        std::isfinite(options_.target_velocity_z_min) && std::isfinite(options_.target_velocity_z_max) &&
            options_.target_velocity_z_min <= options_.target_velocity_z_max,
        "Expected finite target velocity Z range satisfying minimum <= maximum.");

    executor_ = core_.GetExecutorManager().GetExecutor(options_.executor);
    AIMRT_CHECK_ERROR_THROW(executor_ && executor_.SupportTimerSchedule(),
                            "Controller executor '{}' must support timers.", options_.executor);
    AIMRT_CHECK_ERROR_THROW(LoadDeploymentConfig(), "Load deployment config failed.");
    AIMRT_CHECK_ERROR_THROW(LoadOnnxPolicy(), "Load ONNX policy failed.");

    for (size_t index = 0; index < kJointStateTopics.size(); ++index) {
      subscribers_[index] = core_.GetChannelHandle().GetSubscriber(kJointStateTopics[index]);
      AIMRT_CHECK_ERROR_THROW(subscribers_[index], "Get subscriber '{}' failed.", kJointStateTopics[index]);
      AIMRT_CHECK_ERROR_THROW(
          aimrt::channel::Subscribe<aimrt::protocols::sensor::JointStateArray>(
              subscribers_[index], [this, index](const auto& msg) { OnJointState(index, msg); }),
          "Subscribe '{}' failed.", kJointStateTopics[index]);
    }
    subscribers_[4] = core_.GetChannelHandle().GetSubscriber(kImuTopic);
    AIMRT_CHECK_ERROR_THROW(subscribers_[4], "Get IMU subscriber failed.");
    AIMRT_CHECK_ERROR_THROW(aimrt::channel::Subscribe<aimrt::protocols::sensor::ImuState>(
                                subscribers_[4], [this](const auto& msg) { OnImu(msg); }),
                            "Subscribe IMU failed.");
    subscribers_[5] = core_.GetChannelHandle().GetSubscriber(kPoseTopic);
    AIMRT_CHECK_ERROR_THROW(subscribers_[5], "Get pelvis pose subscriber failed.");
    AIMRT_CHECK_ERROR_THROW(
        aimrt::channel::Subscribe<aimrt_mujoco_sim::protocols::PelvisPoseState>(
            subscribers_[5], [this](const auto& msg) { OnPose(msg); }),
        "Subscribe pelvis pose failed.");

    for (const auto* topic : kCommandTopics) {
      auto publisher = core_.GetChannelHandle().GetPublisher(topic);
      AIMRT_CHECK_ERROR_THROW(publisher, "Get command publisher '{}' failed.", topic);
      AIMRT_CHECK_ERROR_THROW(aimrt::channel::RegisterPublishType<aimrt::protocols::sensor::JointCommandArray>(publisher),
                              "Register command type '{}' failed.", topic);
      publishers_.emplace(topic, publisher);
    }
  } catch (const std::exception& error) {
    AIMRT_ERROR("Initialize failed: {}", error.what());
    return false;
  }
  AIMRT_INFO("Initialized v3 104-D/29-D virtual-strike controller.");
  return true;
}

bool VirtualStrikeControllerModule::Start() {
  timer_ = aimrt::executor::CreateTimer(executor_, std::chrono::milliseconds(20), [this] { ControlTick(); });
  AIMRT_INFO("Started 50 Hz virtual-strike controller.");
  return true;
}

void VirtualStrikeControllerModule::Shutdown() {
  if (timer_) timer_->Cancel();
  timer_.reset();
  ort_session_.reset();
  ort_session_options_.reset();
  ort_env_.reset();
  AIMRT_INFO("Virtual-strike controller shutdown.");
}

bool VirtualStrikeControllerModule::LoadDeploymentConfig() {
  const YAML::Node config = YAML::LoadFile(options_.deploy_config_path);
  all_joint_names_ = ReadStringList(config, "joint_names");
  defaults_ = ReadFloatList(config, "default_joint_pos");
  stiffness_ = ReadFloatList(config, "stiffness");
  damping_ = ReadFloatList(config, "damping");
  const YAML::Node action = config["actions"]["joint_pos"];
  action_offsets_ = ReadFloatList(action, "offset");
  action_scales_ = ReadFloatList(action, "scale");
  const auto joint_ids = action["joint_ids"];
  AIMRT_CHECK_ERROR_THROW(all_joint_names_.size() == 31 && defaults_.size() == 31 && stiffness_.size() == 31 &&
                              damping_.size() == 31 && action_offsets_.size() == 29 && action_scales_.size() == 29 &&
                              joint_ids.size() == 29,
                          "Expected v3 31-joint / 29-action deployment contract.");
  for (size_t index = 0; index < all_joint_names_.size(); ++index) full_joint_index_.emplace(all_joint_names_[index], index);
  for (size_t index = 0; index < joint_ids.size(); ++index) {
    const size_t full_index = joint_ids[index].as<size_t>();
    AIMRT_CHECK_ERROR_THROW(full_index < all_joint_names_.size(), "Invalid policy joint index {}.", full_index);
    policy_joint_names_.emplace_back(all_joint_names_[full_index]);
    policy_joint_index_.emplace(policy_joint_names_.back(), index);
  }
  command_groups_ = {
      {"/body_drive/waist_joint_command", {"waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"}},
      {"/body_drive/neck_joint_command", {"head_yaw_joint", "head_pitch_joint"}},
      {"/body_drive/arm_joint_command",
       {"left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
        "right_wrist_pitch_joint", "right_wrist_yaw_joint"}},
      {"/body_drive/leg_joint_command",
       {"left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
        "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"}}};
  for (const auto& [topic, names] : command_groups_) {
    (void)topic;
    for (const auto& name : names) AIMRT_CHECK_ERROR_THROW(full_joint_index_.contains(name), "Unknown configured joint '{}'.", name);
  }
  return true;
}

bool VirtualStrikeControllerModule::LoadOnnxPolicy() {
  AIMRT_CHECK_ERROR_THROW(std::filesystem::exists(options_.policy_path), "Policy '{}' does not exist.", options_.policy_path);
  ort_env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "a3_virtual_strike");
  ort_session_options_ = std::make_unique<Ort::SessionOptions>();
  ort_session_options_->SetIntraOpNumThreads(1);
  ort_session_options_->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
  ort_session_ = std::make_unique<Ort::Session>(*ort_env_, options_.policy_path.c_str(), *ort_session_options_);
  AIMRT_CHECK_ERROR_THROW(ort_session_->GetInputCount() == 2, "Expected ONNX inputs obs and time_step.");
  AIMRT_CHECK_ERROR_THROW(ort_session_->GetOutputCount() >= 1, "Policy has no outputs.");
  Ort::AllocatorWithDefaultOptions allocator;
  for (size_t i = 0; i < ort_session_->GetInputCount(); ++i) {
    auto name = ort_session_->GetInputNameAllocated(i, allocator);
    input_names_.emplace_back(name.get());
  }
  for (size_t i = 0; i < ort_session_->GetOutputCount(); ++i) {
    auto name = ort_session_->GetOutputNameAllocated(i, allocator);
    output_names_.emplace_back(name.get());
  }
  AIMRT_CHECK_ERROR_THROW(input_names_.size() == 2 && input_names_[0] == "obs" && input_names_[1] == "time_step" &&
                              output_names_[0] == "actions",
                          "Unexpected ONNX interface; expected obs, time_step -> actions.");
  const auto obs_shape = ort_session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  const auto time_shape = ort_session_->GetInputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
  const auto action_shape = ort_session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  AIMRT_CHECK_ERROR_THROW(obs_shape == std::vector<int64_t>({1, 104}) && time_shape == std::vector<int64_t>({1, 1}) &&
                              action_shape == std::vector<int64_t>({1, 29}),
                          "Unexpected ONNX tensor shapes.");
  return true;
}

void VirtualStrikeControllerModule::OnJointState(
    size_t stream_index, const std::shared_ptr<const aimrt::protocols::sensor::JointStateArray>& msg) {
  const auto& expected = command_groups_.at(kCommandTopics[stream_index]);
  if (msg->joints_size() != static_cast<int>(expected.size())) return;
  std::set<std::string> seen;
  std::unordered_map<std::string, JointSample> update;
  for (const auto& joint : msg->joints()) {
    if (std::ranges::find(expected, joint.name()) == expected.end() || !seen.insert(joint.name()).second ||
        !IsFinite(joint.position()) || !IsFinite(joint.velocity())) return;
    update.emplace(joint.name(), JointSample{joint.position(), joint.velocity()});
  }
  std::scoped_lock lock(state_mutex_);
  for (const auto& [name, sample] : update) state_cache_.joints[name] = sample;
  state_cache_.stamps[stream_index] = {true, std::chrono::system_clock::now()};
}

void VirtualStrikeControllerModule::OnImu(const std::shared_ptr<const aimrt::protocols::sensor::ImuState>& msg) {
  const auto& velocity = msg->angular_velocity();
  if (!IsFinite(velocity.x()) || !IsFinite(velocity.y()) || !IsFinite(velocity.z())) return;
  std::scoped_lock lock(state_mutex_);
  state_cache_.angular_velocity = {velocity.x(), velocity.y(), velocity.z()};
  state_cache_.stamps[4] = {true, std::chrono::system_clock::now()};
}

void VirtualStrikeControllerModule::OnPose(const std::shared_ptr<const aimrt_mujoco_sim::protocols::PelvisPoseState>& msg) {
  const auto& position = msg->position();
  const auto& orientation = msg->orientation();
  if (!IsFinite(position.x()) || !IsFinite(position.y()) || !IsFinite(position.z()) || !IsFinite(orientation.x()) ||
      !IsFinite(orientation.y()) || !IsFinite(orientation.z()) || !IsFinite(orientation.w())) return;
  std::scoped_lock lock(state_mutex_);
  state_cache_.position_w = {position.x(), position.y(), position.z()};
  state_cache_.pose_xyzw = {orientation.x(), orientation.y(), orientation.z(), orientation.w()};
  state_cache_.stamps[5] = {true, std::chrono::system_clock::now()};
}

bool VirtualStrikeControllerModule::SnapshotReady(StateCache& snapshot) {
  const auto now = std::chrono::system_clock::now();
  std::scoped_lock lock(state_mutex_);
  for (const auto& stamp : state_cache_.stamps) {
    if (!stamp.valid || now - stamp.received_at > std::chrono::milliseconds(options_.max_state_age_ms)) return false;
  }
  auto min_time = state_cache_.stamps.front().received_at;
  auto max_time = min_time;
  for (const auto& stamp : state_cache_.stamps) {
    min_time = std::min(min_time, stamp.received_at);
    max_time = std::max(max_time, stamp.received_at);
  }
  if (max_time - min_time > std::chrono::milliseconds(options_.max_state_skew_ms)) return false;
  for (const auto& name : all_joint_names_) {
    if (!state_cache_.joints.contains(name)) return false;
  }
  snapshot = state_cache_;
  return true;
}

void VirtualStrikeControllerModule::SampleTarget(size_t clip) {
  target_.clip = clip;
  target_.frame = 0;
  const int strike_frame = static_cast<int>(std::lround(0.38F * (clip_lengths_[clip] - 1)));
  const int min_delay_steps = static_cast<int>(std::ceil(-options_.post_strike_cutoff_time_to_strike_max / 0.02F - 1.0e-6F));
  const int max_delay_steps = static_cast<int>(std::floor(-options_.post_strike_cutoff_time_to_strike_min / 0.02F + 1.0e-6F));
  AIMRT_CHECK_ERROR_THROW(min_delay_steps <= max_delay_steps, "Cutoff range contains no 20 ms control step.");
  target_.cutoff_frame = strike_frame + std::uniform_int_distribution<int>(min_delay_steps, max_delay_steps)(rng_);
  AIMRT_CHECK_ERROR_THROW(target_.cutoff_frame < clip_lengths_[clip], "Cutoff frame exceeds motion clip length.");

  auto sample = [this](float min, float max) { return std::uniform_real_distribution<float>(min, max)(rng_); };
  target_.position_w[0] = sample(options_.target_position_x_min, options_.target_position_x_max);
  target_.position_w[1] = clip == 0
                              ? sample(options_.forehand_target_position_y_min, options_.forehand_target_position_y_max)
                              : sample(options_.backhand_target_position_y_min, options_.backhand_target_position_y_max);
  target_.position_w[2] = sample(options_.target_position_z_min, options_.target_position_z_max);
  target_.velocity_w = {
      sample(options_.target_velocity_x_min, options_.target_velocity_x_max),
      sample(options_.target_velocity_y_min, options_.target_velocity_y_max),
      sample(options_.target_velocity_z_min, options_.target_velocity_z_max),
  };
}

std::array<float, 104> VirtualStrikeControllerModule::BuildObservation(const StateCache& state) const {
  std::array<float, 104> obs{};
  obs[0] = static_cast<float>(state.angular_velocity[0]);
  obs[1] = static_cast<float>(state.angular_velocity[1]);
  obs[2] = static_cast<float>(state.angular_velocity[2]);
  const float x = static_cast<float>(state.pose_xyzw[0]);
  const float y = static_cast<float>(state.pose_xyzw[1]);
  const float z = static_cast<float>(state.pose_xyzw[2]);
  const float w = static_cast<float>(state.pose_xyzw[3]);
  // R^T * (0, 0, -1), for R mapping base coordinates to world coordinates.
  obs[3] = -2.0F * (x * z - w * y);
  obs[4] = -2.0F * (y * z + w * x);
  obs[5] = -(1.0F - 2.0F * (x * x + y * y));
  for (size_t i = 0; i < policy_joint_names_.size(); ++i) {
    const auto& joint = state.joints.at(policy_joint_names_[i]);
    obs[6 + i] = static_cast<float>(joint.position) - action_offsets_[i];
    obs[35 + i] = static_cast<float>(joint.velocity);
    obs[64 + i] = last_action_[i];
  }
  const float forward_x = 1.0F - 2.0F * (y * y + z * z);
  const float forward_y = 2.0F * (x * y + w * z);
  const float forward_norm = std::sqrt(forward_x * forward_x + forward_y * forward_y) + 1.0e-8F;
  obs[93] = forward_x / forward_norm;
  obs[94] = forward_y / forward_norm;
  obs[95] = -static_cast<float>(state.position_w[0]);
  obs[96] = -static_cast<float>(state.position_w[1]);
  obs[97] = target_.position_w[0] - static_cast<float>(state.position_w[0]);
  obs[98] = target_.position_w[1] - static_cast<float>(state.position_w[1]);
  obs[99] = target_.position_w[2] - static_cast<float>(state.position_w[2]);
  obs[100] = target_.velocity_w[0];
  obs[101] = target_.velocity_w[1];
  obs[102] = target_.velocity_w[2];
  const int strike_frame = static_cast<int>(std::lround(0.38 * (clip_lengths_[target_.clip] - 1)));
  obs[103] = static_cast<float>((strike_frame - target_.frame) * 0.02);
  return obs;
}

std::array<float, 29> VirtualStrikeControllerModule::RunPolicy(const std::array<float, 104>& observation,
                                                                int global_time_step) {
  std::array<float, 29> actions{};
  const std::array<int64_t, 2> obs_shape{1, 104};
  const std::array<int64_t, 2> step_shape{1, 1};
  const float time_step = static_cast<float>(global_time_step);
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<Ort::Value, 2> inputs{
      Ort::Value::CreateTensor<float>(memory, const_cast<float*>(observation.data()), observation.size(), obs_shape.data(), 2),
      Ort::Value::CreateTensor<float>(memory, const_cast<float*>(&time_step), 1, step_shape.data(), 2)};
  const std::array<const char*, 2> names{"obs", "time_step"};
  const std::array<const char*, 1> output_names{"actions"};
  auto outputs = ort_session_->Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(), output_names.data(), 1);
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  if (info.GetShape() != std::vector<int64_t>({1, 29})) throw std::runtime_error("ONNX actions shape changed at runtime");
  std::copy_n(outputs[0].GetTensorData<float>(), actions.size(), actions.begin());
  for (const float action : actions) {
    if (!std::isfinite(action)) throw std::runtime_error("ONNX returned non-finite action");
  }
  return actions;
}

void VirtualStrikeControllerModule::PublishGroup(const std::string& topic, const std::vector<std::string>& names,
                                                  const std::array<float, 29>* actions) {
  aimrt::protocols::sensor::JointCommandArray message;
  for (const auto& name : names) {
    const size_t full_index = full_joint_index_.at(name);
    auto* command = message.add_joints();
    command->set_name(name);
    float position = defaults_[full_index];
    if (actions != nullptr) {
      if (const auto it = policy_joint_index_.find(name); it != policy_joint_index_.end()) {
        position = action_offsets_[it->second] + action_scales_[it->second] * (*actions)[it->second];
      }
    }
    command->set_position(position);
    command->set_velocity(0.0);
    command->set_effort(0.0);
    command->set_stiffness(stiffness_[full_index]);
    command->set_damping(damping_[full_index]);
  }
  aimrt::channel::Publish(publishers_.at(topic), message);
}

void VirtualStrikeControllerModule::PublishCommands(const std::array<float, 29>* actions) {
  for (const auto& [topic, names] : command_groups_) PublishGroup(topic, names, actions);
}

void VirtualStrikeControllerModule::PublishSafeHold() { PublishCommands(nullptr); }

void VirtualStrikeControllerModule::LogInvalidStateThrottled(const char* reason) {
  const auto now = std::chrono::system_clock::now();
  if (now - last_invalid_log_ >= std::chrono::seconds(1)) {
    AIMRT_WARN("Holding v3 default pose: {}.", reason);
    last_invalid_log_ = now;
  }
}

void VirtualStrikeControllerModule::ControlTick() {
  StateCache state;
  if (!SnapshotReady(state)) {
    PublishSafeHold();
    LogInvalidStateThrottled("joint, IMU, or pelvis truth is missing/stale/skewed");
    return;
  }
  if (target_.frame == 0 && target_.position_w == std::array<float, 3>{}) SampleTarget(0);
  try {
    const auto observation = BuildObservation(state);
    const auto actions = RunPolicy(observation, clip_offsets_[target_.clip] + target_.frame);
    PublishCommands(&actions);
    last_action_ = actions;
    ++target_.frame;
    if (target_.frame > target_.cutoff_frame) {
      const size_t next_clip = options_.alternate_clips ? 1 - target_.clip : target_.clip;
      SampleTarget(next_clip);
    }
  } catch (const std::exception& error) {
    PublishSafeHold();
    LogInvalidStateThrottled(error.what());
  }
}

}  // namespace aimrt_mujoco_sim::virtual_strike_controller_module
