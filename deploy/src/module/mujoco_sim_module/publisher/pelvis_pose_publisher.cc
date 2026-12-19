// Copyright (c) 2026, AgiBot Inc.
// All rights reserved.

#include "mujoco_sim_module/publisher/pelvis_pose_publisher.h"

#include <cstring>

#include "mujoco_sim_module/common/xmodel_reader.h"
#include "mujoco_sim_module/publisher/utils.h"

namespace YAML {
template <>
struct convert<aimrt_mujoco_sim::mujoco_sim_module::publisher::PelvisPosePublisher::Options> {
  using Options = aimrt_mujoco_sim::mujoco_sim_module::publisher::PelvisPosePublisher::Options;

  static bool decode(const Node& node, Options& rhs) {
    if (!node.IsMap()) return false;
    rhs.bind_framepos = node["bind_framepos"].as<std::string>();
    rhs.bind_framequat = node["bind_framequat"].as<std::string>();
    return true;
  }
};
}  // namespace YAML

namespace aimrt_mujoco_sim::mujoco_sim_module::publisher {

void PelvisPosePublisher::SetMj(mjModel* m, mjData* d) {
  m_ = m;
  d_ = d;
}

void PelvisPosePublisher::RegisterSensorAddr() {
  framepos_addr_ = common::GetSensorIdBySensorName(m_, options_.bind_framepos).value_or(-1);
  framequat_addr_ = common::GetSensorIdBySensorName(m_, options_.bind_framequat).value_or(-1);
  AIMRT_CHECK_ERROR_THROW(framepos_addr_ >= 0 && framequat_addr_ >= 0,
                          "Pelvis pose sensors '{}' or '{}' were not found.", options_.bind_framepos,
                          options_.bind_framequat);
}

void PelvisPosePublisher::Initialize(YAML::Node options_node) {
  if (options_node && !options_node.IsNull()) options_ = options_node.as<Options>();
  RegisterSensorAddr();
  avg_interval_base_ = GetAvgIntervalBase(channel_frq_);
  AIMRT_CHECK_ERROR_THROW(
      aimrt::channel::RegisterPublishType<aimrt_mujoco_sim::protocols::PelvisPoseState>(publisher_),
      "Register pelvis pose publish type failed.");
}

void PelvisPosePublisher::PublishSensorData() {
  static constexpr uint32_t kOneMegabyte = 1024 * 1024;
  if (counter_++ < avg_interval_) return;

  struct Sample {
    double pos[3];
    double quat_wxyz[4];
  } sample{};
  std::memcpy(sample.pos, &d_->sensordata[framepos_addr_], sizeof(sample.pos));
  std::memcpy(sample.quat_wxyz, &d_->sensordata[framequat_addr_], sizeof(sample.quat_wxyz));

  executor_.Execute([this, sample]() {
    aimrt_mujoco_sim::protocols::PelvisPoseState pose;
    auto* position = pose.mutable_position();
    position->set_x(sample.pos[0]);
    position->set_y(sample.pos[1]);
    position->set_z(sample.pos[2]);

    // MuJoCo framequat is w/x/y/z; AimRT geometry Quaternion is x/y/z/w.
    auto* orientation = pose.mutable_orientation();
    orientation->set_x(sample.quat_wxyz[1]);
    orientation->set_y(sample.quat_wxyz[2]);
    orientation->set_z(sample.quat_wxyz[3]);
    orientation->set_w(sample.quat_wxyz[0]);

    aimrt::channel::Publish(publisher_, pose);
  });

  avg_interval_ += avg_interval_base_;
  if (counter_ > kOneMegabyte) {
    avg_interval_ -= kOneMegabyte;
    counter_ -= kOneMegabyte;
  }
}

}  // namespace aimrt_mujoco_sim::mujoco_sim_module::publisher
