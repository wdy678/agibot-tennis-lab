// Copyright (c) 2026, AgiBot Inc.
// All rights reserved.

#pragma once

#include "mujoco_sim_module/publisher/publisher_base.h"

#include "aimrt_module_protobuf_interface/channel/protobuf_channel.h"
#include "pelvis_pose.pb.h"

namespace aimrt_mujoco_sim::mujoco_sim_module::publisher {

class PelvisPosePublisher final : public PublisherBase {
 public:
  struct Options {
    std::string bind_framepos;
    std::string bind_framequat;
  };

  void Initialize(YAML::Node options_node) override;
  void Start() override {}
  void Shutdown() override {}
  std::string_view Type() const noexcept override { return "pelvis_pose"; }
  void SetMj(mjModel* m, mjData* d) override;
  void SetPublisherHandle(aimrt::channel::PublisherRef publisher_handle) override { publisher_ = publisher_handle; }
  void SetExecutor(aimrt::executor::ExecutorRef executor) override { executor_ = executor; }
  void SetFreq(uint32_t freq) override { channel_frq_ = freq; }
  void PublishSensorData() override;

 private:
  void RegisterSensorAddr();

  Options options_;
  mjModel* m_ = nullptr;
  mjData* d_ = nullptr;
  int framepos_addr_ = -1;
  int framequat_addr_ = -1;
  aimrt::channel::PublisherRef publisher_;
  aimrt::executor::ExecutorRef executor_;
  uint32_t channel_frq_ = 1000;
  double avg_interval_base_ = 1.0;
  double avg_interval_ = 0.0;
  uint32_t counter_ = 0;
};

}  // namespace aimrt_mujoco_sim::mujoco_sim_module::publisher
