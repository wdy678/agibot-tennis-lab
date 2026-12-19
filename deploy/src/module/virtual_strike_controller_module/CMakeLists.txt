# Copyright (c) 2026, AgiBot Inc.
# All rights reserved.

add_library(aimrt_mujoco_sim_virtual_strike_controller_module STATIC)
add_library(aimrt_mujoco_sim::virtual_strike_controller_module ALIAS
            aimrt_mujoco_sim_virtual_strike_controller_module)

target_sources(aimrt_mujoco_sim_virtual_strike_controller_module
               PRIVATE global.cc virtual_strike_controller_module.cc)
target_include_directories(
  aimrt_mujoco_sim_virtual_strike_controller_module
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>)
target_link_libraries(
  aimrt_mujoco_sim_virtual_strike_controller_module
  PRIVATE yaml-cpp::yaml-cpp
  PUBLIC aimrt::interface::aimrt_module_cpp_interface
         aimrt::interface::aimrt_module_protobuf_interface
         aimrt::protocols::sensor_pb_gencode
         aimrt::protocols::actuator_pb_gencode
         aimrt_mujoco_sim::virtual_strike_pose_pb_gencode
         onnxruntime::onnxruntime)
