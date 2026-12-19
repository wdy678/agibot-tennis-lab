# Copyright (c) 2026, AgiBot Inc.
# All rights reserved.

add_protobuf_gencode_target_for_proto_path(
  TARGET_NAME aimrt_mujoco_sim_virtual_strike_pose_pb_gencode
  PROTO_PATH ${CMAKE_CURRENT_SOURCE_DIR}
  GENCODE_PATH ${CMAKE_CURRENT_BINARY_DIR}
  DEP_PROTO_TARGETS aimrt::protocols::geometry_pb_gencode)
add_library(aimrt_mujoco_sim::virtual_strike_pose_pb_gencode ALIAS
            aimrt_mujoco_sim_virtual_strike_pose_pb_gencode)

if(AIMRT_MUJOCO_SIM_INSTALL)
  set_property(TARGET aimrt_mujoco_sim_virtual_strike_pose_pb_gencode
               PROPERTY EXPORT_NAME virtual_strike_pose_pb_gencode)
  install(
    TARGETS aimrt_mujoco_sim_virtual_strike_pose_pb_gencode
    EXPORT ${INSTALL_CONFIG_NAME}
    ARCHIVE DESTINATION lib
            FILE_SET HEADERS
            DESTINATION include/aimrt_mujoco_sim_virtual_strike_pose_pb_gencode)
endif()
