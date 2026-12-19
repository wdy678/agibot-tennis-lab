# Copyright (c) 2026, AgiBot Inc.
# All rights reserved.

add_library(aimrt_mujoco_sim_virtual_strike_controller_pkg SHARED pkg_main.cc)
add_library(aimrt_mujoco_sim::virtual_strike_controller_pkg ALIAS
            aimrt_mujoco_sim_virtual_strike_controller_pkg)
target_link_libraries(
  aimrt_mujoco_sim_virtual_strike_controller_pkg
  PRIVATE aimrt::interface::aimrt_pkg_c_interface
          aimrt_mujoco_sim::virtual_strike_controller_module)
set_target_properties(aimrt_mujoco_sim_virtual_strike_controller_pkg PROPERTIES
                      OUTPUT_NAME virtual_strike_controller_pkg)
if(AIMRT_MUJOCO_SIM_INSTALL)
  set_target_properties(aimrt_mujoco_sim_virtual_strike_controller_pkg PROPERTIES
                        INSTALL_RPATH "$ORIGIN")
  install(
    TARGETS aimrt_mujoco_sim_virtual_strike_controller_pkg
    EXPORT ${INSTALL_CONFIG_NAME}
    LIBRARY DESTINATION lib)
endif()
