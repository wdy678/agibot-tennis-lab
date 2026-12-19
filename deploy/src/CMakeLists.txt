# Copyright (c) 2023, AgiBot Inc.
# All rights reserved

set_root_namespace("aimrt_mujoco_sim")

add_subdirectory(protocols/virtual_strike_pose)

add_subdirectory(module/mujoco_sim_module)

add_subdirectory(pkg/mujoco_sim_pkg)

add_subdirectory(module/virtual_strike_controller_module)
add_subdirectory(pkg/virtual_strike_controller_pkg)

# models = the a3_pingpong sim the virtual strike controller needs; build it always. It is
# self-contained (copies its own src/models/bin, depends only on aimrt::runtime::main).
add_subdirectory(models)

