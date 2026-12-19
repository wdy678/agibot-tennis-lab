// Copyright (c) 2026, AgiBot Inc.
// All rights reserved.

#include "aimrt_pkg_c_interface/pkg_macro.h"
#include "virtual_strike_controller_module/virtual_strike_controller_module.h"

static std::tuple<std::string_view, std::function<aimrt::ModuleBase*()>> aimrt_module_register_array[]{
    {"VirtualStrikeControllerModule", []() -> aimrt::ModuleBase* {
       return new aimrt_mujoco_sim::virtual_strike_controller_module::VirtualStrikeControllerModule();
     }}};

AIMRT_PKG_MAIN(aimrt_module_register_array)
