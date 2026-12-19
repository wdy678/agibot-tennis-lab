// Copyright (c) 2026, AgiBot Inc.
// All rights reserved.

#pragma once

#include "aimrt_module_cpp_interface/logger/logger.h"

namespace aimrt_mujoco_sim::virtual_strike_controller_module {

void SetLogger(aimrt::logger::LoggerRef logger);
aimrt::logger::LoggerRef GetLogger();

}  // namespace aimrt_mujoco_sim::virtual_strike_controller_module
