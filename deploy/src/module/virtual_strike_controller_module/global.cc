// Copyright (c) 2026, AgiBot Inc.
// All rights reserved.

#include "virtual_strike_controller_module/global.h"

namespace aimrt_mujoco_sim::virtual_strike_controller_module {
namespace {
aimrt::logger::LoggerRef g_logger;
}

void SetLogger(aimrt::logger::LoggerRef logger) { g_logger = logger; }
aimrt::logger::LoggerRef GetLogger() { return g_logger; }

}  // namespace aimrt_mujoco_sim::virtual_strike_controller_module
