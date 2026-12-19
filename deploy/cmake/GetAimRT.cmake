# Copyright (c) 2023, AgiBot Inc.
# All rights reserved.

include(FetchContent)

message(STATUS "get aimrt ...")

set(aimrt_DOWNLOAD_URL
    "https://github.com/AimRT/AimRT/archive/refs/tags/v1.6.0.tar.gz"
    CACHE STRING "AimRT source archive URL.")

get_filename_component(AIMRT_PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(AIMRT_BUNDLED_SOURCE "${AIMRT_PROJECT_ROOT}/thirdparty/AimRT")
set(AIMRT_SOURCE_DIR "${aimrt_LOCAL_SOURCE}")

if(NOT AIMRT_SOURCE_DIR AND EXISTS "${AIMRT_BUNDLED_SOURCE}/CMakeLists.txt")
  set(AIMRT_SOURCE_DIR "${AIMRT_BUNDLED_SOURCE}")
endif()

if(AIMRT_SOURCE_DIR)
  if(NOT EXISTS "${AIMRT_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "AimRT source directory does not contain CMakeLists.txt: ${AIMRT_SOURCE_DIR}")
  endif()

  message(STATUS "Using local AimRT source: ${AIMRT_SOURCE_DIR}")
  FetchContent_Declare(
    aimrt
    SOURCE_DIR ${AIMRT_SOURCE_DIR}
    OVERRIDE_FIND_PACKAGE)
else()
  message(STATUS "Local AimRT source not found; downloading ${aimrt_DOWNLOAD_URL}")
  FetchContent_Declare(
    aimrt
    URL ${aimrt_DOWNLOAD_URL}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    OVERRIDE_FIND_PACKAGE)
endif()

# Wrap it in a function to restrict the scope of the variables
function(get_aimrt)
  FetchContent_GetProperties(aimrt)
  if(NOT aimrt_POPULATED)
    set(AIMRT_BUILD_RUNTIME ON)

    set(AIMRT_BUILD_WITH_PROTOBUF ON)

    set(AIMRT_BUILD_WITH_ROS2 OFF)
    set(AIMRT_BUILD_ICEORYX_PLUGIN ON)
    set(AIMRT_BUILD_NET_PLUGIN OFF)
    set(AIMRT_BUILD_ROS2_PLUGIN OFF)
    set(AIMRT_BUILD_TIME_MANIPULATOR_PLUGIN OFF)
    set(AIMRT_BUILD_ECHO_PLUGIN OFF)

    FetchContent_MakeAvailable(aimrt)
  endif()
endfunction()

get_aimrt()
