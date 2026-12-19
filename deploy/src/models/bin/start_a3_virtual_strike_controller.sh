#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if ! pgrep -x iox-roudi >/dev/null; then
  echo "iox-roudi is not running; start the simulator launcher first." >&2
  exit 1
fi

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}$(pwd):$(pwd)/../lib"
exec ./aimrt_main --cfg_file_path=./cfg/a3_virtual_strike_controller_iceoryx_cfg.yaml
