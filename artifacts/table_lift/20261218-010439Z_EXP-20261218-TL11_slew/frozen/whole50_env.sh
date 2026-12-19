# Source inside env_isaaclab or a Python 3.11 environment with the same Isaac Sim bridge.
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
ROS_BRIDGE="$(python -c 'import sys; print(sys.prefix)')/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble"
export PYTHONPATH="$ROS_BRIDGE/rclpy:${PYTHONPATH:-}" LD_LIBRARY_PATH="$ROS_BRIDGE/lib:${LD_LIBRARY_PATH:-}"
export ROS_LOCALHOST_ONLY=1
