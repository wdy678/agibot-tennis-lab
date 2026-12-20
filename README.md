# Agibot Tennis Lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## A3 桌面抓球与乒乓球发球

本仓库基于 [Agibot Tennis Lab](https://github.com/RL2-ping-pong-team-2026/agibot_tennis_lab) 整理，保留上游许可证和原安装说明。桌面抓球与发球研究分开评测。

**[A3 桌面抓球 Sim2Sim 运行报告（2026-12-20）](docs/research_agent/reports/20261220_A3-retain-run.md)**

身体、左手和反馈均为 50 Hz。理想合成定位下，MuJoCo 和 PhysX 各通过 4/5 个开发球位，共同通过 3/5。中心参与选型，其余四角共同通过 2/4。两次提前试提仍判失败，指力与延迟尚待实测。当前版本仅用于离线验证。

- [中心点双端视频](artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/center_side_by_side.mp4) · [五点对照图](artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/five_points.png) · [控制器](scripts/table_lift/retain50.py)
- 用 Python 3.11 和 NumPy 执行 `python scripts/table_lift/retain_trace.py` 可复核本次接触记录。完整仿真见[运行与复核](docs/research_agent/reports/20261220_A3-retain-run.md#运行与复核)。
- [早期传感对照和合成数据格式](docs/research_agent/reports/20261219_A3-sensors-physx.md)记录原始网格、动捕接口与扰动测试。
- [MuJoCo 跨版本覆盖图](artifacts/table_lift/20261218-010439Z_EXP-20261218-TL11_slew/coverage.png)和[抓球视频](artifacts/table_lift/20261218-010439Z_EXP-20261218-TL11_slew/T_n3_B_50hz.mp4)展示此前的仿真结果。
- [抓球控制与验证](scripts/table_lift)包括全身控制、定位和传感模型。[发球状态页](docs/research_agent/PROJECT_STATUS.md)记录研究基线、有效结论与限制。
- [仿真环境](source)、[脚本](scripts)、[部署示例](deploy)、[测试](tests)、[参考数据](data/serve_reference)和[研究合同](docs/research_agent/contracts)分别存放。

### 抓球离线验证

已测试环境为 Linux x86_64、Python 3.11、NumPy 1.26、MuJoCo 3.1.6、SciPy、Pillow、PyYAML、pytest 以及 Isaac Sim 提供的 ROS 2 Humble Python 桥。PhysX 使用 SAPIEN 3.0.2 CPU。进入相应 Python 环境后在仓库根目录执行。

```bash
python -m pip install --target tmp/tl12/physx --no-deps sapien==3.0.2 transforms3d==0.4.2
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/table_lift
python scripts/table_lift/sensor_screen.py static
python scripts/table_lift/physx_screen.py static
```

旧版 TL11 的第二套 MuJoCo 运行时需要单独安装，不应替换控制器环境。

```bash
python -m pip install --target artifacts/table_lift/runtime-tl09 --only-binary=:all: --no-deps mujoco==3.3.7
python scripts/table_lift/slew50.py static
```

仓库保留运行依赖的冻结模型、关键输入、逐回合结果、50 Hz 采样和部分演示。除 TL20 的 4 kHz 接触与高度数据和以下四条中心对照以外的高频轨迹、训练日志、运行时和上游缺失的 LFS 图片未打包。完整历史复核需要原工作区的逐帧档案。旧报告中的绝对路径指向当时工作区。参考网页的大型 replay.json 可从原始 ZIP 解出。模型包为保持原有校验值而原样保存，使用和再分发需遵循各自条款。

### 复核 PhysX 中心抓球

在上述离线环境中恢复两端中心的张手和抓球记录。恢复工具逐条校验 SHA256，拒绝覆盖不一致的本地文件。下列命令只复算已有记录，不启动训练或机器人。

```bash
python scripts/table_lift/restore_center.py
python scripts/table_lift/physx_screen.py verify artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx
```

## Isaac Lab overview

This project provides table tennis reinforcement learning environments for the Agibot A3 robot, built on top of [IsaacLab](https://github.com/isaac-sim/IsaacLab).

Currently only supports the Agibot **A3-31dof** robot.


## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
- Install the Agibot A3 RL IsaacLab standalone environments.

  - Clone or copy this repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory):

    ```bash
    git clone https://github.com/wdy678/agibot-tennis-lab.git
    cd agibot-tennis-lab
    ```
  - Use a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    conda activate env_isaaclab
    ./agibot_tennis_lab.sh -i
    # Then deactivate and reactivate the environment to load the project helpers.
    conda deactivate
    conda activate env_isaaclab
    ```

- Download the robot description files.

  The A3 tasks use the custom URDF bundle directly. Clone it to a local directory:

  ```bash
  git clone https://github.com/RL2-ping-pong-team-2026/a3_31dof_rev_1_0_bundle.git
  ```

  Then update `AGIBOT_A3_URDF_PATH` in
  `source/agibot_tennis_lab/agibot_tennis_lab/assets/robots/agibot.py` so the path points to the downloaded URDF:

  ```python
  AGIBOT_A3_URDF_PATH = "/absolute/path/to/a3_31dof_rev_1_0_bundle/a3_31dof_rev_1_0.urdf"
  ```

- Verify that the environments are correctly installed by:

  - Listing the available tasks:

    ```bash
    ./agibot_tennis_lab.sh -l
    ```

  - Running a task:

    ```bash
    ./agibot_tennis_lab.sh -t --task Agibot-A3-31dof-TableTennis-Racket-Fixed \
      --motion_file_1 /path/to/forehand.npz --motion_file_2 /path/to/backhand.npz
    # same as
    python scripts/rsl_rl/train.py --headless --task Agibot-A3-31dof-TableTennis-Racket-Fixed \
      --motion_file_1 /path/to/forehand.npz --motion_file_2 /path/to/backhand.npz
    ```

  - Previewing the table-tennis scene without a policy or motion file:

    ```bash
    python scripts/assets/preview_table_tennis_scene.py
    ```

    The procedural asset uses a regulation-size 2.74 m by 1.525 m playing
    surface at 0.76 m height, a 0.1525 m net, and collidable supports. It is
    included in the registered table-tennis and ball-strike environments; the
    preview and ball-strike scene also include a regulation 40 mm ball.

  - Inference with a trained agent:

    ```bash
    ./agibot_tennis_lab.sh -p --task Agibot-A3-31dof-TableTennis-Racket-Fixed \
      --motion_file_1 /path/to/forehand.npz --motion_file_2 /path/to/backhand.npz \
      --checkpoint /path/to/model.pt
    # same as
    python scripts/rsl_rl/play.py --task Agibot-A3-31dof-TableTennis-Racket-Fixed \
      --motion_file_1 /path/to/forehand.npz --motion_file_2 /path/to/backhand.npz \
      --checkpoint /path/to/model.pt
    ```

## First-stage Ball Release

`Agibot-A3-OmniHand-Ball-Release-v0` is the first-stage left-hand task. The ball
starts inside the closed hand, the arm is held in a vertical-drop pose, and the
policy controls only the ten active finger joints. It is rewarded for holding
the ball near its starting palm-relative pose before the release cue, then for
opening the hand and producing a near-ballistic vertical drop with low sideways
motion. Trials require a valid 0.5-second hold, physical detachment, then at least
0.22 seconds and 20 cm of free fall. Horizontal drift must stay within 2 cm and
horizontal speed within 0.10 m/s. Early drops, lateral throws, missing releases,
and renewed contact fail the trial. Episode success rates are logged separately
from reward under `Release/*`.
This task starts from a seeded grasp; it does not train picking a ball up from
another surface.

The initial grasp is a geometric seed, not yet a physics-validated stable grasp.
See [the stage-one design and validation status](docs/ball_release_stage1.md).

When ready to train, use the regular PPO launcher without the motion files used
by the racket-imitation task:

```bash
./agibot_tennis_lab.sh -t --task Agibot-A3-OmniHand-Ball-Release-v0 \
  --num_envs 2048 --max_iterations 10000
```

The command is documented here only; it has not been run as part of this change.

## Evaluation

Collect strike-time tracking errors by running batched inference and writing one
row per sampled strike:

```bash
python scripts/vis/collect_error.py \
  --task Agibot-A3-31dof-TableTennis-Racket-Fixed \
  --checkpoint <checkpoint dir>/model.pt \
  --motion_file_1 /path/to/forehand.npz \
  --motion_file_2 /path/to/backhand.npz
```
Render them as contour maps over the target Y/Z grid:

```bash
python scripts/vis/vis_error.py --csv_path <checkpoint dir>/error/strike_samples.csv
```



We consider a policy ready for sim2real when the mean Position Error is below **0.04 m**, the mean Velocity Error below **0.2 m/s**, and the mean Orientation Error below **10 deg**.

## Sim2Sim

The MuJoCo simulator and controller are built with AimRT and iceoryx. It requires Linux, a C++20 compiler,
CMake 3.24+, Python 3, Git, and MuJoCo viewer dependencies (OpenGL/X11
packages).

The bundled dependencies are `deploy/thirdparty/AimRT/` and
`deploy/thirdparty/onnxruntime-linux-x64-1.22.0/`. Configure and install
incrementally without using `deploy/build.sh`, which removes `build/install`:

```bash
cd deploy
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DAIMRT_MUJOCO_SIM_INSTALL=ON \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build --target install --parallel "$(nproc)"
```

Start the simulator in the first terminal. The launcher starts or reuses the
iceoryx RouDi daemon (`iox-roudi`):

```bash
cd deploy/build/install/bin
./start_a3_pingpong_iceoryx.sh
```

Keep it running and start the policy controller in a second terminal:

```bash
cd deploy/build/install/bin
./start_a3_virtual_strike_controller.sh
```

The simulator remains frozen at the `stand` keyframe until it receives all four
controller command groups. The policy updates joint setpoints at 50 Hz, while
MuJoCo recomputes their PD control at every 1 kHz physics tick.

## Acknowledgements

This repository is built upon the support and contributions of the following open-source projects. Special thanks to:

- [IsaacLab](https://github.com/isaac-sim/IsaacLab): The foundation for training and running codes.
- [robot_lab](https://github.com/fan-ziqi/robot_lab): Referenced for project structure and parts of the implementation.
- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking): Versatile humanoid control framework for motion tracking.
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab): A comprehensive reinforcement learning framework for Unitree robots, providing essential tools and resources for training and deploying RL agents.
