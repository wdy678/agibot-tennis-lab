# EXP-20261119-010 S1 零动作等价性静态说明（0 个研究 episode）

> 合同：`docs/research_agent/contracts/EXP-20261119-010-release-state-observability-v2.md`（A 级，Approved）
> 对照物：层 C = `artifacts/drop_serve/release_state_observability/EXP-20261119-010/s1a_code_snapshot_pre/`
> 层 D = `source/...`（当前磁盘）；两者哈希见同目录 `hash_layer_d.json`
> 本文性质：**静态代码论证**（用户批准项 6）。动态佐证来自单测，不新增加任何研究 episode。

---

## 1. 结论

1. **改动面 = 两个合同允许文件 + 四个新建工具文件**。层 C 的其余 8 个条目（`base_env.py`、
   `adapters.py`、`serve_metrics.py`、`center_residual_baseline.py`、三个 XML、reference bank）
   SHA256 与合同 §4.1 逐字节一致（由 `freeze_exp010_layer_d.py` 每次生成时强制校验，漂移即 raise）。
2. **环境侧改动是纯追加**：`drop_serve.py` 9 个 hunk、**+343 行 / −1 行**；`drop_serve_cfg.py`
   1 个 hunk、**+16 行 / −0 行**。唯一被删除的一行是
   `phase_at_action = self._phase_buf.clone() if cfg.residual_step_log else None`，
   它被等价替换为条件扩展版（`residual_step_log or decision_snapshot_log`），语义是"要不要多克隆一份
   只读 phase 缓冲"，不涉及控制、物理或 RNG。
3. **不存在任何写入物理状态的新代码路径**。新增区域（`drop_serve.py:1164–1466`）内出现的物理量全部是
   **读取**（`d.qpos[...]`、`d.qvel[...]`、`d.time`、`d.site_xpos/site_xmat/sensordata`）；唯一的
   `mj_forward` 与 `scratch.*` 赋值位于 `_racket_site_frame_probe`（:1425），它只作用于临时
   `mjData`，且仓库内**只有单测调用它**（`grep` 结果：两个调用点均在
   `scripts/mujoco_rl/test_decision_snapshot_interface.py:269,310`）。新增代码不含
   `mj_step`、`torch.rand*`、`np.random*`、`manual_seed`、`qacc_warmup` 或任何 `d.ctrl[...] =` 写入。
4. **旗标关闭 ⇒ 逐字节回到层 C 行为**，除构造期新增的一次校验（见 §4 残余风险）。
   所有 episode 级新增字段都挂在同一个 `if cfg.decision_snapshot_log:` 之下（:1020、:1493、:1528、:1797）。
   `decision_snapshot_log` 默认 `False`，且 `center_residual_baseline.build_center_cfg` 不打开它
   （该文件内 `decision_snapshot_log / decision_phase_band / late_gate_phase_start` 零命中）。
5. **动态佐证**（同一次 `pytest` 运行，0 研究 episode）：`test_T3_recording_is_lazy_bit_for_bit` 在
   **零动作**流上以旗标 off/on 各跑一遍，逐窗口断言 `qpos / qvel / ctrl / ball_pos / ball_vel`
   位级相等、`obs` 张量逐元素相等、`t / reward / done / release_time / phase / contact` 相等，
   并在 episode 级断言 `release_time / release_position / release_velocity / landing_xy /
   landing_error / legal_serve / contact` 相等。`test_T3_flag_off_extras_schema_is_layer_C` 断言
   旗标关闭时 5 个新 extras 键**根本不出现**。⇒ 用户验收项"新增记录没有改变物理轨迹"在零动作
   条件下已由构造性证据 + 逐窗口位比较双重覆盖。

**结论标签**：`Supported`（静态 + 零动作动态一致）。**不是** `Verified`：`Verified` 需要 B 级 R-gate
用真实策略动作与既有 EXP-009 归档做前缀位比较（合同 §6.2），本文不替代它。

---

## 2. 逐 hunk 分类（层 C → 层 D）

| # | 位置（层 D 行号） | 内容 | 生效条件 | 对物理/RNG 的影响 |
|---|---|---|---|---|
| 1 | :9 `import math` | 标准库导入 | 恒定 | 无 |
| 2 | :71–72 `FRAME_LINVEL_SENSOR_IS_WORLD=True`、`FRAME_ANGVEL_SENSOR_IS_SITE=False` | 坐标系约定常量 | 仅被读取 | 无 |
| 3 | :265–275 构造期 6 个 Python 容器 + 3 个标量占位 | `_decision_snapshot` 等记账槽 | 恒定分配（`[None] * num_envs`） | 无：纯 Python list，不触 torch/mujoco |
| 4 | :511 `self._init_decision_snapshot_io()` | 构造期解析传感器地址、校验 `opt.timestep == cfg.sim_dt`、控制周期 | 恒定调用；旗标关闭时校验后 `return` | 无写；见 §4 新增失败模式 |
| 5 | :1020–1026 `reset_idx` 清零 6 个记账槽 | 每 episode 复位 | `if self.drop_serve_cfg.decision_snapshot_log` | 无 |
| 6 | :1164–1170 `_optional_sensor_adr` | `mj_name2id` 按 **name** 取址 | 被 #4 调用 | 只读 |
| 7 | :1168–1222 `_init_decision_snapshot_io` | 8 项前置校验（`use_residual_control`、`residual_gating`、band 有序、`late_gate_phase_start > lo`、两个传感器存在、ball geom 存在、半径 == `BALL_RADIUS_M`） | 旗标关闭只走前 4 行 | 只读；不满足即 raise（**无静默回退**） |
| 8 | :1224–1252 `_update_decision_timing`（D6） | gate 上升沿步号、授权步计数、带内命中计数、late-gate 起始步号 | `if cfg.decision_snapshot_log` | 只读 `gate_open`/`phase_at_action`，写 Python int 计数器 |
| 9 | :1254–1281 `_ballistic_face_contact_time` | 附录 B 冻结拍面二次求根 | 被 #11 调用 | 纯静态函数，输入数组不修改 |
| 10 | :1283–1389 `_record_decision_snapshot`（D1） | 先判带（普通步立即 `return`），再 4 项 raise（重复写 / 已接触 / 未确认离手 / 带内命中数 ≠ 1），最后拷贝 float64 状态进 dict | `if cfg.decision_snapshot_log` | 只读；调用点见 #14（`mj_step` 之前） |
| 11 | :1391–1423 `_decision_missing_reason` / `_decision_records` | 封闭 reason code 分类与 episode 级记录打包 | 同 #10 的旗标（在 #14 内） | 只读 |
| 12 | :1425–1465 `_racket_site_frame_probe` | T2 传感器坐标系探针（scratch `mjData` + `mj_jacSite`） | **仅测试调用** | 不触碰 live data |
| 13 | :1491–1494 `step()` 内 `log_phase` 与 `_update_decision_timing` 调用 | 见 #5/#8 | 旗标 | 多一次 `_phase_buf.clone()`（只读张量拷贝） |
| 14 | :1528–1531 快照调用点 / :1797–1802 episode extras 追加 | 记录调用位于 `d.ctrl[act_id] = ...`（:1523）之后、`for _ in range(decimation)`（:1535）与其中第一次 `mujoco.mj_step`（:1547）之前；extras 追加 `decision_status/missing_reason/snapshot/timing` + `episode_length_steps` + `episode_termination_reason` | `if cfg.decision_snapshot_log` | 无 |
| 15 | cfg :258–272 三个新字段 | `decision_snapshot_log=False`（:262）、`decision_phase_band=(0.45,0.55)`（:268）、`late_gate_phase_start=0.60`（:272） | 默认关闭 | 无；字段插在 `residual_step_log`（:256）与 `curriculum_stage`（:275）之间，**改变 dataclass 位置参数顺序** ⇒ 已核查全仓 `DropServeEnvCfg` 调用点 0 处使用位置参数（AST 扫描） |

`collect_release_state_observability.py` / `analyze_release_state_observability.py` /
`test_decision_snapshot_interface.py` / `freeze_exp010_layer_d.py` 是新建文件，层 C 不存在，
因此不可能改变既有行为；其自身哈希进入层 D 记录，采样前由 `check_layer_d_binding()` 比对。

---

## 3. 50 维 observation 不变

- `drop_serve.py` 的 `_compute_observations` / obs 组装区段**未出现在 diff 中**（9 个 hunk 的行号
  区间为 9、71、265、511、1020、1164–1465、1491、1528、1797；观察构造代码在别处）。
- `RIGHT_ARM_OBS_DIM`、`observation_space` 行未被改动（diff 中 :511 hunk 的上下文显示
  `self.observation_space = ...` 原样保留）。
- 动态佐证：T3 逐窗口 `torch.equal(a["obs"], b["obs"])`；T2 另有
  `test_T2_observation_racket_frame_channels_are_unchanged` 直接锁定拍面速度通道与层 C 一致。
- 快照记录的值来自"同一步已经暴露给策略的状态"，属**记录**而非新输入；D2–D5（新增观测通道、
  修正 `obs[23:26]` 语义）已按批准项 4 推迟到 WP4，本合同未触碰。

---

## 4. 残余风险（如实登记，不含掩盖）

1. **构造期新增 raise**：`_init_decision_snapshot_io` 对 `opt.timestep != cfg.sim_dt` 无条件校验。
   这是有意选择（边界条件报错而非静默回退），代价是：若将来有人改了资产步长而没同步 `sim_dt`，
   环境在构造时就失败而不是带病运行。当前冻结配置下 `0.00025 == 0.00025`，通过。
2. **dataclass 字段插入位置**：见 #15 第 3 列。关键字构造不受影响；未来任何位置参数构造都会错位
   ⇒ 已在本文登记，属已知约束而非已消除的风险。
3. **`_update_decision_timing` 的 `num_envs` Python 循环**：旗标开启时每控制步多出 O(num_envs) 的
   `.item()` 同步。正式口径 `num_envs=1`，实测对墙钟影响可忽略；但若 WP4 用 `num_envs>1` 采样，
   这属性能问题（非正确性问题），且 T3 的位比较不覆盖多线程时序。
4. **一拍子步滞后被刻意保留**（§12.1 第 2 条）：快照与层 C 的 `obs` 同源同拍。修正它会让记录
   描述策略没见过的状态，因此不修。这是设计决定，必须在 WP4 建模时被理解，否则会把 site 速度
   当成"当前时刻真值"。
5. **未消除**：`tt_contact_est` 的语义偏差（D-4）。静态上它按附录 B 字面实现，不改变物理；
   但它作为特征进入 M4，若被误读为倒计时会误导解释 ⇒ 待用户裁定（合同 §12.2），S2a 之前定稿。

---

## 5. 已测 / 未测

**已测（全部 0 研究 episode）**
- 新套件 `scripts/mujoco_rl/test_decision_snapshot_interface.py`：**29 passed**（2026-11-19 重跑），
  且 `s1a_test_report.json` 重跑后与冻结记录**逐字段相同**（`diff` 无输出）。
- 既有相关回归 `pytest tests scripts/tests`：**283 passed + 7 subtests passed**（252 s）。
- 分析器 `--selftest`：合成世界上 10 个门槛全通过、落到 branch 4，11 条反向控制全部可失败；
  `s1b_selftest.json` 重跑逐字段相同。
- 层 D 绑定：`check_layer_d_binding()` 与 `freeze_exp010_layer_d.py` 的 footprint 校验均通过。

**未测**
- 真实策略动作（非零 `actions`）下"记录不改变物理"⇒ B 级 R-gate（合同 §6.2，15 ep @seed 64101，
  与 `20261118-1910_EXP-20261118-009_formal/seed64101/episodes.json` 前缀位比较）。
  零动作等价性**不能**替代它：非零动作会走不同的 gate/接触序列。
- `num_envs>1`、多线程/多进程下的记账槽隔离（T7 只覆盖 `num_envs=1` 的 reset 清零）。
- 任何 H1–H10 的实质判定（需 C 级采样）。
- PPO、MPC、真机：本合同完全不涉及，PPO 保持 `NO-GO`。

---

## 6. 复算命令

```bash
A=artifacts/drop_serve/release_state_observability/EXP-20261119-010/s1a_code_snapshot_pre
S=source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks
diff -u $A/drop_serve.py      $S/drop_serve.py       # 期望：9 hunks, +343 / -1
diff -u $A/drop_serve_cfg.py  $S/drop_serve_cfg.py   # 期望：1 hunk,  +16 / -0
python -m pytest scripts/mujoco_rl/test_decision_snapshot_interface.py -q
python -m pytest tests scripts/tests -q
python scripts/mujoco_rl/analyze_release_state_observability.py --selftest > /dev/null
python - <<'PY'
import sys; sys.path.insert(0, "scripts/mujoco_rl")
from collect_release_state_observability import check_layer_d_binding
print("layer D bound:", sorted(check_layer_d_binding()["post_change_sha256"]))
PY
```

本文只新增一个文档文件，不改动代码，因此不改变 `hash_layer_d.json` 里的任何条目；
合同文本与状态页哈希已由 `hash_layer_d.json`（`contract_sha256`、
`d3_status_page_patch.status_page_sha256_after_patch`）冻结。
