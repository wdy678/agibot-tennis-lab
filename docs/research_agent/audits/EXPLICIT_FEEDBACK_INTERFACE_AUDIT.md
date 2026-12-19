# WP1：显式释放状态反馈的观测 / 时序接口审计

```yaml
audit_id: WP1-20261119-EXPLICIT-FEEDBACK-INTERFACE
plan_id: ROADMAP-20261118-EXPLICIT-FEEDBACK-MPC
work_package: WP1 观测、决策时刻和控制延迟审计
baseline_id: physical-grasp-v1-exp006-r4（op 点 = EXP-006 静态候选，见 §8）
status: Complete
created: 2026-11-19
git_available: false
author: 接口审计 Agent（只读）
conclusion: >
  PARTIAL。接口已经足够"定义并在全部完整 episode 上唯一确定一个决策时刻"（§4），
  且 obs[20:23]/obs[31]/obs[47:50] 在决策时刻无未来信息（Verified）；
  但不足以直接支撑显式 MPC：obs[23:26] 不是相对速度、拍面速度/角速度未进观测、
  观测内没有绝对球/拍位置、没有 release 状态、没有 time-to-contact、
  且不存在任何决策时刻快照字段（§2 缺口表）。补齐需要 6 项环境改动，
  全部标注"需另立合同/用户批准，本审计不实施"（§7）。
```

## 0. 静态审计基准（代码状态指纹）

本文件所有结论以下列 SHA256 对应的代码/资源为基准。**本审计 0 新 episode**：未构造 `MjData`、未调用
`mj_step`/`mj_forward`、未修改任何源码；只允许 (a) 读码、(b) 只读已有归档 json、
(c) `MjModel.from_xml_path` 编译期查询（只读模型常量，不推进物理）。

| 文件 | SHA256 | 角色 | 来源 |
|---|---|---|---|
| `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py` | `3b0a1b9697250087272d332ffb44ab5239c905e038753cf0f4f681dc193a9180` | 环境（**禁止编辑**） | 本审计 `sha256sum` |
| `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py` | `eb24371a6c62a016c9303cee30245791d1ce90114d90e7b60a1a51964f0be726` | 配置（**禁止编辑**） | 本审计 `sha256sum` |
| `deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml` | `580d6cb4b4626a2d4bcda6e00f676050e78ba3159673daf9e99e49ed2c1a23e3` | 场景 | 本审计 + R1 manifest 一致 |
| `deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_body.xml` | `4bedbedaed21d5528b05d3672e360862acd4aedeb641160500e60a4ac5340282` | include：site/geom/sensor/actuator | 本审计 |
| `deploy/src/models/bin/cfg/model_omnihand/pingpong_ball_toss.xml` | `9bee340d42eedec6dfebce8d51957c9e0f0e37b2221dd604ae0c34ce46c1e099` | include：自由球 | 本审计 |
| `artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json` | `17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246` | 冻结 reference（cfg 快照的时钟来源） | 本审计 + R1 manifest 一致 |
| `scripts/mujoco_rl/center_residual_baseline.py` | `5f86d500c365c3da031974d8d77dd807b0b87afbb98bb81f0f41b78b92adc948` | 冻结 op 点（`build_center_cfg`） | 本审计 + R1 manifest 一致 |
| `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py` | `3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47` | VecEnv / 周期 / reset | 本审计 + R1 manifest 一致 |
| `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py` | `5652917653682ef0ad04b54022977bf9893253372ae4d024e356cba30bdd4018` | 关节顺序 | 本审计 + R1 manifest 一致 |
| `source/agibot_tennis_lab/agibot_tennis_lab/serve_metrics.py` | `70f3a53d4347474094eb91f6dcd275155410b1bff0190d2942dbeba20c101de2` | 台面/球网几何常量 | 本审计 |

日志/归档证据（只读，未新增）：

* `artifacts/drop_serve/ppo_center/paired_sensitivity/20261118-2307_EXP-20261118-009-R1_formal/seed64101/{episodes.json,manifest.json}`
  —— 400 episode，`drop_serve.py = 3b0a1b969725…`（**与本审计基准相同**），cfg/scene/reference/baseline 脚本 hash 亦相同。
* `artifacts/drop_serve/ppo_center/timing_authority/20261118-1655_EXP-20261118-008_confirmation_seed64003/seed64003/{episodes.json,manifest.json}`
  —— 160 episode，`drop_serve.py = d190ccedf9b6…`（**已退役，早于本基准**）。
* `artifacts/drop_serve/ppo_center/preflight/baseline_snapshot/{wp0_trace.json,interface_schema.json}`
  —— WP0 于 2026-11-18 采集的 6 episode 逐步 trace（本报告只引用其数值，不重跑）。

`git_available: false`（`/data/wdy/Projects/agibot_tennis_lab` 不是 git worktree），因此改动追踪只能靠上表 hash。

---

## 1. 结论：接口是否已足够 / 缺什么

### 1.1 对 §5.1 唯一问题的直接回答

**在当前 50 Hz、physical-grasp、零 residual 的 op 点上，"离手后、首次拍球前"的决策时刻可以被严格定义、
并且已经在 400/400 条真实 episode 上唯一定义出来（§4）；但当前 50 维观测本身不足以驱动显式反馈控制器。**

已足够（`Verified`）：

1. 观测时序自洽：`obs[31]` 携带的 phase 与 `step()` 里门控所消费的 phase 是同一个数
   （`drop_serve.py:1059-1063` 的注释与 `:1152`、`:1072` 的实现一致），因此"用哪一步做决策"这件事不存在隐式未来信息。
2. 门控即决策谓词：`obs[49]`（`_residual_gate`，`:1547`）就是"已确认离手且尚未接触"的等价谓词，
   在 `residual_gating=True` 时可直接用作 MPC 的 fire 条件。
3. 事件时间可从日志重构：`release_time` 绝对时间 + `residual_authorized_steps[*].phase` 足以还原
   决策步、接触步与二者间隔（本审计已用 R1 的 400 条 episode 完成，§4.3）。
4. 零延迟下发：动作在观测之后**同一时刻**写入 `d.ctrl` 并保持整个 20 ms 周期（ZOH，`:1180-1181`），
   不存在额外的"观测→动作"排队周期（§3.6）。

不足（缺什么，全部 `Verified`，见 §2 逐条）：

| # | 缺口 | 影响 |
|---|---|---|
| G1 | `obs[23:26]` 只是把球的**世界**速度旋到拍面系，未减拍面速度（`:1507-1508`） | 名义"相对速度"实为"旋转后的绝对速度"；授权窗内二者范数差实测最大 **0.827 m/s**（wp0_trace） |
| G2 | 拍面线速度/角速度完全不在观测里，尽管 sensor 已存在（`right_racket_framelinvel` adr **108**、`frameangvel` adr **111**） | MPC 无法构造接触相对速度/反射律 |
| G3 | 观测里没有球的**绝对**位置/速度、没有拍面位置、没有 release position/velocity（只有 `obs[48]` 的标量速率） | WP2 §6.4 要求的"决策快照 + release 状态"无法从 obs 单独复原 |
| G4 | 没有 time-to-contact / 距离-剩余时间通道；`obs[31]` 是开环时钟，不是几何量 | 不能把"还剩几个周期"作为约束写进控制器 |
| G5 | **不存在任何决策时刻快照字段**；`extras` 里所有球末态都是接触后写入（§6） | 直接照抄 extras 作训练标签 = 未来信息泄漏 |
| G6 | 拍面法向 `obs[26:29]` 是 site **+Y** 轴，冻结 reference 把它配到 ≈ `(-0.447, 0.06, -0.894)`（世界系，**指向下方**），而球从上方落下 | 符号约定未在任何地方文档化；MPC 若把它当"朝向球的法向"会用反号 |

### 1.2 一句话判读

`Verified`：**WP2 不需要新的物理接口就能开始可观测性实验**，但必须 (a) 增加一个"只写一次、在接触前"的
决策快照记录点（§7.4 D1），(b) 把拍面速度并入相对速度或新增通道（§7.4 D2），
(c) 冻结 §4.2 的候选 C1 并与 late gate 起点显式分离。这三件事都动 `drop_serve.py`，
**需另立合同/用户批准，本审计不实施**。

---

## 2. §5.2 十项必查实现：逐条答案

> 注：路线图 §5.2 写的 `drop_serve.py::_get_observation()` **不存在**；实际函数是
> `_compute_obs_single()`（`drop_serve.py:1471`），由 `_compute_observations()`（`:1466`）在
> `base_env.py:208` / `drop_serve.py:1455` 每个 policy step 末尾调用一次。以下按 §5.2 的十条顺序作答。

### 2.1 ① observation layout：每维语义 / 坐标系 / 更新时刻；实际维度是否 50D

**答：实际维度 50，与状态页一致（`Verified`）。**

* `RIGHT_ARM_OBS_DIM = 50`（`drop_serve_cfg.py:84`）；`o = np.zeros(RIGHT_ARM_OBS_DIM, …)`（`:1478`）；
  `self._obs_buf = torch.zeros(num_envs, RIGHT_ARM_OBS_DIM, …)`（`:317-318`）；
  `observation_space.shape = (50,)`（`:485`）；`num_actions = 7`（`:316`）。
  `adapters.OBS_DIM = 77`（`adapters.py:82`）是基类（站立平衡）维度，**被 drop_serve 全程覆盖，不参与本任务**。
* 张量字典键固定为 `"policy"`：`TensorDict({"policy": self._obs_buf.clone()}, …)`（`drop_serve.py:1457`、`base_env.py:210/264`）。
* 更新时刻：每个 20 ms 控制周期一次，且是在该周期 **80 个子步物理推进之后**（`step()` 尾部 `:1455`），
  所以观测描述的是"周期 n 结束时"的状态；对刚 done 的 env，`:1452-1453` 已先 `reset_idx`，
  返回的 obs 属于**下一条 episode**（§2.8 反例 (b)）。
* 无归一化、无裁剪：`o` 直接写入 `_obs_buf`，量级跨约 4 个数量级（`obs[3:6]≈9.81` vs `obs[47:50]∈{0,1}`）。

| idx | 语义（代码实际行为） | 单位 | 坐标系 | 写入处 | 更新时刻 |
|---|---|---|---|---|---|
| 0:3 | pelvis 角速度（`pelvis_gyro` sensor） | rad/s | body | `:1487` | 每周期末（下同） |
| 3:6 | 投影重力 `R(q_root)ᵀ[0,0,-9.81]` | m/s² | body | `:1489` | |
| 6:13 | 右臂 7 关节位置 − default | rad | 关节序（§2.5） | `:1493-1494` | |
| 13:20 | 右臂 7 关节速度 **×0.1**（硬编码） | rad/s（缩放） | 同上 | `:1497-1498` | |
| 20:23 | 球相对拍面位置，旋到 site 系 | m | **racket site** | `:1502-1504` | |
| 23:26 | **球的世界速度**旋到 site 系（未减拍面速度） | m/s | racket site | `:1507-1508` | |
| 26:29 | `site_xmat[:,1]` = site +Y 轴 | 无量纲单位向量 | **world** | `:1512`（来源 `:1347`） | |
| 29:31 | `target_xy − [NET_X, 0]` | m | world XY，原点=球网平面/台面中心 | `:1516` | |
| 31 | strike phase（§2.4） | 无量纲 [0,1] | 开环时钟 | `:1520`（来源 `:1349-1357`） | |
| 32:39 | `_last_action`：**门控之后**的 7D 残差 | 归一化残差 | 策略 | `:1524`（写入 `:1155`） | |
| 39:47 | 足底接触 2 力(/1000) + 4 CoP + 2 flag | 混合 | body/world | `:1528-1535` | |
| 47 | 球仍在左手（`_hand_contact_count>0`） | flag | — | `:1542` | |
| 48 | 实测离手速率 ‖v‖（确认前恒 0） | m/s | world（范数） | `:1543-1546` | |
| 49 | residual 权限门 `_residual_gate(i)` | flag | — | `:1547` | |

引文（关键两行，`drop_serve.py:1507-1508`）：

```python
        ball_rel_vel = self._ball_vel[i].cpu().numpy()
        o[idx:idx+3] = racket_mat.T @ ball_rel_vel
```

`Verified`：`_ball_vel` 来自 `d.qvel[ball_dof_adr:+3]`（`:1342`），是**世界系绝对速度**；全程没有
`- racket_vel` 项。WP0 trace 的逐维范数核对：`obs_norm_mps` 与 `ball_speed_mps` 在 39 个授权窗采样上
逐位相同（例：1.0050571072 vs 1.0050571277），而与真实相对速度最大差 **0.8268 m/s**，
窗内拍面 site 速度最大 **0.9736 m/s**。

### 2.2 ② 球 vs 球拍三维位置/速度：哪两个坐标系、是否球拍体坐标系、法向来自哪个 site/geom、是否含拍面速度补偿

**答：`Verified`。**

* 两个坐标系：球 = 世界系自由刚体平动（`d.qpos[bq:bq+3]`，`toss_ball_free`，`jnt_qposadr=54`；`pingpong_ball_toss.xml:33-35`）；
  拍 = **`right_racket` site 的刚体（body）坐标系**（`a3_omnihand_body.xml:301`，
  `pos="0.21021 0.032078 0.032036"`，位于 `right_wrist_yaw_Link`，**无 `quat`/`sitequat`** ⇒ site 轴与该 body 轴完全重合）。
  旋转用 `racket_mat = d.site_xmat[site_id].reshape(3,3)`（`:1503`），列向量即 site 轴在世界系的方向。
* 法向来源：`_racket_normal = site_xmat[:, 1]`（`:1347`，注释"Racket normal is Y-axis of site site frame"），
  即 **site +Y 轴**，**不是**来自 geom：碰撞/接触判定用的是另一对象 `right_racket_collision`
  （mesh `collision_right_racket_face`，body 局部 `pos="0.206194 0.025474 0.028020"`，`body.xml:301`；
  注册于 `drop_serve.py:282-284`）。site 与接触 geom 中心在 body 系内相差 (4.0, 6.6, 4.0) mm，
  且 **site 不是 geom 的法向参考点** —— 若 MPC 用 obs[20:23] 当作"到拍面中心的向量"，会带 6.6 mm 系统偏置。
* 法向朝向：冻结 reference 的 `parameters.normal_y=0.06, normal_z=-0.92`，生成器用的期望法向是
  `np.array([-0.447, desired_normal_y, -0.894])`（`scripts/assets/sweep_p1a_normal.py:152`），
  且 `hit_normal_error_deg = 1.65e-4`（reference JSON `generator_validation`）⇒ 在 `q_hit` 处
  `obs[26:29] ≈ (-0.447, 0.06, -0.894)`，**以 −Z 为主，即指向下方**。球从上方落下，故
  obs[26:29] 是"背向球"的一侧（`Inferred`：需要一次 FK 才能几何确认，本审计受 0 仿真约束未做）。
  ⇒ 反射律要用 `-obs[26:29]`，符号约定必须由合同冻结（§8 F14）。
* 拍面速度补偿：**没有**（见 §2.1）。模型里已有 `right_racket_framelinvel`（sensor adr **108**，dim 3）与
  `right_racket_frameangvel`（adr **111**）—— 由 `MjModel` 编译期查询确认存在 ——
  但 `drop_serve.py` 只读过 `pelvis_gyro` 一个 sensor（唯一的 `sensordata[` 出现在 `:1487`）。
* 机身速度不需要补偿：`pelvis_link` 被 `drop_serve_base_weld` 焊死在世界（scene XML `:26-28`），
  所以拍面速度全部来自臂关节运动（site 线速度已包含腰/肩运动的合成）。

### 2.3 ③ release 确认逻辑、`_release_times`、持续接触丢失、确认延迟（以控制步计）、相关字段在确认前/后的行为

**答：`Verified`。确认延迟恰好 = 1 个控制周期（80 子步 = 20 ms）。**

状态机在**每个子步**运行（`:1200-1201`，位于 `for _ in range(self.cfg.decimation)` 内部）：

```python
        if np.isnan(self._hand_contact_free_since[env_id]):
            self._hand_contact_free_since[env_id] = d.time
            self._release_candidate_positions[env_id] = d.qpos[...]
            self._release_candidate_velocities[env_id] = d.qvel[...]
            return
```
（`drop_serve.py:743-751`；接触计数 `_count_ball_hand_contacts` `:700-712`，判据 `contact.dist <= 0.0` 且球 geom × 任一左手 geom）

* 触发前提：手指张开指令已开始（`opening_started`，`:735`，`finger_open_start_s = HOLD_TIME_S = 0.10` s，`cfg:142`）
  且历史上出现过手-球接触（`_had_hand_contact`，`:739`）。
* 持续丢失条件：`:753-755` `contact_free_s = d.time - since >= release_contact_free_s`，`release_contact_free_s = 0.020`（`cfg:143`）。
  因 `0.020 / 0.00025 = 80` 为整数，确认点必然落在"gap 起点之后恰好 80 个子步"，即**下一个控制周期的同一子步位置** ⇒
  **确认延迟 = 1 个 policy step = 20 ms**（不是"约"，是整数关系，`Verified`）。
* 事件时间回溯：`_release_times[i] = _hand_contact_free_since[i]`（`:757-758`）—— 记的是 **gap 起点**，不是确认时刻；
  同时把 gap 起点的候选位置/速度升格为 `_release_positions/_release_velocities`（`:759-760`）。
* 确认瞬间的副作用（`:761-764`）：`_ball_released=True` → `_apply_release_velocity_override` → `_apply_release_speed_feedforward` →
  `_apply_swing_speed_feedforward`。后两者读的是 **确认瞬间** 的 `d.qvel`（`:779-780`、`:798-799`），
  而 `obs[48]`/extras 用的是 **gap 起点候选** —— 二者相差整整一个控制周期的重力加速（Δv_z ≈ −9.81×0.02 ≈ −0.196 m/s）。
  这是字段语义冲突，见 §9 C5。
* 窗内重定向：若确认发生在某个周期的中途，`:1205-1217` 会立刻用 `_effective_release_time` 重算 `q_ref` 并写 `d.ctrl`，
  但写的是 `q_ref_now + actions[i]*scale`，而该 `actions[i]` 是本周期开头**门控后**的值（门在周期开头是关的 ⇒ 恒 0）。
  所以这条重定向路径**不会**下发任何非零残差（`Verified` by `:1144` 先于 `:1205`），WP0 schema 亦如此记载。
* 确认前/后的字段行为：

| 字段 | 确认前 | 确认后（同一 episode 内） |
|---|---|---|
| `_release_times[i]` | `np.inf`（`physical_grasp=True` 时，`:947-949`） | gap 起点绝对时间 |
| `_effective_release_time` | `inf + 0.0 = inf`（`:803-805`） | 实际值 |
| `obs[31]` phase | 恒 **0.0**（`t_rel = t − inf < 0` → `:1352-1353`） | `t_rel/t_post` ∈ (0,1] |
| `q_ref(t)` | `t_rel<0` → 返回 `q_pre`（`:593-604`） | 相位插值 |
| `obs[47]` | 1（有接触）；**gap 期间即已变 0**（每周期末重算） | 0（若有再接触会重新置 1 并永久关闭门？不会：见下） |
| `obs[48]` | 恒 0（`:1543-1546`） | ‖候选离手速度‖ |
| `obs[49]` | 0 | 1，直到首次拍球接触 |
| extras `release_*` | `None`/`NaN`（`:1426-1431`） | 有限值 |

* 再接触不会重开时钟：`contact_count>0` 分支（`:726-733`）在 `_ball_released` 已为真时只累加
  `_post_release_hand_contacts`，**不回滚** `_release_times`；门也不看左手接触，只看 `_ball_released & ~_racket_contact`（`:1067`）。

### 2.4 ④ `_effective_release_time()`、参考相位推进、相位归一化定义（0.0/1.0 的含义）→ "phase=0.45–0.55" 是离手后多少秒

```python
    def _effective_release_time(self, env_id: int) -> float:
        """Measured release time plus the (default-zero) feedforward phase shift."""
        return self._release_times[env_id] + self._release_speed_ff_offsets[env_id]
```
（`drop_serve.py:803-805`）

* 时钟起点 = **实测离手时间**（回溯到 gap 起点）+ `release_speed_ff_gain*(|v|−nominal)` 秒。
  默认与冻结 op 点 `release_speed_ff_gain = 0.0`（`cfg:162`、`center_residual_baseline.py:47/124`）⇒ 偏移恒 0，
  phase 就是纯实测离手时钟。**若合同改成非 0，`obs[31]` 的物理含义随之改变**（§8 F8）。
* 参考轨迹推进：`_compute_q_ref(t, release_time, env_id)`（`:573-…`）以 `t_rel = t − release_time` 分段
  `q_pre → (t_hit) q_hit → (t_post) q_post`；`swing_speed_ff_gain≠0` 时只**拉伸 pre→hit 段**并保持终点仍在 `t_hit`
  （`:605-618`），`tau>1` 时还会向**负 t_rel**（接触前、离手前）反向伸展（`:593-604`）——
  即"相位"与"参考形状"在 FF 开启时是两件事。
* 相位归一化定义（`:1349-1357`）：

```python
            t_rel = d.time - self._effective_release_time(i)
            _, _, _, _, t_post = self._reference_for_env(i)
            if t_rel < 0:      self._phase_buf[i] = 0.0
            elif t_rel < t_post: self._phase_buf[i] = t_rel / t_post
            else:              self._phase_buf[i] = 1.0
```

  **phase = 0.0 ⇔ 尚未确认离手（或 FF 使 t_rel<0）；phase = 1.0 ⇔ 离手后 `t_post` 秒 = 随挥结束，
  不是接触时刻！** 冻结 reference：`t_hit = 0.11 s`、`t_post = 0.17 s` ⇒ 标称接触在 **phase = 0.11/0.17 = 0.647**，
  而实测接触步起始相位是 0.710–0.837（§4.3）。
* 换算（`t_post = 0.17`）：**phase 0.45 → 离手后 0.0765 s；phase 0.55 → 0.0935 s**；
  相位步长 = 控制周期/`t_post` = `0.020/0.17 = 0.117647`。
* 冲突：`cfg:77` 注释写 "strike phase (0-1, **time until** expected contact)"（方向反了，实际是"since release"）；
  `_compute_q_ref` docstring `:583` 写 "t_hit=0.14s … t_post=0.20s"（与冻结 reference 的 0.11/0.17 不符）。见 §9 C2/C3。

### 2.5 ⑤ 残差门控：`residual_phase_window`、关节索引→名称映射、接触后关门条件与延迟、窗外是否严格 0、commanded vs delivered

```python
        if not self.drop_serve_cfg.residual_gating:
            return True
        if not bool(self._ball_released[env_id]) or bool(self._racket_contact[env_id]):
            return False
        window = self.drop_serve_cfg.residual_phase_window
        if window is None:
            return True
        phase = float(self._phase_buf[env_id])
        return bool(window[0] <= phase < window[1])
```
（`drop_serve.py:1065-1073`；`cfg:252` 默认 `None`；窗口是**左闭右开**）

* 消费点：`step()` 开头对整批 env 求值并**乘以动作**（`:1139-1149`）：

```python
            actions = actions * gate_open.to(actions.dtype).unsqueeze(1)
```
  ⇒ **窗外 commanded 残差严格为 0.0**（不是"接近 0"，不是死区裁剪），与 EXP-008 的泄漏判据定义一致
  （`:1082-1084`："that per-step commanded value is the only leak criterion"）。
* 关节索引→名称（`adapters.py:22-26`，即 `obs[6:13]/obs[13:20]/obs[32:39]/残差 7 维` 的共同顺序）：

| idx | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 关节 | shoulder_pitch | shoulder_roll | shoulder_yaw | elbow | wrist_roll | wrist_pitch | wrist_yaw |
| kp/kv（编译期读模型） | 1000/50 | 1000/50 | 800/40 | 800/40 | 500/25 | 500/25 | 500/25 |

  执行器为 `position` 类型、`dyntype=0`（无执行器内部滤波/延迟），actuator id 由
  `resolve_actuator_indices` 解析（`:328`），写 ctrl 在 `:1180-1181`。
* **残差没有逐关节尺度**：`right_arm_action_scales`（`cfg:200-210`，0.20/0.15 rad/unit）**只在绝对控制分支**
  使用（`:1171`）；残差分支是统一的 `q_ref + action*residual_scale`（`:1168`）。
  在冻结 op 点 `residual_scale = 0.015`（`center_residual_baseline.py:59/103`）、`clip_residual = 1.0`（`:60/104`）
  ⇒ 每维上限 0.015 rad、‖·‖ 上限 √7×0.015 = 0.0397 rad。
  注意 `cfg:238-239` 的 dataclass 默认是 **0.08 / 3.0**（5.3× 权限），任何绕过 `build_center_cfg` 的新工具都会静默放大（§9 C7）。
* 接触后关门：`_racket_contact` 在子步循环内被置位（`:1221-1230`，判据 `contact.dist<=0` 且
  `{toss_ball} × {right_racket_collision}` 几何对；手柄 geom 不算），于是
  **关门延迟 = 当前周期的剩余部分**：本周期仍按"周期开头门开"下发了残差，
  置位后立即把该周期剩余子步的 ctrl 退回**本周期开头**的 `clamp(q_ref)`（`:1235-1250`）：

```python
                                post_contact_targets = torch.maximum(
                                    torch.minimum(
                                        q_ref, self._right_arm_target_limits[:, 1]
                                    ),
                                    self._right_arm_target_limits[:, 0],
                                )
```
  下一个周期开头 `_residual_gate` 因 `_racket_contact=True` 返回 False ⇒ 残差恒 0，臂纯跟 reference。
* commanded vs delivered：`_record_residual_step`（`:1075-1126`）在**物理推进之后**（`:1359-1363`）记录
  `residual_cmd_rad = gated_action * residual_scale`（commanded，泄漏判据用这个）
  与 `ctrl_minus_current_clamped_reference_max_abs_rad`（delivered 与"当前步 clamped reference"之差，
  **明确声明不是泄漏指标**，`:1086-1092`；EXP-008 在两条零残差条件上实测 0.101704 / 0.111258 rad）。
  另注意：`obs[32:39]` 记录的是 `self._last_action = actions`（门控**之后**，`:1155` → `:1524`），
  所以策略**无法从观测里读回自己被丢弃的原始指令**（对 MPC 的回退/置信度逻辑有影响）。

### 2.6 ⑥ 50 Hz 控制周期、`timestep`、每控制步子步数 → "一个控制周期 = 多少仿真步 = 多少秒"；观测→动作延迟

* `decimation = 80`（`cfg:131`）、`sim_dt = 0.00025`（`cfg:130`）；场景 `<option timestep="0.00025" />`（scene XML `:13`）。
  被 include 的 `a3_omnihand_body.xml:400` 自己声明 `timestep="0.001"`，但 scene 的 `<option>` 在后 ⇒
  **编译期实测 `m.opt.timestep = 0.00025`**（`MjModel` 只读编译，未构造 `MjData`）。
* **一个控制周期 = 80 个 MuJoCo 子步 = 80 × 0.25 ms = 20 ms = 50 Hz**（循环在 `:1185`）。
  一个 episode 上限 = `max_episode_length = int(episode_length_s/(sim_dt*decimation)) = int(3.25/0.02) = 162` 步
  （`base_env.py:75-77`；`EPISODE_LENGTH_S = 0.10+0.65+0.50+2.00 = 3.25`，`cfg:57-61`）。
  实测 episode 100–110 步（首次远侧弹跳→`serve_state==4` 终止，`interface_schema.json`）。
* 观测→动作延迟：`0` 个额外周期。观测在周期 n 末写入 `_obs_buf`（`:1455`），策略在**同一物理时刻**得到它，
  其动作在周期 n+1 开头写 `d.ctrl` 并 ZOH 保持 80 子步（`:1180-1181`、`:1185`）。
  `cfg.sim_dt` **不会**被写回 `model.opt.timestep`（全仓无 `opt.timestep =` 赋值，除 `scripts/assets/*` 的只读使用），
  二者仅靠"数值相同"保持一致 ⇒ 若有人改 cfg 不改 XML，`_dt`/`max_episode_length`/phase 换算全部静默失真（`Verified`）。
* 真正的"动作→拍面位姿改变"延迟不是控制周期，而是 PD 跟踪滞后：`dyntype=0` 的位置执行器 + kp/kv 见 §2.5
  ⇒ 肩关节二阶响应（`Inferred`：ω≈√(kp/J)，ζ≈kv/(2√(kp·J))，J 未在本次静态审计中求解）。
  这条只能由 WP3 的阶跃辨识给出实测值（§10 未测 U3）。

### 2.7 ⑦ 观测里 target 的坐标原点

```python
        # Target position relative to table center (NET_X is table center X, 0.0 is center Y)
        o[idx:idx+2] = self._target_xy[i].cpu().numpy() - np.array([NET_X, 0.0])
```
（`drop_serve.py:1515-1516`）

* 原点 = **(x = `NET_X` = `NET_CENTER_X` = `TABLE_NEAR_EDGE_X + TABLE_LENGTH/2` = 0.60 + 1.37 = **1.97 m**，y = 0)**，
  即**球网所在平面与台面中心线的交点**（`serve_metrics.py:40-45`）；x 正向为朝向对手侧，y 为侧向。
* 冻结中心目标 `TARGET_XY = (2.47, 0.00)`（`center_residual_baseline.py:48/109`；R1 归档 `target_xy=[2.47, 0.0]`）
  ⇒ **`obs[29:31]` 恒为 (0.50, 0.00)**（本任务下是常量，不含 episode 信息）。
* 没有 z 目标；`target_idx` 不进观测。`WP0 interface_schema.json` 记的 `value_at_center_target: [0.73, 0.0]`
  与本审计按同一公式算出的 (0.50, 0.00) 不符 ⇒ 原样列为冲突 §9 C8（代码公式无歧义，正确值是 0.50）。

### 2.8 ⑧ episode extras 字段、能否记录决策时刻快照而不含接触后信息；并用代码证明 `prestrike_ball_pos/vel` 是在接触瞬间写入

**`prestrike_*` 是接触瞬间（更准确说是"首个接触流形出现后的那一次 `mj_step` 之后"）写入 —— `Verified`（证明完毕，反证不成立）。**

```python
                            self._racket_contact[i] = True
                            self._prestrike_ball_pos[i] = d.qpos[ball_qpos:ball_qpos + 3].copy()
                            self._prestrike_ball_vel[i] = d.qvel[
                                self._ball_dof_adr:self._ball_dof_adr + 3
                            ].copy()
```
（`drop_serve.py:1230-1234`，位于 `:1197 mujoco.mj_step(...)` **之后**、`:1221 if self._ball_released[i] and not self._racket_contact[i]` 的子步扫描之内）

三点必须写清：

1. 它只在 `contact.dist <= 0` 且球×拍面 geom 出现的那个**子步**被写一次（`break` 在 `:1251`，且外层有
   `not self._racket_contact[i]` 保护），因此**必然晚于决策**：决策所在周期至少还要再走 1 个完整周期才可能出现该流形（§4）。
2. 由于写点在 `mj_step` 之后，`prestrike_ball_vel` 已经不是"碰撞前速度"，而是**含第一个接触子步冲量之后的速度**。
   用 R1 归档自证：`release_velocity_z ≈ −0.26 m/s`、`Δz = release_position_z − prestrike_ball_pos_z` 反解自由落体
   ⇒ 真实触前 v_z ≈ −1.69 m/s，而记录的 `prestrike_ball_vel_z` 中位 −1.48 m/s（`solref="0.004 0.07"` 软接触，
   冲量跨多子步）。⇒ 字段名与内容不符（§9 C6），它既"晚"又"脏"。
3. 该字段同时被 `_record_residual_step` 之外的 reward 分支读取（`:1572` 起），所以不能靠"只在日志里出现"来免责。

**能否记录一个不含接触后信息的决策快照？答：能，但当前不存在这样的字段，且现有两个候选写点都会漏。**

* 唯一无泄漏的写入位置必须在**同一 `step()` 内、`_racket_contact` 置位之前**，即在
  `:1152`（`phase_at_action = self._phase_buf.clone()`）附近、`for _ in range(decimation)` 之前，
  且谓词用"本周期开头 `gate_open=True` 且 `window[0] <= phase_at_action < 决策相位+ε`"。
* 反例（必须避免）：
  (a) 在 `_record_residual_step`（`:1359` 调用，物理之后）里抓 `d.qpos/qvel` ⇒ 若本周期内已发生接触，
  抓到的是**接触后**状态；
  (b) 在 `:1455` 或 `reset_idx`（`:1452-1453`）之后抓 ⇒ 已结束的 episode 的 `data` 已被下一条 episode 覆盖，
  抓到的是新 episode 的初始位姿；
  (c) 直接从 `extras` 派生 ⇒ `extras` 里除 `release_*` 外全部是末态量（下表）。

`extras["episodes"][k]` 全字段清单（`:1409-1446`）与是否接触后：

| 字段 | 行 | 写入时刻 | 接触后？ |
|---|---|---|---|
| `contact` `near_side_bounce` `net_cross` `far_side_bounce` `net_contact` `landed` `legal_serve` `success` `serve_state` | 1410-1417 | 事件置位（首次接触起） | **是** |
| `failure_reason` | 1418 | 1284/1316/1320/1691-1700 | **是** |
| `landing_xy` `landing_error` | 1419-1420 | 末次远侧弹跳（`:1308-1310`） | **是** |
| `target_xy` `target_idx` `physical_grasp` | 1421-1424 | reset 时采样 | 否 |
| `hand_contact_count` | 1425 | 末子步左手接触数 | 是（含末段） |
| `release_time` `release_position` `release_velocity` | 1426-1431 | 确认时回溯写入 | **否（合法输入）** |
| `post_release_hand_contacts` | 1434 | 接触后仍可能累加 | **是** |
| `prestrike_ball_pos` `prestrike_ball_vel` | 1432-1433 | **首接触子步后** | **是（§2.8 证明）** |
| `residual_authorized_steps` | 1436-1439 | 每周期末（仅 `residual_step_log=True`） | 本周期内可能含接触（见 §2.5） |
| `residual_cmd_outside_authorized_max_rad` | 1440-1442 | 周期末累积 | 否（动作侧） |
| `residual_ctrl_minus_reference_outside_authorized_max_rad` | 1444-1446 | 周期末累积 | 否（动作侧，非泄漏判据） |
| `extras["log"]`（批统计 `episode_stats`） | 1374-1404 | 周期末 | **是（含 `legal_serve_rate` 等结果量）** |

### 2.9 ⑨ 多 env / 多进程安全、按 env id 隔离、reset 清零了什么、跨 episode/跨 env 数据通路

* 通路：评测/训练一律用 `ThreadedVecEnv`（`base_env.py:314-437`），**每线程一个 `num_envs=1` 的独立 env 实例**
  （`:341-345`：`copy.deepcopy(cfg)` 后 `num_envs = 1`），每实例自带 `MjModel` + `MjData`（`:71`）
  ⇒ **物理状态天然按 env 隔离，不存在共享 `MjData`**；`step` 用 `threading.Thread` 并行 + `join`（`:366-370`），
  聚合在 `:374-385`（`episodes` 逐 env 收集，`_obs_buf` 按线程顺序 `torch.cat`，`:354-356`）。
* 单实例多 env（`num_envs>1` 直接构造 `DropServeEnv`）时，所有 episode 状态都是 `cfg.num_envs` 长度的
  按 id 索引数组（`:138-158`、`:203`、`:209`、`:317-326`）⇒ 隔离成立。
* **跨 env 唯一共享的可变量 = 全局 `numpy` RNG**：`base_env.py:169`（`d.qvel[:] = np.random.uniform(...)`）、
  `drop_serve.py:921-924`、`:929-942`、`:1030`、`:1036` 全部直接用模块级 `np.random.*`，
  而 seeding 只在进程级 `np.random.seed(seed)`（`center_residual_baseline.py:148`）。
  多线程并发消耗同一 RNG ⇒ **只有 `num_envs=1` 才有位级可复现性**（与 EXP-009-R1 的实测一致，
  也与 `interface_schema.json:pairing.caveat` 一致）。等级：`Verified`（代码）+ `Inferred`（竞争后果）。
* `reset_idx`（`base_env.py:176-181`）清 `episode_length_buf`、`_last_action`，随后 `_compute_observations()`。
  `_reset_single`（`drop_serve.py:849-1014`）**清/重设**：
  `mj_resetDataKeyframe`（`:149`，连带 `d.time → 0`；R1 归档 `release_time ∈ [0.8600, 0.9805]` 全部是 episode 内绝对时间，印证）；
  `_finger_open_start_times`（`:944-946`）、`_release_times → inf`（`:947-949`）、
  `_release_speed_ff_offsets → 0`（`:950`）、`_swing_time_scale → 1.0`（`:951`）、
  `_release_positions/velocities/candidates/_hand_contact_free_since → NaN`（`:952-956`）、
  `_prestrike_ball_pos/vel → NaN`（`:957-958`）、`_post_release_hand_contacts → 0`（`:959`）、
  事件位与统计（`:964-985`）、`_phase_buf → 0.0`（`:986`）、`_prev_residual_action → 0`（`:987`）、
  残差日志（`:988-991`，**仅当 `residual_step_log=True`**）、`_ball_pos/_ball_vel/_racket_pos/_racket_normal` 重填（`:1000-1009`）、
  `_target_xy/_target_idx`（`_sample_target` `:1039-1041`）、`_cached_ref_params`（`:1044-1048`）。
  **不在 reset 清零**：`_residual_gate_applied`（`:331` 初始化、`:1149` 每步覆盖 ⇒ 步与步之间会残留上一步的
  门位，若外部在 `step()` 之外读它会拿到陈旧值）；`self.data[i].ctrl` 之外的历史 `d.qpos` 由 keyframe 覆盖。
* 跨 episode 数据路径：`extras["episodes"]` 只在 done 的那一步发出（`:1452` 之前），
  发出顺序与 `done_ids` 索引顺序一致；`ThreadedVecEnv` 把它并入 `episodes` 列表（`:385`）。
  归档写盘是脚本层（`center_residual_baseline.evaluate_policy` / `paired_checkpoint_sensitivity`），
  按 seed 独立进程 + 独立目录 ⇒ **不存在跨 seed/跨 env 的文件竞争**（`Verified` 到脚本层参数，未审脚本内部并发）。

### 2.10 ⑩ 现有单测 vs §5.5 清单：覆盖了什么、没覆盖什么

见 §5 的逐条对照表。摘要（`Verified`，只读代码，未运行）：

* 覆盖较好：**gate 语义 / 零动作等价 / 窗外严格 0 / 日志字段语义**
  （`tests/test_residual_gating.py` 10 个用例、`tests/test_residual_log_semantics.py` 4 个、
  `tests/test_center_residual_timing_screen.py` 6 个）。
* 覆盖缺失：**racket frame 变换正确性、法向轴/符号约定、`prestrike_*` 的写入时刻、决策快照只写一次、
  obs 逐维语义（20:26 与 29:31/31）、多 env 不串数据、float64 日志精度**
  —— 现有断言只到 `obs[47:50]` 与 `shape==(N,50)`（`test_residual_gating.py:75-84`、`test_drop_serve_env.py:37/51`）。

---

## 3. 时序基元速查（供 §4 与合同使用）

| 量 | 值 | 来源 |
|---|---|---|
| 仿真步长 | 0.00025 s（编译期实测） | scene XML `:13` + `MjModel` |
| 控制周期 / 子步数 | 0.020 s / 80 | `cfg:130-131`、`:1185` |
| 控制频率 | 50 Hz | 同上 |
| episode 上限 | 162 步（3.25 s） | `base_env.py:75-77`、`cfg:57-61` |
| `t_hit` / `t_post` | 0.11 s / 0.17 s | reference JSON `parameters` |
| 相位步长 | 0.020/0.17 = 0.117647 | `:1349-1357` |
| 离手确认滞后（真实离手→确认） | 1 个控制周期（20 ms，整） | `:753-755`，`0.020/0.00025=80` |
| 实测离手绝对时间 | 0.860–0.981 s | R1 400 ep |
| 实测离手速率 ‖v‖ | 0.228–0.375 m/s（中位 0.309；FF nominal 0.45） | R1 400 ep |
| 首个门开步 | t_rel 0.0203–0.0400 s，phase 0.1191–0.2353 | R1 400 ep |
| 接触步起始 t_rel | 0.1208–0.1422 s（phase 0.710–0.837） | R1 400 ep（末个授权步） |
| 独立校核：自由落体 t(release→contact) | 0.1381–0.1518 s | 由 R1 `release_position/velocity` + `prestrike_ball_pos` 反解 |
| 全窗授权步数 | 6–7 步（120–140 ms） | R1 400 ep；与 WP0 trace 6–7 步一致 |
| EXP-008 late gate `[0.60,0.85)` | 首授权 phase 0.6015–0.7162，**仅 1–2 步** | confirmation seed64003 80 ep |

---

## 4. 决策时刻候选（§5.3 六条判据）

### 4.1 判据重述（roadmap §5.3）

1 已确认自然离手；2 首次拍球接触尚未发生；3 至少保留一个完整控制周期用于计算和下发动作；
4 不依赖未来接触时间或最终落点；5 在所有完整 episode 上定义明确；6 与 late gate 起点分离。

### 4.2 候选

所有相位区间都用**半开区间** `[lo, hi)`，"第 k 步"一律指该步**周期开头**（= 观测采样时刻）。

| 候选 | 谓词（可由现有信号计算） | 实测 phase | 离手后秒 | 判据 |
|---|---|---|---|---|
| **C1（推荐）** | `gate_open=True` 且本步是**最后一个 `phase < 0.55` 的授权步** | 0.4588–0.5015 | **0.0780–0.0852 s** | 1–6 全通过（§4.3） |
| C2 | `gate_open=True` 且本步是**第一个 `phase ≥ 0.45` 的授权步** | 0.4588–0.5015 | 0.0780–0.0852 s | 与 C1 **恒等**（同一批 400 ep，逐 episode 同一步，§4.3） |
| C3（最早） | `gate_open=True` 的**第一个**授权步 | 0.1191–0.2353 | 0.0203–0.0400 s | 1–6 全通过，但离手仅 1 个周期、球自由飞行仅 1 个周期 ⇒ 相对状态信噪最差 |
| C4（备选） | 最后一个 `phase < 0.50` 的授权步 | 0.3838–0.4882 | 0.0652–0.0830 s | 与 C1 在 372/400 上同一步，28 ep 提前一步 |

**关键结构事实（`Verified`）：phase 网格步长 0.117647 > 0.10 ⇒ 建议区间 `[0.45, 0.55)` 内恰好只有 1 个 policy step，
400/400 episode 无一例外。** 因此 C1=C2，且在 C1 内部**不存在"再挑一个更好的相位"的自由度**，
天然满足 §5.3 的"不得因某个值表现更好而事后移动时刻"。

### 4.3 C1 的六条判据核查 + 三条归档交叉核对

| 判据 | 核查 | 结果 |
|---|---|---|
| 1 已确认离手 | C1 是授权步 ⇒ `_ball_released=True`（`:1067`），且 `obs[48]>0`、`obs[49]=1` | 通过（`Verified` 代码 + 400/400 日志：所有授权步 phase>0） |
| 2 未首次接触 | 授权步要求 `_racket_contact=False` | 通过（`Verified`）；**注意本步周期内的后半个周期可能出现接触**，C1 距接触步 ≥2 步，故不可能 |
| 3 ≥1 完整控制周期 | 决策步→接触步间隔 `cs−dec ∈ {2,3}`（32 ep 为 2，368 ep 为 3） ⇒ 决策动作至少在**决策步 + 2 个完整周期**内生效，只剩最后一次部分周期 | 通过，且余量 ≥1 周期（`Verified` 400/400） |
| 4 不依赖未来接触/落点 | 谓词只用 `phase`（开环离手时钟）与两个事件位；不读 `prestrike_*`/`landing_*`/`failure_reason`/`t_hit` | 通过（`Verified`，`:1050-1073`、`:1349-1357`） |
| 5 全部完整 episode 上定义明确 | R1 400/400（`zero_a/zero_c/near_a/near_b` 各 100）都含 `phase<0.55` 的授权步；接触步总在 phase 0.71–0.84 ⇒ 中间必有一步落在 0.45–0.55 | 通过（`Verified` 于该 400 ep；对"接触前就终止"的病态 episode 见 §10 U5） |
| 6 与 late gate 起点分离 | 距 `[0.60,·)` 首授权步 **1 个周期：36 ep；2 个周期：364 ep** ⇒ ≥1 周期恒成立 | 通过（`Verified`）；**但余量只有 1 个周期的情形占 9%**，合同须显式接受 |

交叉核对（三条以上既有 episode，只读）：

| 归档 | 条数 | 代码 hash 是否 = 本基准 | 结论 |
|---|---|---|---|
| `paired_sensitivity/20261118-2307_…_formal/seed64101` | 400 | **是**（`3b0a1b969725…` + cfg/scene/reference/baseline 全同） | C1 存在且唯一（400/400）；`cs−dec ∈ {2,3}`；`dec→late-gate ∈ {1,2}` |
| `timing_authority/20261118-1655_…_confirmation_seed64003` | 160（80+80） | 否（`d190ccedf9b6…` 已退役） | `zero_a` 全窗 6–7 授权步（与 R1 同），`late_gate` 仅 1–2 步 ⇒ 证明 C1 与 late gate 的分离是**结构性**的，不依赖该 hash |
| `timing_authority/20261118-1540_…_screen/seed64001,seed64002` | screen 集 | 否（同一退役 hash） | 仅作窗口/探针语义旁证，不用于时序结论 |
| `preflight/baseline_snapshot/wp0_trace.json` | 6 | 否（2026-11-18 WP0，早于 EXP-008 插桩） | 在 `phase 0.463–0.487`（=C1 带）实测球速 0.987–1.138 m/s、拍面 site 速度 0.275–0.386 m/s ⇒ **决策时刻球在飞行中且相对速度可观**，同时给出 G1 的量级 |

自由落体独立校核（回答"球是否真在空中"）：用 R1 的 `release_position.z / release_velocity.z / prestrike_ball_pos.z`
反解 `t = (v0z + √(v0z²+2g·Δz))/g`（`g = 9.81 = m.opt.gravity` 编译期核对，`GRAVITY_MPS2 = 9.81` 与 `cfg:109` 一致）：
得 **0.1381–0.1518 s**，**398/400 落在日志推得的接触窗 `[start, start+20 ms)` 内**，其余 2 条仅越上界 0.1–0.2 ms
（float32 相位舍入）⇒ 日志的接触步推断与纯弹道学一致，球在 C1 时刻确为自由飞行（`Verified`）。

### 4.4 决策时刻的未决项（必须由用户/合同裁定，本审计不选）

* **O1：C1 vs C3。** 二者都满足六条判据。C1 距接触 2–3 个周期、离手已 4 个周期（相对状态更"成形"，
  但剩余控制余量更小）；C3 距接触 5–6 个周期（余量最大，但球刚离手 1 个周期，`obs` 里的相对状态几乎只由
  `release_*` 决定，可能让"完整状态模型 vs release 基线"的对照退化）。
  **不得按表现挑选**，因此本审计只给出结构性差异并把选择权交给合同。
* **O2：C1 判据里 `phase < 0.55` 的实现形式。** 三种等价实现（"最后一个 <0.55 的授权步" / "第一个 ≥0.45 的授权步" /
  "phase ∈ [0.45,0.55) 的唯一授权步"）在现有 400 ep 上恒等，但在**别的 `t_post` 或别的离手时刻网格**下不一定恒等。
  合同必须写死其中一种（推荐第 3 种，即"落在 `[0.45,0.55)` 内的那一个授权步；不存在则记 `decision_missing`"）。
* **O3：判据 6 的 9% 尾部。** 36/400 episode 里 C1 与 late gate 起点只差 1 个周期。若合同要求"严格 >1 周期"，
  则需要把决策时刻提前（例如 `[0.35,0.45)`），这会同时改变 O1 的权衡 —— 属于合同决定，不属于审计。

---

## 5. 由 §5.5 转化的可执行单测条目表（含"是否已存在"）

| # | §5.5 条目 | 可执行单测（建议断言） | 现有测试 | 缺口 |
|---|---|---|---|---|
| T1 | observation shape 与索引单测 | `RIGHT_ARM_OBS_DIM==50`；`(47,48,49)` 常量；`o[20:23]`/`o[23:26]` 落在各自 3 维槽位；`observation_space.shape==(50,)` | 部分：`test_residual_gating.py:75-76`、`test_drop_serve_env.py:37/51` | **缺** 20:26/29:31/31 的索引-语义断言 |
| T2 | 世界系 ↔ racket frame 变换单测 | 造 `d.site_xmat` 已知旋转，断言 `o[20:23] == Rᵀ(ball−racket_site)`、`o[23:26] == Rᵀ·v_world`（当前语义）**且**新增 `o_relvel == Rᵀ(v_ball − v_site)`；断言 `o[26:29] == R[:,1]` | **无** | 全新 |
| T3 | 零动作时记录不改变物理轨迹 | `residual_step_log=True/False` 两跑，逐步比 `qpos/qvel/ctrl` 位级相同；含"快照字段打开"后的同一比较 | 间接：`test_residual_gating.py:176-195`（零动作有/无门控等价） | **缺**"新增记录字段本身惰性"的断言 |
| T4 | release 前字段标记与 release 后更新语义 | 确认前 `obs[48]==0.0` 且 `_release_times==inf` 且 `obs[31]==0.0`；确认后 `obs[48]==‖candidate‖`；`obs[47]` 在 gap 期已可为 0 而门仍关 | 是：`test_residual_gating.py:88-107` | **缺** `phase==0 ⟺ 未确认` 与"obs[47] 单独不足以作决策谓词" |
| T5 | contact 后 gate 必须关闭 | 接触置位后下一周期 `_residual_gate==False`；且本周期剩余子步 ctrl == `clamp(q_ref(周期开头))` | 是：`test_residual_gating.py:111-175`、`test_center_residual_timing_screen.py:97-134` | **缺** "退回的是 window-start 而非 current q_ref" 的方向性断言 |
| T6 | **决策快照只写一次** | 同一 episode 内快照计数器 == 1；写点若发生在 `mj_step` 之后则测试必须失败（用 fake contact 注入） | **无**（快照字段不存在） | 依赖 §7 M1 |
| T7 | reset 后所有缓存清零 | 逐字段 `NaN/inf/False/0.0` 断言（覆盖 `_release_times/_release_*candidates/_prestrike_*/_phase_buf/_swing_time_scale/_release_speed_ff_offsets/_finger_open_start_times/_residual_step_rows`），并显式列出**不清零**的 `_residual_gate_applied` | 部分：`test_drop_serve_env.py:310`（事件位） | **缺** 时钟/FF/候选缓冲与 `_residual_gate_applied` 的例外说明 |
| T8 | 多 env 不串数据 | `num_envs=4` 同一批 episode：逐 env 的 `release_*`/快照与 `num_envs=1` 逐 env 对照；断言 `_release_times` 等数组无交叉写入 | **无**（只有 `test_residual_gating.py:329` 针对聚合归约） | 全新；且必须**同时**断言"全局 `np.random` 并发 ⇒ 只保证 `num_envs=1` 复现" |
| T9 | 日志字段使用 float64 原始值或明确精度 | 快照/extras 里球/拍状态为 `float`（Python float / float64），序列化后往返误差 ≤1e-9；`phase` 明确声明 float32 存储 ⇒ 相位网格 ±0.001 容差 | 部分：`test_residual_log_semantics.py` 校验字段命名/语义 | **缺** 数值精度往返断言（R1 里 phase 是 float32，导致 0.2294/0.2309 两簇） |
| T10 | （新增，§5.5 未列）法向符号约定 | 断言 `sign(dot(ball−racket_site, ±o[26:29]))` 在 `q_hit` 处恒定，把 G6 钉住 | **无** | 全新（本审计受 0 仿真约束未判定符号，§10 U1） |
| T11 | （新增）`prestrike_*` 写入时刻即"接触后" | 在首个接触子步前后各读一次 `qvel`，断言 `extras.prestrike_ball_vel` 等于**之后**的值 | **无** | 全新（本审计已用反解证明，§2.8；需要一条会失败的红线测试） |

---

## 6. 禁止输入清单（逐字段 + 写入时刻）

**任何显式反馈/MPC 的在线输入、以及 WP2 监督学习的特征，都不得包含下表任何一项。**

| 禁止字段 | 位置 | 写入时刻（file:line） | 禁止理由 |
|---|---|---|---|
| `prestrike_ball_pos` | extras `:1432`；缓冲 `:162` | 首接触子步后 `:1231` | 决策之后 |
| `prestrike_ball_vel` | extras `:1433` | 同上 `:1232-1234` | 决策之后，且含首子步冲量（§2.8） |
| `contact` | extras `:1410` | `:1230` | 结果量 |
| `near_side_bounce` / `net_cross` / `far_side_bounce` / `net_contact` / `landed` / `legal_serve` / `success` / `serve_state` | extras `:1411-1417` | `:1259`、`:1298`、`:1306-1307`、`:1336`、`:1675` 起 | 全部晚于决策 |
| `failure_reason` | extras `:1418` | `:1284/1316/1320/1683/1691-1700` | 结果量 |
| `landing_xy` / `landing_error` | extras `:1419-1420` | `:1308-1310`（远侧弹跳瞬间） | 结果量（roadmap §5.4 明列） |
| `post_release_hand_contacts` | extras `:1434` | `:732` | 只在离手后累加，且跨接触 |
| `hand_contact_count` | extras `:1425` | episode **末**子步的计数 | 末态量（离手/接触后又可能非 0） |
| `residual_authorized_steps[*]` | extras `:1437-1439` | 每周期末 `:1359-1363`（**物理之后**） | 接触步那一行的 `ctrl_minus_current_clamped_reference_max_abs_rad` 是接触后量；整表还含本步周期内信息 |
| `residual_ctrl_minus_reference_outside_authorized_max_rad` | extras `:1444-1446` | 累积，含接触后子步 | 同上；且非泄漏判据 |
| `episode_stats`（`extras["log"]`） | `:1374-1404` | 每周期末，含 `legal_serve_rate`/`residual_rad_max` 等 | 结果/批统计 |
| `episode_length` / 总步数 / 终止标志 | `:1675-1714`、`base_env` dones | episode 结束 | roadmap §5.4 "episode 最终长度" |
| `run_id` / `seed` / 目录名 / 条件标签 | 归档层 | 写盘时 | roadmap §5.4 "数据泄漏标识"；条件标签含干预幅度 |
| 未来 `t_hit`/`t_post` 或 `q_hit` 位姿 | reference JSON | 加载时 | 属"由未来事件回填"的隐式接触时间信息；`obs[31]` 只用 `t_post` 做**归一化分母**，不给出接触时刻 |

允许（无未来信息）的输入：`obs[0:32]`（除 G1/G6 的语义缺陷外，`obs[23:26]` 数值上是"当前旋转速度"，
仍是当前时刻量）、`obs[32:39]`（门控后的自身动作）、`obs[39:47]`、`obs[47:50]`、
`release_time/release_position/release_velocity`（`:757-760`，确认时回溯写入，全部为离手瞬间量）。

---

## 7. 建议观测向量 schema

### 7.1 可直接复用（现有 50D，语义已核对）

`obs[0:32]` + `obs[39:50]` 全部可用；`obs[20:23]`（相对位置，racket frame）与 `obs[31]`（相位）、
`obs[47:50]`（离手通道）是 §5.4 最小集里已经存在的部分。`obs[23:26]` **在 G1 修复前不得当作相对速度使用**
（可作为"旋转后的绝对速度"临时特征，但合同必须如此命名）。

### 7.2 最小新增（M 集：直接支撑 roadmap §5.4 的"最小版本"）

| 维 | 语义 | 单位 | 坐标系 | 更新时刻 | 取数（现成，无需新物理量） | 等级 |
|---|---|---|---|---|---|---|
| M1 | 离手位置 | m | world | 确认后恒定（回溯到 gap 起点） | `_release_positions`（`:759`） | Verified 数据已存在，未进 obs |
| M2 | 离手速度 | m/s×3 | world | 同上 | `_release_velocities`（`:760`）；注意与 `obs[48]` 同量、与 FF 用的瞬时量不同（§9 C5） | 同上 |
| M3 | 球绝对位置 | m | world | 每周期末 | `_ball_pos`（`:1341`） | Verified |
| M4 | 球绝对速度 | m/s | world | 每周期末 | `_ball_vel`（`:1342`） | Verified |
| M5 | 拍面 site 位置 | m | world | 每周期末 | `d.site_xpos[right_racket]`（`:1345`） | Verified |
| M6 | **真**相对速度 | m/s | racket site | 每周期末 | `site_xmatᵀ (v_ball − v_site)`；`v_site` 用 `sensordata[108:111]` | **缺字段**（G1/G2） |
| M7 | 距 late gate 剩余时间 | s（或步数） | 开环 | 每周期末 | `(gate_start − t_rel)`，两者皆由 `_phase_buf`/配置算出 | 派生量 |
| M8 | 拍面线速度（供反射律/置信度） | m/s×3 | world 或 site | 每周期末 | `right_racket_framelinvel`（adr **108**，dim 3） | **缺字段** |
| M9 | 拍面角速度 | rad/s×3 | site | 每周期末 | `right_racket_frameangvel`（adr **111**） | **缺字段** |
| M10 | 决策步标志（一次脉冲） | flag | — | 决策周期开头 | 由 M7/相位带算出 | **缺字段** |

最小维度估算：M1–M7 = 3+3+3+3+3+3+1+1 = **20 新维**（→ 70D）；若只补 M6 而删 `obs[23:26]`，可保持 50D 布局稳定并把释放状态放在尾部新增段（合同选择，见 §8 F11）。

### 7.3 扩展（E 集：WP3/WP4 才需要）

| 维 | 语义 | 单位 | 备注 |
|---|---|---|---|
| E1 | 球到拍面的**沿法向距离**（带符号） | m | 由 `obs[20:23]·n̂ − r_ball`；`r_ball = 0.02`（`pingpong_ball_toss.xml:35`） |
| E2 | time-to-contact（弹道估计） | s | 需 M3/M4/M5 + `GRAVITY_MPS2=9.81`（`cfg:109`）；**只用当前与过去**，不用 `t_hit` |
| E3 | 当前 `q_ref`（或拍面参考位姿） | rad×7 / m×3 | §5.4 "当前 reference joint state"；`:1164-1166` 已算出但未入 obs |
| E4 | 本周期剩余子步数 / 相位小数部分 | 无量纲 | 消除 float32 相位量化（§11） |
| E5 | 接触流形法向与深度（若已出现） | m×3 / m | `d.contact[c].normal/dist` 当前被**忽略**（`:1222-1229` 只用 geom 对）；接触后信息，仅可用于事后诊断 |
| E6 | 球自旋 | — | **不可用**：球 geom `condim="3"`（`pingpong_ball_toss.xml:36`）⇒ 接触不激励转动，自旋既不可观测也不可控；不要为它设计特征 |

### 7.4 最小实现改动清单

**以下 6 项全部标注：需另立合同 / 用户批准，本审计不实施。** 涉及的两个环境文件
（`drop_serve.py`、`drop_serve_cfg.py`）在本 WP 属**禁止编辑**范围；列在"最小"意义上是
"再少就无法闭合 §5.4/§6.4 的字段需求"，不是建议一次全做完。

| # | 改动 | 涉及文件 : 位置 | 最小性理由 | 风险 / 必须先有的测试 |
|---|---|---|---|---|
| **D1** | 新增 `decision_snapshot`：在 `step()` 内、`for _ in range(self.cfg.decimation)`（`:1185`）**之前**，按 §4 谓词（C1）**一次性**写入 float64 的 `t / phase / ball_pos / ball_vel / racket_site_pos / site_xmat(9) / racket_site_vel / 相对位速 / 本步动作` 与 `steps_to_late_gate` 占位 | `drop_serve.py:1152` 附近（与 `phase_at_action` 同一锚点）；缓冲声明 `:138-158`；`extras` `:1409-1446`；旗标 `drop_serve_cfg.py:256` 旁 | 这是唯一能同时满足"只写一次"和"不含接触后信息"的位置：`:1359` 在物理之后（会抓到本周期内接触），`:1452-1455` 之后已 reset 成新 episode（§2.8） | 必须配 T3（记录惰性、轨迹位级不变）+ T6（计数器==1）；新旗标默认 `False`，否则破坏既有 baseline 复现 |
| **D2** | 修正 / 新增真相对速度：新增 `o[?] = site_xmatᵀ (v_ball − v_site)`，`v_site` 取 `d.sensordata[_racket_linvel_start:+3]`（sensor `right_racket_framelinvel`，编译期 adr **108**） | `drop_serve.py:1507-1508`；sensor 解析照 `:1487` 的 `_gyro_start` 模式；索引常量与 layout 注释 `drop_serve_cfg.py:68-88` | 不改这一条，roadmap §5.4 的"球相对拍面 velocity"就是名义成立、实际错误（G1，量级 0.83 m/s） | 二选一裁决：改语义（会静默改变既有 50D 策略的输入）或**追加**新维（obs 变 53D/70D）。推荐追加 + 保留旧维并在注释里改名为 `ball_vel_in_racket_frame_NOT_relative`；配 T2 |
| **D3** | 把 `_release_positions[3]` / `_release_velocities[3]` 加入观测尾部（M1–M2） | `drop_serve.py:1541-1547` 的 release 段；`drop_serve_cfg.py:85-87` 旁新增索引 | 二者已在缓冲里（`:759-760`），零额外计算；缺它就满足不了 §6.4 "release time/position/velocity" 与 §6.5 模型 3 的特征 | 需 F11 冻结索引；`obs[48]` 的既有语义不动 |
| **D4** | 加入拍面 site 位置 M5 与球绝对状态 M3–M4（世界系） | `drop_serve.py:1341-1345`（三个量都已算出）→ obs 写入 `:1501-1513` | WP4 的局部模型要 `x_ball, v_ball, x_face, v_face` 四个量才能写成控制仿射形式；现在 obs 里只有相对位置 + 旋转后的球速 | 坐标系必须在注释与 schema 里逐条写明（否则与 `obs[26:29]` 一样发生 frame 误读）；配 T2 |
| **D5** | 加入拍面角速度 M9（`right_racket_frameangvel`，adr **111**）与派生 time-to-contact M7/E2 | `drop_serve.py:1507` 附近；`cfg:109` 的 `GRAVITY_MPS2` 已在模块内 | 没有 ω 就无法把"残差→拍面切向速度"写进接触模型；TT C 是"剩余周期数 ≥1"这条判据的在线可验证形式 | TT C 只用当前/过去状态（E2 定义里禁止出现 `t_hit`）；否则违反 §6 |
| **D6** | 独立、显式记录 `residual_gate` 的**上升沿步号**与 late-gate 首授权步号（供 §4.3 判据 6 的逐 episode 验收） | 复用 `_residual_gate` 的调用点 `:1139-1149` + `_record_residual_step` 的 `:1109-1116`；extras `:1436-1442` | 现在这两量只能从 `residual_authorized_steps` 反推（本审计就是这么做的），而该数组本身含接触步的接触后诊断量 ⇒ 不能直接当标签 | 记录必须是只读；F13 要求覆盖率 100% 且 `decision_missing` 显式计数 |

不在最小集内、**明确不做**的事：不改任何物理参数（摩擦/`solref`/`condim`/kp/kv）、不动 reference JSON、
不改事件状态机（`:1252-1337`）、不改 reward/termination 语义、不动 `ServeEventDetector`（C15 只登记不修）。

---

## 8. 合同必须冻结的数值（清单；本审计不起草合同）

按"不写死就会静默改变语义"排序。**F1–F14 全部必须逐条写入 EXP-20261119-010 正文，不得引用"当前默认值"或 baseline ID 代替。**

| # | 必须冻结的量 | 本审计测得/推得的值 | 不冻结的后果 |
|---|---|---|---|
| F1 | 代码/资源 hash 六件套 | §0 表（`drop_serve.py 3b0a1b96…`、`cfg eb24371a…`、`scene 580d6cb4…`、`body 4bedbeda…`、`ball 9bee340d…`、`reference 17166c30…`） | EXP-008（`d190cced…`）与 R1 结果不可比 |
| F2 | `decimation` / 有效 `timestep` | 80 / **0.00025（以 XML 为准，cfg 仅用于换算）** | 所有"周期数"结论失效 |
| F3 | `release_contact_free_s` | 0.020 s ⇒ 确认滞后 = 恰好 1 周期 | 决策时刻与离手的相对偏移改变 |
| F4 | `t_post` / `t_hit` | 0.17 s / 0.11 s（来自 reference JSON） | `phase→秒` 换算与 `[0.45,0.55)` 语义漂移 |
| F5 | 决策时刻定义 | **O1/O2 三选一**（推荐"落在 `[0.45,0.55)` 的唯一授权步"）+ 缺失时记 `decision_missing` | 违反 §5.3"不得事后移动"的护栏消失 |
| F6 | 残差预算 | `residual_scale = 0.015`、`clip_residual = 1.0`（**不是** dataclass 的 0.08/3.0） | 5.3× 权限；WP0 已把此列为隐性风险 |
| F7 | `residual_gating` / `residual_phase_window` | `True` / `None`（全窗）；若测 late gate 必须显式写 `[0.60, 0.85)` | `obs[49]` 作为决策谓词的前提被破坏 |
| F8 | 两个 FF 增益与 nominal | `swing_speed_ff_gain = -2.0`、`release_speed_ff_gain = 0.0`、`release_speed_ff_nominal = 0.45`（op 点）；dataclass 是 0.0/0.0/0.29 | `tau≠1` 会反向伸展 pre→hit 段（`:593-604`），"phase 相同 ⇒ 臂形状相同"不再成立 |
| F9 | 目标与噪声 | `fixed_target = (2.47, 0.00)`、`target_mode="fixed"`、noise `(0,0,0.01,0.005,0.01)`、`perturb_*=0` | `obs[29:31]` 不再是常量、episode 间不可配对 |
| F10 | 进程/并行 | 每 seed 独立进程 + `num_envs=1`（全局 `np.random` 竞争，§2.9） | 复现性与配对性丧失（EXP-009 的 `protocol_invalid` 教训） |
| F11 | 观测 schema 版本 | 维度、索引表、单位、坐标系、更新时刻；含 `obs[23:26]` 的**命名裁决**（修 M6 还是重命名） | 新旧策略特征错位且无编译期报错 |
| F12 | 快照写点语义 | "在 `step()` 内、`for _ in range(decimation)` 之前，只写一次"；字段清单 + float64 声明；`residual_step_log` 与之独立 | 接触后信息泄漏（§6），或 T6 无法成立 |
| F13 | 覆盖/泄漏验收门 | `decision_snapshot` 覆盖率 100%（缺失须计数并判 `protocol_incomplete`）；窗外 commanded 残差严格 `== 0.0`（不是 `<1e-6`） | 无法区分"漏采"与"零落点" |
| F14 | 拍面法向与相对速度的符号约定 | 明确 `n̂_face = −obs[26:29]`（若 T10 证实），以及 `v_rel = v_ball − v_site` 的系 | 反射律符号反了，MPC 全部外推失效 |
| F15 | Safety/指标分母 | Contact/Legal/Net/Hit 的分母 = **全部完整 episode**；`net_contact_rate` 门（0.05 vs 0.08 二选一，WP0 §7 已列冲突） | 指标不可比 |

---

## 9. 声明 vs 代码实际：冲突清单（原样列出，不做裁决）

| # | 声明（原文） | 代码实际 | 位置 |
|---|---|---|---|
| C1 | `# [23:26] ball velocity relative to racket (m/s, racket frame)` | 只做 `Rᵀ·v_ball(world)`，未减拍面速度；范数差实测最大 0.827 m/s | `drop_serve_cfg.py:74` vs `drop_serve.py:1507-1508` |
| C2 | `# [31:32] strike phase (0-1, time until expected contact)` | `phase = (t − effective_release_time)/t_post`，是"离手之后"，且 1.0 = 随挥结束（非接触） | `drop_serve_cfg.py:77` vs `drop_serve.py:1349-1357`（`cfg:247-248` 自己写的是正确定义） |
| C3 | `Note: t_hit and t_post are both relative to release_time. t_hit=0.14s is the moment of contact, t_post=0.20s …` | 冻结 reference 为 `t_hit=0.11`、`t_post=0.17`；且接触实测在 t_rel 0.121–0.142 s（> `t_hit`） | `drop_serve.py:582-583` vs reference JSON `parameters` |
| C4 | `"""Hold the grasp, then replay the 50 Hz physical opening trajectory."""` | 该函数在**每个 0.25 ms 子步**被调用（4 kHz），"50 Hz"只是 authored reference 的采样率 | `drop_serve.py:681` vs `:1187-1188` |
| C5 | `# [48] measured release speed |v| …` / extras `release_velocity` | 取 **gap 起点候选**（`:748-750`、`:760`）；而两个 FF 与 override 取 **确认瞬时** `d.qvel`（`:779-780`、`:798-799`）⇒ 相差一个周期的重力加速（Δv_z ≈ −0.196 m/s） | `drop_serve_cfg.py:82` vs `drop_serve.py:743-764` |
| C6 | 字段名 `prestrike_ball_pos/vel`（"碰撞前"） | 在 `mj_step` 之后、首接触子步采样 ⇒ 含第一个接触冲量（反解 v_z 差约 0.2 m/s） | `drop_serve.py:1230-1234` |
| C7 | `residual_scale: float = 0.08` / `clip_residual: float = 3.0` / `residual_gating: bool = False` / `swing_speed_ff_gain: float = 0.0` | 冻结 op 点实际是 0.015 / 1.0 / True / −2.0；`build_center_cfg` 才钉值 | `cfg:238/239/245/174` vs `center_residual_baseline.py:45-47/59-60/96/102-104/122` |
| C8 | WP0 `interface_schema.json`：`obs[29:31]` 的 `value_at_center_target: [0.73, 0.0]` | `target 2.47 − NET_X 1.97 = 0.50` ⇒ 应为 `[0.50, 0.0]` | `drop_serve.py:1516`、`serve_metrics.py:45`、`center_residual_baseline.py:48` |
| C9 | `terminate_on_first_far_bounce: bool = False`（且 baseline 显式设 `True`） | 该旗标在 `drop_serve.py` 与 `base_env.py` 中**从未被读取**（死配置）；真正停止是 `serve_state==4`（`:1675`）与 162 步超时（`:1714`） | `cfg:261`、`center_residual_baseline.py:107` |
| C10 | `TOSS_RELEASE_S = 0.65  # Deprecated nominal release, kept for old artifacts` | 仍用于 `physical_grasp=False` 的 legacy 焊接路径（`:948/1193`）与 `EPISODE_LENGTH_S` 的算式（`cfg:61`） | `cfg:58` vs `drop_serve.py:947-949` |
| C11 | `roadmap §5.2` 要审 `drop_serve.py::_get_observation()` | 该方法不存在；实际是 `_compute_obs_single()`（`:1471`） | `roadmap:192` |
| C12 | `adapters.OBS_DIM = 77 / ACTION_DIM = 15` | 本任务覆盖为 50 / 7；基类缓冲被 `:317-320` 重建 | `adapters.py:82-83` vs `drop_serve.py:316-320` |
| C13 | `release_speed_ff_nominal: float = 0.29` | op 点用 `SWING_SPEED_FF_NOMINAL = 0.45`（同一个数被两个 FF 共用）；实测离手速率 0.228–0.375 ⇒ `tau>1`（慢摆）恒成立 | `cfg:163` vs `center_residual_baseline.py:46/123` |
| C14 | WP0 文档/trace 引用的行号（`_residual_gate` `1029-1040`、gate 应用 `1053-1063`、重定向 `1116-1128`、接触后 `1146-1161`） | 当前 hash 下分别平移到 `1050-1073` / `1139-1149` / `1199-1217` / `1235-1250`（EXP-008 插桩使文件变长） | `interface_schema.json` vs 当前 `drop_serve.py` |
| C15 | `ServeEventDetector/ServeEvents/is_legal_targeting_v0` 在 `:47/:56` 被导入（`:58-60` 有 `None` 兜底） | **`drop_serve.py` 与 `scripts/` 全程未使用** ⇒ 环境内部子步状态机（`:1252-1337`）是唯一事件权威，MPC 无法用独立检测器交叉校验合法性 | `drop_serve.py:45-60` |

---

## 10. 已测与未测

**本审计实际执行过的操作**（全部只读、0 episode）：源码/配置/XML 阅读与 grep；`sha256sum`；
4 个既有归档 json 的纯统计（400 + 160 + 6 episode）；一次 `MjModel.from_xml_path` 编译期查询
（`opt.timestep`、`opt.gravity`、`nq=68/nv=65/nu=41`、sensor `adr`、`grasp_weld` id = **−1**）。

**Verified（代码或既有日志直接支持）**：§2 全部十条的机制与时序数字；§3 表全部；§4.2/4.3 的全部区间与分布
（R1 400 ep，当前 hash）；§6 的写入时刻；§9 的 15 条冲突；`obs[23:26]` 未补偿的数值量级（wp0_trace，前序运行产物）。

**未测 / 不能由本审计判定（U 集，WP2 之前必须补）**：

| # | 未测项 | 需要 |
|---|---|---|
| U1 | `obs[26:29]` 的几何朝向（site +Y 是否背向球）⇒ G6/F14 的符号 | 一次 FK（`mj_forward`）或 T10 |
| U2 | `obs[20:23]` 与真实拍面中心（`right_racket_collision`）的 6.6 mm 偏置对反射模型的影响量级 | 快照字段 + 一次运行 |
| U3 | 残差→拍面位姿的实际响应时间（PD 跟踪滞后，是否 < 决策余量 40–60 ms） | 阶跃辨识（WP3） |
| U4 | C1 时刻球到拍面的实际距离/接近速度分布 | 新快照字段（400 ep 也拿不到，因为 R1 未记录拍面位姿） |
| U5 | "接触前就终止"的 episode（`robot_fall` / 离手即低球）下 C1 是否仍存在 ⇒ 判据 5 的全样本外推 | 覆盖率门 + 快照计数（F13） |
| U6 | 多 env（`num_envs>1`）下的并发正确性与复现性（§2.9 只做了代码级判定） | T8 |
| U7 | 现有 22 个相关测试的真实通过状态 | 本审计**未运行任何测试**（AGENTS.md 只读约束 + 0 episode 硬约束不禁止跑单测，但本轮任务未授权） |
| U8 | 球自旋是否真的不被激励（`condim=3` 的推论） | E6/T2 类检查 |

---

## 11. 结论标签

* `Verified`：当前接口在**时序**上是自洽且可严格审计的 —— 一个控制周期 = 80×0.25 ms = 20 ms，离手确认滞后恰好 1 个周期，
  相位网格 0.117647，授权窗 6–7 步，决策候选 C1 落在离手后 **78–85 ms**、距接触步 **2–3 个周期**、距 late gate 起点 **≥1 个周期**，
  在当前 hash 的 400/400 episode 上唯一存在。
* `Verified`：**roadmap §5.3 的建议区间 `phase=0.45–0.55` 在现有网格下恰好只覆盖 1 个 policy step**，
  因此它不是一个"可被事后调优的超参"，而是一个结构性质（这一条同时是好消息和限制）。
* `Verified`：**`prestrike_ball_pos/vel` 属于接触后信息**（§2.8 代码证明），必须进禁止输入清单；
  且其数值本身含首个接触子步的冲量，连"碰撞前状态"都算不上。
* `Inferred`：`obs[26:29]` 是背向球的法向（符号需 U1 确认）；PD 跟踪滞后可能与决策余量同量级（U3）。
* `Unsupported`：任何"50D 观测已足以喂给显式 MPC"的说法（G1–G6）；
  任何"用 extras 现有字段即可训练决策时刻模型"的说法（§6）。
* `Blocking`：WP2 若要执行 roadmap §6.4 的 schema，必须先完成 §7.4 的 **D1–D6**（真相对速度、release 状态入 obs、
  球/拍绝对状态、拍面角速度、一次性 `decision_snapshot`、gate 上升沿/late-gate 记录）。
  六项全部落在 `drop_serve.py` / `drop_serve_cfg.py` 两个**禁止编辑**文件内
  ⇒ 统一标注 **需另立合同 / 用户批准，本审计不实施**；未经批准不实现环境改动、不运行 smoke（roadmap §5.6）。
* 本审计未起草 WP2 合同（由协调者负责，roadmap §5.6 的第 3 项交付物在此显式标注为移交）。
