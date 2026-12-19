# PPO 开训前基线审计（WP0）

```yaml
audit_id: WP0-20261118-BASELINE-AUDIT
plan_id: ROADMAP-20261118-PPO-PREFLIGHT
work_package: WP0 基线冻结与接口审计
baseline_id: physical-grasp-v1-exp006-r4
status: Complete
created: 2026-11-18
git_available: false
run_id: 20261118-1440_WP0_baseline_snapshot
conclusion: WP0 PASS_WITH_FINDINGS；EXP-008 可以起草，但 §6.4 探针集合必须修订后才能批准执行
```

原始证据：
`artifacts/drop_serve/ppo_center/preflight/baseline_snapshot/`（`manifest.json`、`interface_schema.json`、
`wp0_trace.json`、`wp0_center_interface_trace.py`、`run.log`）。

## 1. 结论（先说结果）

1. **基线没有代码漂移**（`Verified`）。当前 `drop_serve.py`、`drop_serve_cfg.py`、`base_env.py`、
   `center_residual_baseline.py`、配对评测器、physical-grasp 场景 XML 和冻结 reference JSON 的
   SHA256 与 EXP-005/EXP-006/EXP-007 运行 manifest 中记录的 hash 逐字节一致；未被历史 manifest 记录
   hash 的辅助文件（`adapters.py`、训练脚本、两个 debug 脚本、三个测试、被 include 的 ball/actuator XML）
   mtime 全部早于最后一次已验证运行（2026-11-16T19:57）。因此不存在需要按 AGENTS.md §6 标为
   `Invalidated` 的上游变化。
2. **回归测试全绿**（`Verified`）：42 passed（`test_residual_gating` + `test_center_residual_metrics` +
   `test_drop_serve_env`），exit 0，136.5 s。
3. **零 residual 等价性与未授权窗口严格为零成立**（`Verified`）：单测在 `decimation=1`、6000 子步下逐
   步核对；trace 在真实 `decimation=80` 下测得授权窗口内 `|delivered − reference| = 0.0`。
   trace 自身在第 4 列报出的 `5.21e-01` 是本工具在 episode 终止步把 ctrl 与新 episode 初始位姿比较造
   成的记账假象，已在 `run.log` §[4] NOTE 说明，不构成泄漏证据。
4. **计划 §6.4 的探针集合与其 §6.3 假设自相矛盾**（`Verified`，阻断项）。EXP-005 原始 `metrics.json`
   显示三个冻结探针在全窗口（`full_gate`）下的配对二维均值位移只有 0.0043 / 0.0123 / 0.0448 m，
   且 dx、dy 的 95% bootstrap CI 全部含零；§6.3 要求"至少一种时间窗 ≥0.05 m 且 CI 排除零"。更窄的
   时间窗只能产生更小位移，因此按 §6.4 原样执行会预先落入 `insufficient_authority` 分支。
   同一批原始数据里有 6 个安全且 CI 排除零、位移 ≥0.05 m 的探针可用作冻结集合（见 §3）。
   这不是"标签与代码映射不一致"，所以 §6.4 的字面停止条件未触发；但它属于计划自己规定的
   "修订合同"情形，EXP-008 合同草案已按修订探针集合书写，需用户批准。
5. **配对协议可用且已达机器精度**（`Verified`）。EXP-005 的 pairing audit：40 对，
   `release_position/velocity/time` 最大偏差 0.0，`PAIR_ATOL = 1e-10`。物理原因清楚：释放前残差恒为
   零，因此释放事件的状态逐 episode 完全复现。EXP-008 的 paired screen 前提成立。
6. **观测层存在两处真实缺陷**（`Verified`，影响 EXP-010 的"可观察"条件，不影响 WP0 通过）：
   `obs[23:26]` 名义上是"球相对球拍速度"，实测只是把球世界速度旋到球拍坐标系，没有减去球拍速度，
   授权窗口内 racket site 线速度可达 0.97 m/s，误差最大 0.83 m/s；球拍线速度/角速度完全没有进入
   50 维观测，尽管模型 XML 里已经存在 `right_racket_framelinvel` / `right_racket_frameangvel` 两个
   sensor。
7. **安全门定义不一致**（`Verified`）。训练脚本 `SAFETY_GATES` 用 `net_contact <= 0.08`，smoke 第 8 项
   同为 8 %，而 `center_residual_baseline.ACCEPTANCE` 与计划的 P6 正式门都是 `<= 0.05`。EXP-009 必须
   二选一冻结。

## 2. WP0 通过条件核查（计划 §5.5）

| 条件 | 判定 | 证据 |
|---|---|---|
| baseline ID 与关键输入 hash 完整 | 通过 | `manifest.json:key_file_sha256`（17 个文件）、`code_state_attestation` |
| 零 residual 代码路径明确 | 通过 | `drop_serve.py:1053-1063`、`:1079`、trace `..._in_window_rad = 0.0` |
| 无隐藏默认值或未记录补偿 | 通过，附提醒 | `swing_speed_ff_gain=-2.0`、nominal 0.45 已在 `center_residual_baseline.py:45-47` 显式钉死；提醒：`residual_scale` 的 dataclass 默认是 **0.08** rad/unit，只有 `build_center_cfg` 才钉到 0.015，任何绕过该函数的新工具都会静默拿到 5.3× 权限 |
| obs/action/reward/event 字段清单完整 | 通过 | `interface_schema.json` |
| 现有相关回归测试通过 | 通过 | 42 passed，exit 0 |
| 潜在行为变化全部列为 EXP-008 显式变量 | 通过 | WP0 未改任何语义；phase-bin gate 列为 EXP-008 唯一干预 |

## 3. 关键量化事实（供 EXP-008/009/010 设计使用）

### 3.1 授权窗口极短

| 量 | 实测值 | 来源 |
|---|---|---|
| 控制周期 | 20 ms（50 Hz） | `sim_dt 0.00025 × decimation 80`；trace 中 t=0.900→0.920 |
| reference `t_hit` / `t_post` | 0.11 s / 0.17 s | 冻结 reference JSON `parameters` |
| 释放→首次球拍接触 | 6–7 个 policy step（0.12–0.14 s） | `wp0_trace.json`，6 episodes |
| 授权窗口内的 phase(obs[31]) | 0.124 → 0.831 | 同上 |
| episode 总长 | 100–110 policy step | 同上（首次远侧弹跳即终止） |
| 释放实测速率 | 0.24–0.35 m/s（nominal FF 0.45）→ `tau≈1.2–1.42` | 同上 |

设计含义：EXP-008 的 early/middle/late 三窗每窗只有约 2 个 policy step；残差撤走后 50 Hz PD
（肩 kp=1000/kv=50，yaw kp=800/kv=40）会在剩余窗口把臂拉回 reference，因此晚窗（贴接触）单位步
的杠杆预期显著高于早窗。这正是本合同要测的量，不是假设。

### 3.2 探针权限的真实排序（EXP-005 原始，seed 20261116，40 ep/条件，全窗口 gate）

安全且 `|Δlanding| ≥ 0.05 m` 且 CI 排除零（可直接用于 EXP-008 冻结集合）：

| label | joint | residual |  paired 位移 | dx | dy | Hit@15 | Net | Legal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `j2_m100` | shoulder yaw | −0.01500 | 0.2000 | +0.1903 | −0.0617 | 0.300 | 0.000 | 0.975 |
| `j1_p100` | shoulder roll | +0.01500 | 0.1066 | +0.1066 | −0.0006 | 0.425 | 0.000 | 1.000 |
| `j2_m050` | shoulder yaw | −0.00750 | 0.1038 | +0.1036 | +0.0064 | 0.350 | 0.025 | 0.975 |
| `j1_p050` | shoulder roll | +0.00750 | 0.0750 | +0.0749 | −0.0031 | 0.450 | 0.000 | 0.975 |
| `j2_p050` | shoulder yaw | +0.00750 | 0.0696 | +0.0691 | +0.0081 | 0.400 | 0.025 | 1.000 |
| `j0_p100` | shoulder pitch | +0.01500 | 0.0608 | +0.0608 | −0.0013 | 0.350 | 0.025 | 0.950 |

不满足 §6.3 门槛的（含计划 §6.4 选中的三个）：`j0_p050` 0.0486、`j2_m025` 0.0448、
`j0_m100` 0.0398、`j0_p025` 0.0351（**UNSAFE** net 0.075）、`j1_p025` 0.0294、`j2_p025` 0.0293、
`j0_m025` 0.0168、`j1_m025` 0.0153（**UNSAFE** net 0.100）、`j1_m050` 0.0123、`j0_m050` 0.0043。

补充观察：所有条件的位移几乎全在 X（深度）方向；唯一带显著 Y 分量的是 `j2_m100`（dy −0.0617）。
这与"release speed → landing X"的主扰动链路一致，也说明 residual 目前更像深度执行器而非落点二维
执行器——EXP-008 的 `full_gate` 对照会直接暴露这一点。

### 3.3 EXP-005 内部结论的稳定性提醒（`Supported`，非 `Verified`）

同一份 `episodes.json`（SHA256 已核对一致）在 `20261116-1430` 运行里判为
`authority_but_not_predictive`，在 `20261116-1500_final` 里判为 `predictive_gain`，翻转仅来自对恰好
+10.0 pp 的 Hit@15 边界比较方式的修正。因此 EXP-005 的"预测增益"应视为边界结论，EXP-008/009 的
门槛必须由预注册 CI 支持，而不是靠点估计刚好过线。

## 4. 接口清单要点（完整表见 `interface_schema.json`）

- 观测 50 维、无归一化（训练配置 `empirical_normalization=False`），通道量级跨约 4 个数量级
  （projected gravity ≈9.81 vs phase 0–1 vs 关节位置 ~1 rad）。
- 动作 7 维：`q_target = clamp(q_ref(t) + clip(a,−1,1)×0.015, joint_limits)`；每关节上限 0.015 rad，
  整向量上限 √7×0.015 = 0.0397 rad。**代码未定义正负号的物理含义**，只有 `drop_serve.py:1079` 的
  加法定义；XML 轴 pitch=(0,1,0)、roll=(1,0,0)、yaw=(0,0,1)。
- gate 语义：每个 policy step 开头重算 `released AND NOT racket_contact`，**逐步更新而非首开后保持**；
  释放确认落在 decimation 中间时，`:1116-1128` 用确认时刻的 reference 重新下目标，而该处使用的 action
  来自上一个"门还关着"的观测；接触发生的那一步 ctrl 回退到窗口起始 reference（`:1146-1161`）。
- 奖励：`contact`/`net_cross`/`far_bounce`/`target_accuracy` 均为一次性；`accuracy = exp(−(err/σ)²)`
  对合法落点误差单调（σ_train=0.20）；`penalty_net_contact = −5.0` 是**每步**发放而非一次性，
  因此提前终止的 episode 少扣——EXP-010 §8.5 的 reward-hacking 检查必须覆盖这一条。
- 指标：Hit@K 与比率以全部完整 episode 为分母，mean/P90 用有效落点子集并同报 `landing_coverage`，
  符合 AGENTS.md §5。

## 5. 已测与未测

已测：代码/资产 hash 一致性、回归测试、零动作等价性、gate 逐步语义、授权窗口长度与 phase 跨度、
obs 通道实测值、EXP-005 原始权限表复核、seed 卫生、配对可达性。

未测（不得当作已通过）：phase-bin gate 的实际实现与行为（尚未写代码）；窄窗相对全窗的位移衰减比例；
球拍速度加入观测后的零动作等价性；EXP-009 的 zero-vs-zero 噪声地板与 checkpoint 规则确定性；
EXP-010 的探索尺度标定（`init_noise_std=0.008` → 1.2e-4 rad 仍是旧配置）；PPO 是否真的优于模型控制。

## 6. 结论标签与判读分支

- 基线冻结与接口审计：**WP0 通过（PASS_WITH_FINDINGS）**，分支不新增科研结论。
- "§6.4 探针集合无法检验 §6.3 假设"：`Verified`（对 EXP-005 已测条件与当前全窗口时序而言）。
  适用范围：单开发 seed `20261116`、40 ep/条件、full-gate；跨 seed 稳定性未测。
- "观测缺少球拍速度且相对速度通道名实不符"：`Verified`（trace 实测）。
- 是否据此修改计划 §6.4 探针集合：属于合同参数修订，已写入 EXP-008 `Draft` 合同，
  **等待用户批准**；本审计不自行改变 baseline、门槛或研究主线（AGENTS.md §8）。

## 7. 是否需要更新 PROJECT_STATUS.md

不需要（计划 §5.6：WP0 是审计，不改当前科研结论；§15：仅代码/测试通过不构成结论更新条件）。
唯一需要用户注意并可能触发状态页改动的是：EXP-008 合同的探针集合修订与
`net_contact` 安全门（0.05 vs 0.08）的统一决定。
