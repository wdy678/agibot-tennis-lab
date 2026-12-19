# Baseline 配置裁定表（WP0-D）

```yaml
document_type: baseline_config_adjudication
work_package: WP0-D（EXPLICIT_FEEDBACK_MPC_ROADMAP.md §4.2 WP0-D，交付物见 §4.3 末项）
created: 2026-11-19
decision_owner: user
status: proposal_not_applied
new_simulator_episodes: 0
purpose: 作为 WP2/WP3/WP5/WP6 合同的逐字段冻结输入
```

> 本表只提交对照与建议，**不**把任何候选提升为正式 baseline，也不修改状态页或 cfg 默认值。
> 在 WP2 合同获批前，用户需确认固定中心目标的基准臂及本节全部字段值。

---

## 1. 结论

1. **路线图 §2.1 标记的"配置边界差异"已被证据收口为一个措辞问题，而不是两套互不相容的结果。**
   在全部 46 个记录了该字段的 manifest 中，`swing_speed_ff_gain` **无一例外为 `-2.0`**，
   没有任何归档记录为 `0.0`（复算命令见 §4）。状态页 §2 的"默认补偿：`swing_speed_ff_gain=0.0`"
   描述的是 `drop_serve_cfg.py:174` 的**代码默认值**，不是任何一次采集所用的实验臂。
2. 因此 WP2 起的新实验应冻结 `-2.0` 臂：它与 2 100 条当前哈希（`drop_serve.py = 3b0a1b96…`）
   硬证据同配置，可直接复用为零动作基线；选 `0.0` 需要为基线本身重采（新预算）并且会
   **系统性高估**可观测性（见 §3 的偏差方向论证）。
3. 仍未收口、且必须用户裁定的只有一项：**控制器与标量前馈的组合方式**（MPC 在 `-2.0` 之上叠加，
   还是关掉标量前馈由 MPC 独立承担）。这决定 WP5 的比较臂构成，属研究主线路决策。

---

## 2. 候选臂逐字段对照

| 字段 | 代码默认（未测量） | 静态候选 Top-1（P6 2026-11-13） | 层 A = EXP-006 r4 | 层 B = EXP-008 | **层 C = EXP-009 / R1（当前代码）** |
|---|---|---|---|---|---|
| `swing_speed_ff_gain` | `0.0`（`drop_serve_cfg.py:174`） | `-2.0` | `-2.0` | `-2.0` | **`-2.0`** |
| `swing_speed_ff_nominal` | — | `0.45 m/s` | `0.45` | 继承 cfg | 继承 cfg |
| `release_speed_ff_gain` | `0.0`（`:162`） | 未记录 | `0.0` | `0.0` | `0.0` |
| reference 文件 | — | `center_reference_natural_arm_swingy_n00358_hitx_n00545.json`（`swing_y=-0.0358, hit_x=-0.0545`） | 同一文件 | 同一文件 | **同一文件，SHA256 `17166c30…c246`** |
| `residual_scale` | — | 0（zero residual） | `0.015 rad` | `0.015 rad` | `0.015 rad` |
| `clip_residual` | — | — | `1.0` | `1.0` | `1.0` |
| `residual_gating` | — | — | True | True | True |
| `residual_phase_window` | — | — | — | 四档：`full=None`、`early=[0.10,0.35)`、`middle=[0.35,0.60)`、`late=[0.60,0.85)` | `None`（`full_gate`） |
| 目标 | — | `[2.47, 0.0]` | `[2.47, 0.0]` | `[2.47, 0.0]` | `[2.47, 0.0]` |
| 噪声口径 | cfg 默认：`root_pos/rot_range=0.0`、`root_vel_range=0.01`、`joint_pos_range=0.005`、`joint_vel_range=0.01`、`perturb_joint_init/perturb_ball_pos/perturb_release_time=0.0`（`drop_serve_cfg.py:190-194, 264-266`，hash `eb24371a…`）；释放方差来自真实握持涌现，非注入 | 同 | 同（cfg `edf084bf…`） | 同（cfg `eb24371a…`） | **同（cfg `eb24371a…`）** |
| `num_envs` / 控制频率 | — | 1 / 50 Hz | 1 / 50 Hz | 1 / 50 Hz | 1 / 50 Hz |
| 分母口径 | — | 全部完整 episode | 全部完整 episode | 全部完整 episode | 全部完整 episode（落点回归另报 `landing_coverage`） |
| 场景 XML | — | — | `580d6cb4…23e3` | `580d6cb4…23e3` | **`580d6cb4…23e3`（三层一致）** |
| `drop_serve.py` | `3b0a1b96…9180`（当前） | 早于分层 | `9037123b…d889` | `d190cced…` | **`3b0a1b96…9180`（当前）** |
| 实测结果（pooled） | **未测** | 240 ep：Hit@15 45.0 %、mean 0.186 m、P90 0.363 m、legal 96.7 %、net 4.2 % | 600 ep `zero`：Hit@15 47.67 %、mean 0.17338 m、P90 0.29065 m（EXP-006 表） | 1 120 + 160 ep，四窗口 × 幅度探针（非基线用途） | **900 ep `zero_a`：Hit@15 47.0 %、mean 0.17525 m、P90 0.31486 m、legal 97.33 %、net 2.00 %、landing coverage 97.33 %、`corr(release_speed, land_x) = −0.753`** |
| 独立重复 | — | Top-2 亦存在（更差，已淘汰） | `zero` vs `selector` 对 | `zero_a`/`zero_b` 同流对 | `zero_b`：Hit@15 49.0 %、mean 0.17095 m、net 0.33 %（独立流，2 pp 为偶然，禁止固化为真零构造） |

> 注 1：`zero_residual_baseline_3x200.json`（600 ep，`-2.0` 臂，Hit@15 48.14 %、mean 0.17753 m）是
> PPO 阶段 0 的冻结基线快照，其 `frozen_config` 与本表列一致，可作 WP2 的先验期望区间参考，
> 但它的物理哈希早于层 C，不进入硬证据链。
> 注 2：EXP-006 的 `zero` 与层 C 的 `zero_a` 数值接近是巧合，不是复现证据（不同哈希层）。

---

## 3. 为什么基线臂应取 `-2.0`（含偏差方向论证）

| 论据 | 说明 |
|---|---|
| 与硬证据同配置 | 层 C 是唯一"当前哈希 ∧ 硬证据"的归档族（2 100 条存储 / 1 500 条唯一轨迹，见 `current_physics_archive_inventory.md`），全部在 `-2.0`。选 `0.0` 意味着 WP2 的先验分布、方差与失败模式都不同于已有全部证据。 |
| 可观测性检验更保守 | WP2 要回答"决策状态是否比标量更能预测落点"。在 `-2.0` 臂上，标量前馈已经吃掉 `corr(release_speed, land_x) = −0.75` 的一部分，剩余可预测性属于状态反馈模型 —— 这是更难、更诚实的测试。在 `0.0` 臂上，标量信号仍占主导，完整状态模型会因"重新发现标量效应"而显得很好，从而**系统性高估** MPC 的必要性与可行性。 |
| 不需要新基线预算 | `0.0` 臂在当前哈希下从未测量，采用它必须先花一次 3 seed × N 的基线采样，而这不在路线图 §15 的任何预算里。 |
| 与 G1 门槛连续性 | 恢复 G1 的判据（Hit@15 ≥60 %、mean ≤0.15 m、P90 ≤0.25 m）是在带标量补偿的臂上定义的；换臂会同时改变起点与终点，属"一边改协议一边累计结果"（AGENTS.md §4）。 |

**代价（如实写明）**：`-2.0` 臂把标量前馈固定在执行器里，WP4 的 MPC 只能补偿其残差；
若真实释放方差中被 `-2.0` 过补偿/欠补偿的部分具有状态依赖性，则该依赖被前馈部分吸收，
控制器看到的是被削过的扰动。此点必须在 WP2/WP3 的结论里作为适用范围声明，不得省略。

---

## 4. 待用户裁定的三项

| # | 决策 | 选项 | 建议 |
|---|---|---|---|
| **D-1** | WP2/WP3 的零动作基线臂 | (a) `swing_speed_ff_gain=-2.0, release_speed_ff_gain=0.0` + reference `17166c30…` + 目标 `[2.47,0]` + 层 C 哈希；(b) 代码默认 `0.0/0.0` | **(a)**，理由见 §3 |
| **D-2** | WP5/WP6 的控制器与标量前馈组合 | (a) MPC residual 叠加在 `-2.0` 之上（臂 = FF ∧ MPC）；(b) 关闭 `-2.0`，MPC 独立承担（臂 = MPC only，对照 = `0.0` 零 residual，需另采基线）；(c) WP5 先做 (a)，WP6 前再决定 (b) | **(c)**：先用最小改动验证方向性，(b) 需 `0.0` 基线预算（约 +600 ep），不属路线图 §15 已列总额 |
| **D-3** | 状态页 §2 的措辞修正 | 把"默认补偿：`release_speed_ff_gain=0.0`、`swing_speed_ff_gain=0.0`"改为"代码默认 0.0/0.0；**全部已采实验（46/46 个记录该字段的 manifest）使用 `-2.0`**，正式 baseline 配置以本表 D-1 裁定为准" | 建议采纳，随 WP0-A §7 补丁一并应用 |

---

## 5. 复算命令（任何人可重跑，只读，0 episodes）

```bash
# 1) 全部 manifest 中 swing_speed_ff_gain 的取值分布
python3 - <<'PY'
import json,glob,re,collections
c=collections.Counter()
for p in glob.glob('artifacts/drop_serve/**/manifest.json',recursive=True):
    try: s=json.dumps(json.load(open(p)))
    except Exception: continue
    for v in set(re.findall(r'"swing_speed_ff_gain": (-?[0-9.]+)', s)): c[v]+=1
print(c)          # 期望：{'-2.0': 46}
PY

# 2) 层 C 零臂 pooled 指标
python3 -c "import json; m=json.load(open('artifacts/drop_serve/ppo_center/evaluator_calibration/20261118-2203_EXP-20261118-009_aggregate_recomputed/metrics.json'));
c=m['aggregate']['pooled_conditions']['zero_a'];
print({k:c[k] for k in ['episodes','hit_15cm_rate','mean_error','p90_error','legal_serve_rate','net_contact_rate','landing_coverage','corr_release_speed_vs_land_x']})"

# 3) 哈希与噪声口径
sha256sum source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py \
          source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py \
          artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json \
          deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml
```

## 6. 已测 / 未测

- 已测（只读）：46 个 manifest 的 `swing_speed_ff_gain`；层 B/C 协议字段；EXP-006 r4 formal 子 manifest；
  P6 静态候选 summary；cfg 噪声与 FF 默认值行号；层 C `zero_a`/`zero_b` pooled 指标。
- 未测：`0.0` 臂在当前哈希下的任何性能（无归档）；`residual_phase_window` 之外的门控时序对新决策
  时刻的影响（属 WP1 改动清单 D1–D6，未实施）；22 个 `unknown` 哈希层归档单元中未记录该字段的
  早期 run（多为聚合/日志单元，`current_physics_archive_inventory.md` 已逐项标注 `unknown`）；
  真机。

## 7. 结论标签

- "`-2.0` 是全部当前证据所用的臂"：`Verified`（46/46 manifest 直读，命令可复算）。
- "选 `-2.0` 会让 WP2 的可观测性检验更保守"：`Inferred`（机制论证，未做 0.0 vs −2.0 的直接干预对比）。
- D-1/D-2/D-3 均为待用户裁定项，本文件不构成批准。
