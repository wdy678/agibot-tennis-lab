# P8 连续目标控制：压缩上下文与执行计划

> 更新日期：2026-11-06  
> 项目：`/data/wdy/Projects/agibot_tennis_lab`  
> Python：`/data/wdy/miniconda3/envs/env_isaaclab/bin/python`

## 0. 给接手 AI 的执行指令

这是当前项目的自包含交接文档。先阅读本文和文中列出的关键文件，再行动。

第一轮只做 **P8a 连续 Y 目标的插值基线与快速筛查**：

1. 运行现有回归测试，确认 P7 基线未被破坏。
2. 实现按目标坐标选择/插值参考轨迹，补齐单元测试。
3. 编写并运行 P8a quick screen。
4. 报告逐目标、逐区间结果和失败原因。

在 quick screen 结果出来前，禁止：

- 启动 PPO 或任何长训练；
- 开始完整二维 P8b；
- 覆盖正式 `target_reference_bank.json`；
- 降低 P7/P8 的验收门槛；
- 把只验证固定 X 的 P8a 宣称为完整 P8 通过。

## 1. 已压缩的项目状态

P0-P7 已完成。P4-P6 的接触、合法越网和落点精度都由参考轨迹零残差基线完成，不需要 PPO。P7 最终采用三目标条件参考轨迹库，零残差正式验收通过。

P7 正式评测口径：每个目标、每个 seed 独立运行到收满 200 个完整 episode；seed 为 0/1/2；使用严格合法事件链：

`contact -> near-side bounce -> valid net cross -> far-side bounce -> success`

P7 最终结果：

| 目标 | Legal/Landed | Hit@20cm（seed 0/1/2） | Mean error（seed 0/1/2） |
|---|---:|---:|---:|
| Left | 100% | 70.0% / 71.0% / 74.0% | 0.15168 / 0.14799 / 0.14098 m |
| Center | 100% | 80.0% / 72.5% / 73.5% | 0.14269 / 0.15477 / 0.14972 m |
| Right | 99.5%-100% | 76.0% / 74.0% / 73.5% | 0.15162 / 0.14827 / 0.15709 m |

关键资产：

- P7 报告：`artifacts/drop_serve/p7/p7_final_acceptance_report.md`
- 正式参考库：`artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json`
- 覆盖前备份：`artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.pre_p7_left_optimized.json`
- Left 正式验证：`artifacts/drop_serve/p7/left_ik_final_validation.json`
- 环境测试：`tests/test_drop_serve_env.py`
- 指标测试：`tests/test_serve_metrics.py`
- P7 固定目标评测：`scripts/debug/evaluate_p7_fixed_target.py`
- P7 训练脚本仅作参考：`scripts/mujoco_rl/train_drop_serve_p7.py`

P7 left 的最终物理参数：

- `normal_y = 0.09`
- `normal_z = -0.90`
- `hit_x = +0.04`
- `swing_y = -0.04`
- `t_hit = 0.14`
- `t_post = 0.20`

已知回归基线：`tests/test_drop_serve_env.py` 与 `tests/test_serve_metrics.py` 合计 46 项通过。接手 AI 应重新运行并记录实际结果，不要只引用本文。

## 2. P8 的范围必须拆开

当前三个参考锚点只有横向变化，目标 X 都是约 `2.47 m`。因此 P8 应拆成两个明确阶段。

### P8a：固定 X、连续 Y

- 固定 `target_x = 2.47 m`；
- 目标 Y 在连续区间采样；
- 利用 left/center/right 三个现有锚点做分段插值；
- 先验证参考轨迹方法能否覆盖锚点之间和边缘区域。

P8a 通过只证明“一维横向连续目标控制”，不能代表完整 P8。

### P8b：完整二维连续 X/Y

- X 范围：`[NET_X + 0.20, TABLE_FAR_EDGE_X - 0.20]`；
- Y 范围：`[-0.55, +0.55]`；
- 需要新增不同 X 的可靠参考锚点，建议至少 3x3；
- 在二维锚点库上做双线性或局部插值，再决定是否需要学习。

## 3. 已知实现陷阱

1. **连续目标不能再依赖 `target_idx`。** 当前连续目标可能用 `target_idx=-1`；旧 `_reference_for_env` 会回退到 center，导致所有连续目标共享中心轨迹。P8 必须按 `target_xy` 查找或插值。

2. **固定目标索引必须显式传入。** P7 曾因 fixed target 坐标正确但 reference index 不正确而产生假结果。坐标和参考轨迹选择必须一致。

3. **不要在 ThreadedVecEnv 子环境内做全局 round-robin。** 每个子环境内部 `num_envs=1`，局部计数无法保证跨环境均衡。正式评测应逐目标固定运行；随机训练/评测需在聚合端验证分桶覆盖。

4. **只统计完整 episode。** 不得以固定总步数代替收满 episode。Hit@20cm 的分母是该目标/桶的全部完整 episode，不是 landed 子集。

5. **事件顺序必须严格。** 只有首次合法远侧弹跳可记录落点与发放目标奖励；禁止重复 table contact 奖励和 reward hacking。

6. **候选参考库不得静默 fallback。** 如果指定路径不存在、锚点缺失或 schema 不合法，应立即报错，不得偷偷使用正式库或中心轨迹。

7. **搜索结果聚合必须保留完整参数键。** 过去候选搜索有聚合 key 漏参数的风险；任何缓存、分组和输出都必须包含所有影响轨迹的参数。

## 4. P8 验收口径

以下口径合并了已有两份计划中较严格的要求。除非有新的物理证据，不要临时放宽。

### 4.1 合法发球硬门槛

- contact rate >= 90%
- legal serve rate >= 90%
- far-side landed rate >= 85%
- net contact rate <= 5%
- fall rate < 2%

### 4.2 精度与覆盖

- 训练/插值域 Hit@20cm >= 70%
- 未见目标（held-out）Hit@20cm >= 50%
- overall mean landing error <= 0.20 m
- overall P90 landing error <= 0.25 m
- 所有预定义区域/网格都有足够样本
- 不允许出现 dead region：某个有足够样本的桶完全失效或明显坍缩
- target-vs-landing 的 X/Y 相关性方向必须为正，并报告 Pearson 与 Spearman
- 不能只靠全局平均掩盖单个失败区域

### 4.3 鲁棒性（P8b 后段）

- 标准随机化相对 nominal 的 Hit@20cm 下降不超过 20 个百分点
- 25 ms 控制延迟下 Hit@20cm >= 50%
- 扰动评测必须改变真实释放/控制条件，不能把参考轨迹和扰动一起平移而构成伪鲁棒性

## 5. 分阶段实施计划

### Phase 0：冻结 P7 并建立回归基线

1. 阅读 P7 最终报告和正式 reference bank。
2. 运行：

   ```bash
   /data/wdy/miniconda3/envs/env_isaaclab/bin/python -m pytest \
     tests/test_drop_serve_env.py tests/test_serve_metrics.py -q
   ```

3. 保存当前正式 bank 的哈希或副本信息。
4. 任何后续修改都不得覆盖正式 bank；候选放到新路径。

退出条件：测试通过，P7 资产可复现且正式 bank 未改变。

### Phase 1：实现 P8a 按坐标插值参考轨迹

建议增加明确配置而不是复用含糊布尔开关：

```python
reference_selection_mode = "discrete"       # P7 兼容
# 或 "interpolate_y"                         # P8a
# 或 "bilinear_xy"                          # P8b，后续实现
continuous_target_x = 2.47
continuous_target_y_min = -0.55
continuous_target_y_max = 0.55
```

P8a 插值规则：

- `y in [-0.40, 0.00]`：left 与 center 分段线性插值；
- `y in [0.00, +0.40]`：center 与 right 分段线性插值；
- `[-0.55,-0.40)` 和 `(0.40,0.55]` 暂记为 extrapolation 区域，必须单独报告；
- 对 `q_pre/q_hit/q_post/t_hit/t_post` 逐项插值；
- 每个 episode reset 时缓存该 episode 的目标和参考参数，episode 中不得随状态漂移；
- 老的 `discrete`、`fixed_target_idx` 和 P7 路径行为保持不变。

至少补充这些测试：

- y=-0.40/0/+0.40 时与三个原始锚点逐值一致；
- y=-0.20/+0.20 时得到正确中点；
- 不同连续目标产生不同参考轨迹；
- reset 后 target 与 reference 同步缓存；
- discrete/fixed 模式结果与 P7 一致；
- 缺锚点、非法 schema、错误路径会显式失败；
- 超出配置区间不会被静默夹到 center。

退出条件：新增测试和原有回归全通过，三个锚点的零残差 P7 结果未退化。

### Phase 2：P8a quick screen

新建：`scripts/debug/evaluate_p8_continuous_y.py`

第一轮使用 seed 0，每个目标至少 30 个完整 episode，固定 `x=2.47`，目标 Y：

```text
-0.55, -0.50, -0.45, -0.30, -0.20, -0.10,
+0.10, +0.20, +0.30, +0.45, +0.50, +0.55
```

每个目标必须输出：

- requested target `(x,y)`
- episode count
- contact/legal/landed/net-contact/fall rate
- mean/median/P90 error
- Hit@10/15/20/30cm
- mean/std landing X/Y
- 失败原因计数

同时输出三个聚合区：left interpolation、right interpolation、edge extrapolation。保存逐 episode JSON，不能只有终端摘要。

决策规则：

- 锚点通过、内部插值点通过：进入正式 P8a。
- 内部通过、边缘失败：优先增加 y=+/-0.55 边缘锚点，不要立刻 PPO。
- 锚点通过、中间点失败：增加局部锚点或改用更合适的轨迹参数插值；先查插值几何，不要先加 residual scale。
- 原锚点失败：判为实现回归，停止并修复。

### Phase 3：P8a 正式验收

固定 held-out Y 建议：

```text
-0.50, -0.30, -0.20, +0.20, +0.30, +0.50
```

- seed 0/1/2；
- 每个固定目标每 seed 收满 200 个完整 episode；
- 另做每 seed 至少 500 episodes 的 uniform-Y 评测；
- uniform-Y 至少分 8 个 Y 桶；
- 报告 target_y 与 landing_y 的 Pearson/Spearman 相关性；
- 输出目录：`artifacts/drop_serve/eval/stage5_continuous_targets/p8a_y_only/`。

只有满足第 4 节门槛才能标记 **P8a 通过**。报告标题必须明确 `fixed-X continuous-Y`，不得写成完整 P8。

### Phase 4：构建 P8b 二维锚点库

完整二维控制需要新的 X 锚点。建议最少 3x3：

- X：运行时从桌/网几何计算 `NET_X+0.20`、中间值、`TABLE_FAR_EDGE_X-0.20`；
- Y：`-0.55, 0.00, +0.55`。

要求：

1. 复用 P7 的低维/IK 搜索工具，为每个坐标搜索可行轨迹。
2. 每个候选先做小样本筛查，再做 seed 0/1/2 x 200 episodes 正式固定目标验证。
3. 只有满足合法性和精度门槛的候选才能进入二维 bank。
4. bank 用坐标键或结构化 anchor 列表，不再用 left/center/right index 作为唯一标识。
5. 建议 schema 明确版本、坐标单位、轨迹参数、生成来源和验证摘要。
6. 候选路径应独立，例如：

   `artifacts/drop_serve/p8/candidates/target_reference_bank_3x3.json`

正式 P7 bank 保持只读，直到 P8b 全部验收并人工确认安装。

### Phase 5：二维插值与完整 P8 验收

在验证过的 3x3 bank 上实现双线性或局部单元插值。评测集至少包括：

- 所有锚点；
- 每条边的中点；
- 每个网格 cell 的中心；
- uniform 2D 随机目标；
- 与锚点不重合的 held-out 固定目标。

报告二维 bucket heatmap 数据：count、mean error、P90、Hit@20cm、legal、net、OOB/failure reason，并分别报告 X/Y Pearson 和 Spearman。

输出目录：`artifacts/drop_serve/eval/stage5_continuous_targets/p8b_xy/`。

### Phase 6：只有基线不足时才引入学习

按失败类型处理：

- 锚点本身失败：继续物理/IK/低维参数搜索。
- 锚点通过但插值局部失败：增加局部锚点或改插值，不先 PPO。
- 参考库已覆盖但有系统性小偏差：可考虑监督学习/behavior cloning 学习平滑修正。
- 以上仍不足，才做受约束 residual PPO。

Residual PPO 的保守起点：

- 从零输出 actor 开始；
- `residual_scale = 0.01-0.02 rad`；
- `init_noise_std = 0.005-0.01`；
- `entropy_coef = 0`；
- `learning_rate ~= 1e-5`；
- `clip_param ~= 0.05`；
- `num_learning_epochs = 1`；
- 监控 action norm、KL、每桶指标；
- 每 10 iteration 跑冻结评测；退化即回滚最佳 checkpoint。

禁止从 `residual_scale=0.08/0.12` 或大探索噪声开始，因为当前参考基线已经很强，首要风险是破坏合法发球和已有落点能力。

## 6. 建议的代码/产物清单

优先修改：

- 环境配置中新增显式 reference selection mode；
- 环境内按 episode target_xy 缓存/选择参考轨迹；
- `tests/test_drop_serve_env.py` 增加插值和兼容测试。

优先新建：

- `scripts/debug/evaluate_p8_continuous_y.py`
- `artifacts/drop_serve/eval/stage5_continuous_targets/p8a_y_only/`
- 后续 `artifacts/drop_serve/p8/candidates/`

保持冻结：

- `artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json`
- P7 最终报告和正式评测明细
- P7 原始固定目标评测口径

## 7. 每轮结果报告模板

接手 AI 每轮应返回：

1. 修改了哪些文件及核心行为；
2. 测试命令和实际通过/失败数；
3. 评测命令、seed、每目标 episode 数；
4. per-target/per-bucket 完整指标；
5. 失败原因分布；
6. 与 P7 锚点基线的差异；
7. 产物绝对路径；
8. 基于本文决策规则的下一步；
9. 明确说明是否触碰正式 bank、是否启动训练。

## 8. 交给 AI 的首轮任务原文

可直接复制下面这段作为新会话任务：

> 阅读 `docs/P8_CONTINUOUS_TARGET_HANDOFF.md` 并严格按第 0、Phase 0-2 执行。先复跑 P7 回归；然后实现按 episode `target_xy` 的 `interpolate_y` 参考轨迹选择，保持 discrete/fixed P7 完全兼容并补齐测试；最后运行 P8a quick screen，保存逐 episode JSON 并给出逐目标/逐区间指标和失败原因。结果出来前不要启动 PPO、不要做 P8b、不要覆盖正式 `target_reference_bank.json`。遇到旧实现与文档冲突时先用代码和测试给出证据，再做最小修正。

## 9. 最终完成定义

只有同时满足以下条件，才可宣布完整 P8 完成：

- 二维 X/Y 连续目标，而非仅固定 X；
- 三个 seed 的固定目标、held-out、uniform 评测均完成；
- 合法性、精度、P90、覆盖和相关性全部达标；
- 无 dead region，鲁棒性与延迟测试达标；
- 所有回归测试通过；
- 产物、配置、bank schema 和复现命令归档；
- 若使用学习策略，必须用同一评测口径证明其优于零残差插值基线，且不破坏合法发球。

