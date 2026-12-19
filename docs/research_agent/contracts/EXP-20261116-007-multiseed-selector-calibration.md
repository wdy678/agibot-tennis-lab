# EXP-007：多 seed 校准能否修复冻结选择器的模型偏移

```yaml
contract_id: EXP-20261116-007
title: 多 seed 配对校准能否让公开观测冻结选择器通过固定中心 P6
status: Approved
created: 2026-11-16
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

EXP-006 已证明一次性冻结选择器有真实改善，但没有通过相对 Hit@15 和绝对 P6 门。主要问题是否是单开发 seed 的模型校准/分布外偏移，而不是 `0.015 rad`、从 gate 首开保持到首次拍球接触的控制权限本身不足？

## 2. 假设与机制

- 假设：使用多 seed、逐条件配对的开发数据，并对范围外观测保守回退，可让 held-out Hit@15 增益达到 `>=10pp`，同时保留 `>=0.02m` 的 mean-error 改善。
- 机制：EXP-006 正式数据中 24.5% episode 至少一个特征超出开发范围；预测误差相对实际平均偏乐观 `0.0848m`，校准 MAE 为 `0.0986m`。单 seed 线性 action-effect 模型在新 seed 上发生偏移。
- 推翻条件：多 seed leave-one-seed-out 开发门仍失败，或新 held-out 正式验证仍无法同时通过相对门和 P6 绝对门。

## 3. 结论边界

- 能回答：在相同参考轨迹、动作预算和首开观测下，增加多 seed 校准是否足以修复 EXP-006 的模型偏移。
- 不能回答：PPO、连续动作、多目标、延迟、sim2sim 或真机效果。
- 适用范围：MuJoCo、physical grasp、固定中心 `[2.47, 0]`、8D selector input、一次性 7D 离散 residual action、每关节绝对上限 `0.015rad`、从 gate 首开保持到首次拍球接触。该物理窗口在 EXP-006 正式数据中实际为 5–7 个 policy call，不人为固定成 6。

## 4. 冻结 baseline

- 对照：EXP-006 r4 zero 与原冻结 selector。
- 正式证据：`artifacts/drop_serve/ppo_center/frozen_selector_validation/20261116-174517_EXP-20261116-006_independent_validation_r4/`。
- reference：`center_reference_natural_arm_swingy_n00358_hitx_n00545.json`。
- `swing_speed_ff_gain=-2.0`，nominal release speed `0.45m/s`。
- 物理、抓握/释放、事件链、噪声、目标、分母和 P6 门槛全部沿用 EXP-006。
- EXP-006 的 model/spec/source SHA 作为原始对照保存，不覆盖。
- Git 不可用时，所有关键代码、场景、reference、model/spec 记录 SHA256。

## 5. 变量设计

### 对照组

- zero residual；
- EXP-006 冻结线性 selector，仅用于开发 OOF 对照，不再重复宣称独立结果。

### 干预组

只允许一个预注册的“保守多 seed selector”。以下数学定义在任何新开发数据生成前冻结：

- 输入仍为公开 first-open 8D `[20:26,31,48]`；
- 候选动作和动作预算与 EXP-006 完全相同；
- 对每个训练子集先按特征逐维标准化 `z=(x-mean)/scale`，`scale<1e-9` 置 1；所有 scaler 只由训练 seed 拟合；
- baseline design matrix 固定为 `[1, z_i, z_i*z_j (i<=j)]`，共 45 列；每个关节的 action-effect design 固定为 `[a, a^2, a*z_i (i=0..7)]`，共 10 列，三关节分别拟合；intercept 不惩罚，其余系数使用 `alpha=1e-2` 的 ridge；
- `a=0` 的 effect 严格为零；缺少有效落点的 pair 不进入该项拟合，但仍保留在安全率和 Hit 分母中；
- 不进行看结果后的超参搜索：`alpha=1e-2`、不确定性权重 `lambda=1.0`、fallback 收益阈值 `0.01m` 和所有 tie-break 均在本合同中固定；LOSO 只用于无泄漏 OOF，不用于选择超参；
- 每个开发 seed 外层留一：模型只用其余两个 seed 拟合，预测被留出的 40 个 pair；三折 OOF 只用于预门；预门通过后才用三个开发 seed 全量 refit 最终模型；
- 对训练集内每个 seed 做一次 leave-one-seed-out 校准；候选 `c` 的不确定性固定为所有有效配对上的 gain 残差 RMSE：`u_c=sqrt(mean((actual_gain_c-predicted_gain_c)^2))`，其中 gain 均相对同 episode 的 zero 定义，`u_zero=0`；保守 gain 固定为 `predicted_gain_c-lambda*u_c`；任一 OOD 特征或最佳非零 gain `<0.01m` 时回退 zero；
- 候选先按 conservative gain 最大选择，再按 `predicted_error`、候选 label 字典序 tie-break；zero 永远是合法 fallback。
- 任一特征超出开发范围，或预测最优动作相对 zero 的保守收益不足 `0.01m`，固定回退 zero；
- 每 episode 首次开窗选择一次；动作按 EXP-006 相同语义保持至 gate 因首次拍球接触关闭，之后强制为零，禁止后续更新。不得把自然的 5–7 call 窗口差异判成协议错误。

### 保持不变

reference、物理场景、PD、控制频率、release feedforward、目标、扰动、事件链、Hit 分母、正式 seed 选择规则和验收门槛均不变。

## 6. 数据与样本

### 开发数据

- 复用 EXP-006 开发 seed `20261116` 的 18 条件 × 40 episode；
- 新增开发 seed `63001`、`63002`，各 18 条件 × 40 episode；
- 新增共 1440 episode；按 seed 留一交叉验证；所有条件共享同 seed 的 reset 序列并核对 first-open observation 配对；
- EXP-006 正式 seed `61006/61007/61008` 只作失败诊断，不进入拟合、超参选择或 OOF 门；EXP-007 正式 seed `61009/61010/61011` 和正式 smoke seed `63003` 同样禁止进入开发输入。

### 正式数据

- 仅开发门通过后封存 model/spec/hash；
- smoke seed `63003`：zero/selector 各 2 episode，只验协议；
- 新 held-out seeds `61009/61010/61011`：zero/selector 各 200 episode，共 1200；每桶独立进程。

Hit@K 分母为全部完整 episode；mean/P90 使用有效落点子集并报告 coverage。缺桶、少于 200 或配对失败直接判协议无效。

## 7. 指标与验收

### 开发 OOF 预门

- 相对 zero：Hit@15 `>=+10pp`，aggregate mean error `<=-0.02m`；
- Contact `>=95%`、Legal `>=90%`、Net `<=5%`；
- 三个 held-out development seed 中至少 2 个同时改善 Hit@15 与 mean；
- OOD 回退率、预测校准 MAE 和每候选安全性必须按 seed 与 pooled 报告。

### 正式硬门

沿用 EXP-006，不降低：

- selector pooled：Contact `>=95%`、Legal `>=90%`、Net `<=5%`、Hit@15 `>=60%`、mean `<=0.15m`、P90 `<=0.25m`；
- 至少 2/3 seed 六项全过，其余 seed 至少过安全门；
- relative：pooled Hit@15 `>=+10pp`、aggregate mean `<=-0.02m`；
- 10,000 次 paired bootstrap，固定 `numpy` seed `62007`，episode-pair 重采样，CI 为线性 percentile `[2.5,97.5]`；两项改善 CI 必须排除 0；
- 至少 2/3 seed 同向改善；任一 seed `ΔHit@15 >= -5pp` 且 `Δmean_error <= +0.01m`；selector 每 seed 与 pooled Contact `>=95%`、Legal `>=90%`、Net `<=5%`；pooled coverage 降幅 `<=5pp`。

### 辅助诊断

P90/max error、failure reason、候选选择频率、OOD/zero-fallback 率、预测偏差/MAE、release-speed 分箱表现。辅助指标不得替代硬门。

## 8. 执行阶段与预算

1. 静态检查：特征隔离、模型确定性、回退、动作门控、分母与 hash。
2. Smoke：新开发 seed `63001/63002` 各 18 条件 × 1 episode，共 36；仅作协议 smoke，不进入 OOF。
3. 开发矩阵：新增 1440 episode；完成固定 LOSO 后执行预门。
4. 正式 smoke：4 episode。
5. 正式验证：预门通过后最多 1200 episode。

- 新预算上限：2698 episode（36 smoke + 1440 新开发矩阵 + 4 正式 smoke + 1200 正式）；既有 legacy seed `20261116` 的 720 episode 是已封存输入，不重复运行、不计入新预算；CPU wall-clock 180 分钟。
- NaN/Inf、hash 漂移、配对失败、窗外动作、开发预门失败立即停止。
- 开发预门未通过时禁止启动正式验证。

## 9. 判读分支

- `calibration_and_p6_pass`：相对门与绝对 P6 均通过；可提议更新 G1，仍不自动进入 PPO/P7。
- `calibration_relative_only`：相对门通过、P6 失败；说明控制信号有效但离散预算/候选不足，下一合同研究动作集合，不上 PPO。
- `calibration_failed`：开发 OOF 或正式相对门失败；停止当前一次性离散 selector，回到决策时刻/控制权限问题。
- `unsafe`：安全门失败；停止控制器。
- `protocol_invalid`：覆盖、配对或哈希失败；修协议并新 run，旧样本不混入。

## 10. 允许和禁止

### 允许

- 新建 EXP-007 专用 collector、selector、worker、聚合器和测试；
- 新 run 目录、严格 JSON、原始逐 episode/decision 证据；
- 在开发数据内做预注册的 leave-one-seed-out 参数选择。

### 禁止

- 禁止使用 EXP-006 正式 seed 拟合或选参；
- 禁止 PPO、BC、神经网络、在线更新、扩大 residual、改变 reference/物理/评测门槛；
- 禁止在看到新正式结果后改模型、seed、回退阈值或 bootstrap 口径；
- 禁止自动进入 P7/P8/真机。

## 11. 交付物

manifest、逐 episode 与逐 decision 原始 JSON、开发 OOF、sealed model/spec/hash、正式 pooled metrics、bootstrap、run.log、report，以及对 `PROJECT_STATUS.md` 的建议更新。

## 12. 批准记录

- 用户批准原话：`继续`
- 批准日期：2026-11-16
- 批准范围：按本合同执行静态检查、smoke、新增两个开发 seed 的 1440 episodes、开发 OOF 预门；仅当预门通过时，继续正式 smoke 与三个新 held-out seed 共 1200 episodes。
- 明确不含：PPO、扩大动作预算、多目标、连续目标、真机、降低门槛或使用 EXP-006 正式 seed 拟合/选参。

## 13. 协议勘误记录

- 勘误日期：2026-11-16
- 勘误内容：冻结二阶 ridge design matrix、`alpha=1e-2`、`lambda=1.0`、候选级 LOSO gain-residual RMSE、`gain<0.01m` fallback、LOSO fit/refit 顺序、bootstrap seed `62007`、严重退化阈值和 2698 episode 新预算；明确动作窗口沿用 EXP-006 的 gate-open 到首次接触语义，实际允许 5–7 policy call，不改为固定 6 步。
- 勘误前已运行的 63001/63002 各 18×1 smoke 仅用于证明仿真 collector 的逐条件配对、first-open 记录和严格 JSON 路径；它占用且仅占用本合同的 36-episode smoke 预算。该目录标记为 `Invalidated`，其 episode 不进入 EXP-007 拟合、OOF、模型选择或正式结论；冻结后 collector 包装、manifest 和 hash 路径由静态/合成测试覆盖，不重复消耗仿真 episode。
