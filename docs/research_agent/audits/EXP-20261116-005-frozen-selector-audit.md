# EXP-20261116-005 frozen selector 独立审计清单

```yaml
audit_role: independent_acceptance
source_contract: EXP-20261116-005
status: Static acceptance passed; blocked pending observable pre-gate and smoke
decision_scope: 是否允许进入独立 seed 3x200 正式验证
```

## 1. 当前审计结论

`Blocked`。现有开发 OOF 使用：

```text
release_position[3] + release_velocity[3] + release_time[1]
```

这不是当前 50D policy observation 在释放时完整可得的输入。EXP-006 已批准并冻结的在线可用输入是：

```text
obs[20:23]  racket-frame ball relative position
obs[23:26]  racket-frame ball relative velocity
obs[31]     strike phase
obs[48]     confirmed release speed magnitude
obs[49]     residual authority gate
```

因此，不能用已有 OOF 系数直接进入独立 seed 验证。必须在 `obs[49]` 首次从 0 变为 1 时捕获并冻结 `obs[20:26] + obs[31] + obs[48]`，重新收集开发数据并重做 grouped OOF。现有 episode JSON 缺少释放时的 racket frame/pose，不能从 world-frame release record 无损反算这组 deployable features。

## 2. 数据来源与哈希验收

- [ ] 开发数据来自一个明确、不可覆盖的 run 目录。
- [ ] manifest 记录源 `episodes.json` 的 SHA256；加载时实际重算并强制匹配。
- [ ] frozen model 记录训练脚本、合同、reference、场景、环境实现、feature schema 和源数据 SHA256。
- [ ] 加载 frozen model 时重新校验模型文件内声明的 source hash，而非只相信路径或 manifest 文本。
- [ ] 条件集合严格等于预注册动作集；每桶 episode 数齐全，episode index 无重复或缺失。
- [ ] selector 不读取独立验证 run 的任何结果来更新 scaler、回归系数、候选集合、阈值或 tie-break。
- [ ] 开发、模型冻结和独立验证使用不同 run ID；禁止覆盖历史产物。

## 3. OOF 与潜在泄漏验收

- [ ] 同一 episode index 的所有 action conditions 始终落在同一 fold。
- [ ] 每折 scaler、baseline model、effect model 只用训练 indices 拟合。
- [ ] 每折安全候选只由训练 indices 的完整 episode 结果决定。
- [ ] 测试 fold 的 landing、legal、net、failure reason 不参与动作打分或候选筛选。
- [ ] 动作选择仅依赖该测试 episode 在 gate 首次开放时冻结的 8D deployable feature。
- [ ] tie-break 规则预先固定且确定性；不能根据测试结果事后改变。
- [ ] OOF Hit@K 以全部完整 episode 为分母；Mean/P90 只在有效落点子集并同时报告 coverage。
- [ ] OOF 的结果只标为开发证据；不能替代独立 seed。

## 4. Frozen selector 设计验收

- [ ] 用全部开发数据重新拟合 scaler/base/effect model，但候选集合先按开发数据的预注册安全门筛选。
- [ ] frozen artifact 明确保存 feature indices、顺序、坐标系、单位和 dtype。
- [ ] frozen artifact 明确保存 action label 到 7D residual action 的映射、`residual_scale=0.015` 和动作边界。
- [ ] 目标坐标、ridge alpha、候选安全门和 tie-break 全部冻结。
- [ ] 对非有限输入、维度错误、hash 不匹配、未知 candidate 采取 fail-closed，不得静默回退为另一模型。
- [ ] 超出开发 feature 分布的处理预先定义并记录；不得使用当前 episode 的未来落点判断是否回退。
- [ ] `zero_a` 始终是候选和安全 fallback。

## 5. 在线时序与动作冻结验收

- [ ] release 之前输出严格为零。
- [ ] 只在 `obs[49]` 首次 0→1 时读取一次 `obs[20:26] + obs[31] + obs[48]`。
- [ ] 同一 episode 的 condition/action 在首次 gate-open 后冻结，不随之后球状态重新选择。
- [ ] gate 开放期间输出同一恒定 7D residual；首次拍球接触后由 gate 强制归零。
- [ ] episode reset 清空缓存；并行环境分别缓存，不能跨 env 或跨 episode 污染。
- [ ] selector 不读取 `landing_xy`、`landing_error`、serve state 结果、failure reason、episode index 或 seed 作为输入。
- [ ] 记录每个 episode 的 frozen feature、selected condition、7D action、选择时间和 model hash，供正式验收复算。

## 6. 候选安全验收

- [ ] 开发安全筛选口径：Contact >=95%、Legal >=90%、Net <=5%，全部完整 episode 分母。
- [ ] 不安全动作不出现在 frozen candidate set，即使某一 OOF fold 曾偶然通过。
- [ ] 独立验证除 selector 组外保留完全相同物理和 episode 预算的 zero-residual 对照。
- [ ] 3x200 前先做静态/合成测试、2 episode pairing smoke、短 quick screen。
- [ ] smoke/quick 发现 gate 泄漏、动作变化、hash 漂移、NaN/Inf 或安全门异常立即停止。

## 7. 独立 seed 3x200 的准入条件

只有以下全部满足才允许：

1. 8D deployable features 的新开发 OOF 仍达到合同的相对增益门；
2. frozen selector artifact 与源开发数据的 SHA256 可复核；
3. 单元测试证明没有未来信息且动作在 release 时只选择一次；
4. smoke 和 quick screen 通过安全门；
5. 新的独立 seed 正式验证合同明确对照、seed、预算、停止条件和验收口径；
6. 用户批准该 3x200 正式预算。

在此之前，EXP-005 现有 `predictive_gain` 仅适用于不可直接部署的开发特征，不能作为在线 selector 或独立验证的准入证据。

## 8. 2026-11-16 实现审查结果

审查对象：

- `scripts/mujoco_rl/frozen_center_residual_selector.py`
- `tests/test_frozen_center_residual_selector.py`
- `docs/research_agent/contracts/EXP-20261116-006-center-frozen-selector-independent-validation.md`

### 已满足

- runtime selector 只接收 50D public policy tensor，没有 env 引用。
- 实际拟合和 runtime 特征均为批准的 8D
  `obs[20:26] + obs[31] + obs[48]`；`obs[49]` 只检测 gate。
- 第一次 gate-open 选择一次，gate 持续开放时保持同一动作；gate 关闭时输出零。
- 对 future-label extras 和非特征 observation 通道的修改不影响动作。
- 开发 collector 已覆盖完整 18 条件，并要求每条件的 first-open 50D
  observation 与 `zero_a` 按 episode 完全配对。
- grouped OOF 的 scaler、baseline/effect 回归和安全候选筛选均只使用各折
  train indices；test-fold outcome 只在选定动作后用于计分。
- 最终拟合已要求 OOF artifact 通过、开发 seed/每桶数为 `20261116/40`、
  候选集合严格等于 EXP-006 冻结列表，并生成 model/spec 两个产物。
- model/spec loader 已实现维度、finite、候选动作映射、模型文件 hash 和
  全部声明 source hash 的 fail-closed 检查。
- formal worker 已要求 CLI model/spec 双 hash，zero/selector decision records
  统一记录 sealed model file hash。
- 独立 formal aggregator 已实现六桶 raw 覆盖/hash/schema 检查、逐 episode
  first-open observation 和 release-event 配对、sealed model 预测复算、per-seed/
  pooled raw 指标重算、固定 `seed=62006` 的 10,000 次 paired bootstrap，以及
  EXP-006 绝对/相对判读分支；它不使用 worker summary 形成性能结论。
- OOF artifact 在最终聚合前会从 development raw 确定性重算并逐字段比对，
  不能再靠伪造的 passing summary 通过。
- selector、worker、aggregator 与 EXP-005 多幅度测试共 `23 passed`；新增实现
  文件静态编译通过。

### 阻断项

1. 批准的 8D 开发数据 18×40 尚未实际生成和验收，observable OOF 预门尚无原始
   证据；因此 selector model/spec 也尚未封存。代码就绪不等于预门通过。
2. 开发预门通过并封存 model/spec 后，仍必须先执行合同规定的非正式 seed `61005`、每组 2
   episode pairing smoke；smoke 通过前不得启动正式 seed。
3. 正式验证完成后仍需验收每个 worker manifest 的实际命令/seed/hash、六桶原始
   覆盖、配对证据和 aggregator 产物；只有最终分支及原始证据通过，才能更新状态页。

### 准入决定

`DO NOT START 3x200`。静态准入已通过；下一步按批准合同运行开发可观测
720-episode OOF 预门、封存 model/spec，再做 2+2 pairing smoke。
只有预门原始证据和 smoke 均经独立复核通过，才能启动正式独立 seed 验证。
