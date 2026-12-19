# R1 `near_b` 逐 episode 事件链审计（WP0-B）

> **本审计是对不沿用数据的仪器性复核，不改变 `EXP-20261118-009-R1` 的 `protocol_invalid` 判读。**
> R1 的门 10（`near_b` 触网率 5.67 % > 5 %）与门 11（有效配对覆盖 0.9433 < 0.95）失败结论**保持原样**；
> 本文件只回答一个问题：**那 17 次 `near_b` 触网是真实测量，还是记账产物**。
>
> 执行方式：纯确定性复算、完全离线、只读盘、**0 新仿真 episode**。
> 未修改 `drop_serve.py`、`drop_serve_cfg.py`、任何 manifest / `episodes.json` / 既有报告；
> 未向 `paired_sensitivity/` 写入任何字节。

```yaml
audit_role: independent_acceptance
work_package: WP0-B（near_b 逐 episode 事件链审计）
source_contract: EXP-20261118-009-R1
run_under_audit: 20261118-2307_EXP-20261118-009-R1_formal
replicate_under_audit: 20261118-2330_EXP-20261118-009-R1_aggregate
cross_reference_run: EXP-20261118-009（20261118-1910_EXP-20261118-009_formal，900 集独立标定跑）
new_simulator_episodes: 0
records_read: 2100   # R1 1200 + EXP-009 900
git_available: false  # 由 R1 / EXP-009 manifest 自身记录，非本审计补充
conclusion_label: Supported（严格限定在本探针 / 本配置 / 本哈希组合 / 本窗口 / 本幅值）
```

---

## 1. 结论

- 合同：WP0-B（`EXPLICIT_FEEDBACK_MPC_ROADMAP.md` §4.2，行 133–146）。
- run ID：`20261118-2307_EXP-20261118-009-R1_formal`（+ `..._R1_aggregate`、EXP-20261118-009 formal）。
- 一句话结果：**17 次 `near_b` 触网在逐 episode 原始事件链上完全自洽**——0 条不变量违背（L1–L13）、0 条半记录、12/12 桶 × 恰好 100 集、分母为全部完整 episode、同索引配对 100 % 位级一致、17 = 4（双臂同集）+ 13（仅 `near_b`）且与 `zero_a` 的 6 = 4 + 2 交叉核对成立、每个计数与 `metrics.json` 报告值差为 `0.0`。
- 命中的判读分支：WP0-B 分支 1（**触网计数可信 → 该探针安全退化维持 `Supported`**）。分支 2（"触网计数不可信、安全门失败判定本身存疑"）**未触发**。
- 结论标签：`Supported`。措辞上限：**"`near_b` roll 探针在该配置（中心目标 `[2.47, 0.0]`、该 scene / `drop_serve.py` / reference 哈希组合、`full_gate` 窗口、−0.0075 rad）下安全退化"**。
  **不得**升级为"roll 关节不安全"或任何通用关节 / 通用幅值结论。

---

## 2. 实际执行

| 项目 | 内容 |
|---|---|
| 实际命令 | `python3 scripts/mujoco_rl/audit_r1_near_b_event_chain.py`（默认路径即产出本审计 JSON，无需参数） |
| 脚本 | `/data/wdy/Projects/agibot_tennis_lab/scripts/mujoco_rl/audit_r1_near_b_event_chain.py`（新建，只读输入） |
| 输出 JSON | `/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/research_inventory/r1_near_b_event_audit/event_chain_audit.json`（新建目录，290 022 B） |
| 生成时间 | `2026-11-19T01:35:32+00:00` |
| Python | 3.12.3，**仅标准库**（`json` / `hashlib` / `statistics` 级别的自实现 mean 与线性插值百分位）；本次复算不需要 numpy/torch/mujoco |
| 依赖环境差异 | 原运行环境为 numpy 1.26 / torch 2.7 / mujoco 3.1.6；本审计是**纯离线 JSON 复算**，不加载任何仿真依赖，因此该差异不影响任何计数 |
| 代码哈希层 | 见 §7 表：EXP-009 与 R1 的 6 个物理相关键（`drop_serve.py`、`drop_serve_cfg.py`、`base_env.py`、`adapters.py`、scene XML、reference JSON）**SHA256 全等** |
| Git | `git_available=false`（R1 与 EXP-009 manifest 均如此记录），因此以 manifest SHA256 作为唯一代码指纹链 |
| 覆盖保护 | 脚本 fail-closed：输出必须位于 `artifacts/drop_serve/research_inventory/` 前缀下、路径不得含 `paired_sensitivity` / `evaluator_calibration`、目标文件已存在即拒绝写入 |
| 相对合同的偏差 | 无。未新增 episode、未改条件、未改分母、未重跑任何仿真 |

---

## 3. 覆盖

| 项目 | 合同要求 | 实际复算 | 结果 |
|---|---:|---:|---|
| 条件（臂）数 | 4（`zero_a`/`zero_c`/`near_a`/`near_b`） | 4，与 manifest 条件名严格一致 | 通过 |
| seed 数 | 3（64101/64102/64103） | 3 | 通过 |
| 桶数 | 12 | 12（`buckets_found == buckets_expected`） | 通过 |
| 每桶 episode | 恰好 100 | 12 × 100，`all_buckets_exactly_100 = true` | 通过 |
| 完整 episode 总数 | 1200 | 实际记录 1200；manifest 求和 1200；aggregate `declared_episode_total` 1200；aggregate `raw_episode_count` 1200 | 通过（声明 = 实际） |
| 缺失桶 | 0 | 0 | 通过 |
| 分母口径 | 全部完整 episode（非 landed 子集） | 所有 rate 的分母 = 100 / 300；landed 子集另写 `landing_coverage` | 通过 |
| EXP-009 交叉参照 | 3 seed × 3 条件 × 100 = 900 | 900 条全部读取（`zero_a`/`zero_b`/`positive_late`） | 通过 |

---

## 4. 八项必做复算逐条结果

| # | 复算项 | 判据 | 复算结果 | 判定 |
|---|---|---|---|---|
| 1 | `net_contact` 总数与逐 seed（所有条件） | 逐 seed 计数 + 全部完整 ep 分母，且与报告一致 | `near_b` **17** = 6/5/6（seed 64101/64102/64103）；`zero_a` 6 = 1/4/1；`zero_c` 6 = 1/4/1；`near_a` 4 = 2/1/1。分母恒为 100/桶、300/池 | **自洽** |
| 2 | `failure_reason` 分布（条件 × seed，分母 = 全部完整 ep） | 每桶分布求和 = 100 | 池化：`near_b` `<none>` 248 / `target_miss` 40 / `hit_net` 10 / `landed_out_of_table` 2（=300）；`zero_a`、`zero_c` 各 256/36/5/3；`near_a` 248/50/1/1 | **自洽** |
| 3 | `net_cross` / `legal_serve` / `landed` / `far_side_bounce` 一致性矩阵 + 矛盾组合计数与 episode 索引 | L1–L13 违背记录数 = 0 | 16 种四元组中**仅 3 种**出现：`1/1/1/1`（292/292/298/288 per 臂）、`0/0/0/0`（5/5/2/12）、`1/0/0/0`（3/3/0/0）。**矛盾组合 0 条**；R1 违背记录 **0 / 1200**，EXP-009 违背记录 **0 / 900** | **自洽** |
| 4 | 触网 episode 的半记录 / 状态机矛盾（缺失字段、−1/NaN/0.0 哨兵、终止原因与字段不匹配） | `finding_record_total = 0` | **0 条**。`landing_xy=[NaN,NaN]`、`landing_error=null`、`target_idx=-1` 经代码定位（`drop_serve.py:984-985 / 1308-1310 / 1420`）证明为**设计内哨兵**，单列计数而不算半记录：`near_b` 12 + 12 + 300。17 条触网记录的 `failure_reason` × `serve_state` 组合全部落在 `{hit_net,2}`(10)、`{landed_out_of_table,2}`(2)、`{"",4}`(4)、`{target_miss,4}`(1) 四个合法组合内 | **自洽** |
| 5 | `near_b` 与 `zero_a` 同索引事件差（用 release 位置 / 速度 / 时间三字段严格相等验证配对合法性；触网发生在哪一侧） | `misaligned_pair_count = 0` 且三字段位级一致 | 9 个"臂 × seed"配对（3 臂 × 3 seed）× 100 索引 = 900 对：`release_time`/`release_position`/`release_velocity` 的 `max_release_delta` **全为 0.0**，**900/900 位级相同**。触网侧别：双臂同集 **4**、仅 `near_b` **13**、仅 `zero_a` **2** → 17 = 4+13、6 = 4+2、超额 +11 = 13−2 交叉核对成立 | **自洽** |
| 6 | 17 次触网中多少直接导致非法 / 未落台（区分触网仍合法落台 / 触网且 legal=0 / 触网且未落台） | 三分支求和 = 17 且与 legal 计数闭合 | 触网仍 `legal_serve=1` 且落台 **5**；触网且 `legal_serve=0` **12**；触网且未落台 **12**（与非法集完全同集：4/4/4 → `[4,10,31,74]`、`[3,43,53,88]`、`[19,41,42,84]`）。这 12 条 `net_cross=false` 且 `serve_state=2`，即链**恰好停在过网门之前**；"过网但未远端弹起"= 0、"远端弹起却仍非法"= 0、"首跳在远端"= 0、"二次跳在近端"= 0。12 条中 **9 条**的配对 `zero_a` 同集是合法的 | **自洽** |
| 7 | 重复 episode / 错误分母 | 桶内全字段重复组 = 0；跨 seed 重复 = 0；分母声明 = 实际 | 全字段（canonical JSON）**重复组 0**（桶内与跨 seed 均为 0）；仅"8 事件字段签名"层面存在重复组（如 `near_b` 64101 `[4,10,31]`、64103 `[19,41,42,84]`），但其 `release_*` / `prestrike_*` 状态互不相同 → 是链型复用而非重复记录。分母：声明 1200 = 实际 1200；无 landed 子集混用 | **自洽** |
| 8 | 覆盖（seed × 条件桶 12/12 齐全、每桶恰好 100） | `buckets_expected = buckets_found = 12` 且每桶 100 | 见 §3：12/12 桶齐全，每桶恰 100，条件名与 manifest 严格一致 | **自洽** |

**报告值 vs 复算值（V7）**：12 个桶 + 4 个池化条件下，`net_contact_rate`、`legal_serve_rate`、`landed_rate`、`net_cross_rate`、`hit_15cm_rate`、`mean_error`、`p90_error`、`landing_coverage`、`episodes` 的 `abs_diff` 全为 **0.0**，`mismatching_fields` 为空。
诚实记录的限制：producing script 的 `seed_metrics.json` 只存**率**不存**计数**，故 `net_contact_episodes` 等计数字段在报告侧为 `null`、记为"不可比"，未当作违背（JSON 中 `note: "producing script stored rates only, not counts"`）。

---

## 5. 逐 seed、逐条件结果

### 5.1 触网计数与分母

| 条件 | 64101 | 64102 | 64103 | 池化 | 分母（每 seed / 池化） | 池化率 |
|---|---:|---:|---:|---:|---:|---:|
| `zero_a` | 1 | 4 | 1 | 6 | 100 / 300 | 0.0200 |
| `zero_c` | 1 | 4 | 1 | 6 | 100 / 300 | 0.0200 |
| `near_a` | 2 | 1 | 1 | 4 | 100 / 300 | 0.0133 |
| `near_b` | 6 | 5 | 6 | **17** | 100 / 300 | **0.0567** |

`near_b` 逐 seed 率 0.06 / 0.05 / 0.06（报告值完全相同）；64102 恰为 0.05（未严格破线），破线的是 64101 与 64103 —— 与 R1 报告"2/3 seed 破线"一致。

触网 episode 索引（`near_b`）：64101 `[4,10,31,59,74,77]`、64102 `[3,14,43,53,88]`、64103 `[8,16,19,41,42,84]`。
`zero_a` / `zero_c` 触网索引：64101 `[67]`、64102 `[3,30,43,53]`、64103 `[19]`。

### 5.2 事件计数（每桶 100 集）

| seed | 臂 | contact | near_side_bounce | net_cross | far_side_bounce | net_contact | landed | legal_serve | success |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64101 | `zero_a` | 100 | 100 | 99 | 99 | 1 | 99 | 99 | 85 |
| 64101 | `zero_c` | 100 | 100 | 99 | 99 | 1 | 99 | 99 | 85 |
| 64101 | `near_a` | 100 | 100 | 99 | 99 | 2 | 99 | 99 | 83 |
| 64101 | `near_b` | 100 | 100 | 96 | 96 | 6 | 96 | 96 | 84 |
| 64102 | `zero_a` | 100 | 100 | 96 | 95 | 4 | 95 | 95 | 81 |
| 64102 | `zero_c` | 100 | 100 | 96 | 95 | 4 | 95 | 95 | 81 |
| 64102 | `near_a` | 100 | 100 | 99 | 99 | 1 | 99 | 99 | 81 |
| 64102 | `near_b` | 100 | 100 | 96 | 96 | 5 | 96 | 96 | 83 |
| 64103 | `zero_a` | 100 | 100 | 100 | 98 | 1 | 98 | 98 | 90 |
| 64103 | `zero_c` | 100 | 100 | 100 | 98 | 1 | 98 | 98 | 90 |
| 64103 | `near_a` | 100 | 100 | 100 | 100 | 1 | 100 | 100 | 84 |
| 64103 | `near_b` | 100 | 100 | 96 | 96 | 6 | 96 | 96 | 81 |

注：`zero_a` 64102 出现 `net_cross=96 > far_side_bounce=95`，对应链型 `1/0/0/0`（过网后未远端弹起），由 `drop_serve.py:1302-1321` 的 state 3→4 分支决定，属正常分支而非矛盾。

### 5.3 逐 seed 触网归因（`near_b`）

| seed | 触网 | 触网且合法 | 触网且非法 | 触网且未落台 | `serve_state` | 原因拆分 | 其中配对 `zero_a` 合法 |
|---|---:|---:|---:|---:|---|---|---:|
| 64101 | 6 | 2 | 4 | 4 | 2:4 / 4:2 | hit_net 3、`landed_out_of_table` 1、`""` 2 | 4 |
| 64102 | 5 | 1 | 4 | 4 | 2:4 / 4:1 | hit_net 3、`landed_out_of_table` 1、`""` 1 | 1 |
| 64103 | 6 | 2 | 4 | 4 | 2:4 / 4:2 | hit_net 4、`target_miss` 1、`""` 1 | 4 |
| 池化 | **17** | **5** | **12** | **12** | 2:12 / 4:5 | hit_net 10、`landed_out_of_table` 2、`""` 4、`target_miss` 1 | **9** |

`arithmetic_self_check_legal_plus_illegal`（5 + 12 = 17）与 `arithmetic_self_check_illegal_cause_split`（10 + 2 = 12）均为 `true`。
legal 闭合：`zero_a` 292 → `near_b` 288，配对翻转 `ref_legal→cand_illegal = 9`、`ref_illegal→cand_legal = 5`，净 −4，与计数一致。

### 5.4 逐桶重复记录普查

| 臂 | seed | 全字段重复组 | 事件签名重复组（索引） |
|---|---|---:|---|
| `near_b` | 64101 | 0 | 1 组：`[4,10,31]` |
| `near_b` | 64102 | 0 | 1 组：`[43,53,88]` |
| `near_b` | 64103 | 0 | 1 组：`[19,41,42,84]` |
| `zero_a` / `zero_c` | 64102 | 0 | 1 组：`[3,30,53]` |
| `zero_a` / `zero_c` | 64103 | 0 | 1 组：`[70,90]` |
| `zero_a` / `zero_c` | 64101 | 0 | 0 |
| `near_a` | 全部 | 0 | 0 |

跨 seed 全字段重复组：4 个臂均为 **0**（`S2 = true`）。

---

## 6. 失败原因与诊断

- **17 次触网是否被记账放大？否。** 17 = 双臂同集 4 + 仅 `near_b` 13，与 `zero_a` 的 6 = 4 + 2 完全闭合，且超额 +11 = 13 − 2。若存在半记录或重复计数，此等式不可能同时成立。
- **是否把设计内哨兵误当触网副作用？否。** 12 条非法触网记录的 `landing_xy=[NaN,NaN]` 与 `landing_error=null` 是"未发生远端弹起"的唯一写法（哨兵普查：`near_b` 12 / 12 / 300 与链型 `0/0/0/0` 的 12 集、单目标 `target_idx=-1` 的 300 集逐一对应）。
- **触网是否总是杀发球？否，且这正是探针的真实物理效应。** 17 条中 5 条触网后仍完整走完链（`net_cross / far_side_bounce / landed / legal_serve` 全真），其中 1 条为 `target_miss`；对照 `zero_a` 的 6 条里也有 1 条触网后仍合法。差异在于 `near_b` 把 12 条推到了"球碰网后不再过网"这一终止位置。
- **幸存者偏差**：不存在。所有率的分母是全部完整 episode；landed 子集只用于 `mean_error` / `p90`，并同时报告 `landing_coverage`（`near_b` 0.96，仍满足门 11 的 0.95 单臂覆盖率，门 11 破的是配对覆盖 0.9433）。
- **协议或实现异常**：本审计未发现。唯一记录在案的仪器性事实是：原始 `episodes.json` 写出裸 `NaN` 标记，**能被 Python `json` 读取但不是 RFC-8259 严格 JSON**（`jq` 直接失败）。本审计 JSON 已改写为字符串 `"NaN"` 并用 `allow_nan=False` 落盘（已验证 `jq` 可解析）。这不是数据错误，但下游工具若用严格 JSON 解析器会整体失败——属可观测性 v2 合同应修的项目。
- **未推翻的门**：门 10（`net_contact_rate ≤ 0.05`）在 64101 / 64103 上确实失败，测量可信；门 11 的配对覆盖 0.9433 本审计未复算（见 §9 未测）。

---

## 7. 对照与消融

### 7.1 物理哈希层（EXP-009 vs R1）——同索引事件差的前置条件

本审计**先**核对两份 manifest 的物理哈希，**确认为同一物理层**后才做同索引差：

| 键 | R1 = EXP-009 | SHA256 |
|---|---|---|
| `source/.../tasks/drop_serve.py` | 相同 | `3b0a1b9697250087272d332ffb44ab5239c905e038753cf0f4f681dc193a9180` |
| `source/.../tasks/drop_serve_cfg.py` | 相同 | `eb24371a6c62a016c9303cee30245791d1ce90114d90e7b60a1a51964f0be726` |
| `source/.../mujoco_envs/base_env.py` | 相同 | `3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47` |
| `source/.../mujoco_envs/adapters.py` | 相同 | `5652917653682ef0ad04b54022977bf9893253372ae4d024e356cba30bdd4018` |
| `deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml` | 相同 | `580d6cb4b4626a2d4bcda6e00f676050e78ba3159673daf9e99e49ed2c1a23e3` |
| `artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json` | 相同 | `17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246` |

`identical_physics_layer = true`。差异仅在非物理键（合同文件、脚本清单：R1 多 `paired_checkpoint_sensitivity.py` / `tests/test_paired_checkpoint_sensitivity.py`，EXP-009 侧为 `test_residual_log_semantics.py`），不触碰物理层。
**若此项不等，同索引差必须作废**——脚本会直接把 V8 判失败。

### 7.2 配对合法性（释放三字段严格相等）

| 配对 | 索引对 | `misaligned_pair_count` | `bit_identical_release_records` | `max_release_delta`（t / pos / vel） |
|---|---:|---:|---:|---|
| 64101 `zero_a`→`zero_c` / `near_a` / `near_b` | 300 | 0 | 300/300 | 0.0 / 0.0 / 0.0 |
| 64102 同上三臂 | 300 | 0 | 300/300 | 0.0 / 0.0 / 0.0 |
| 64103 同上三臂 | 300 | 0 | 300/300 | 0.0 / 0.0 / 0.0 |
| EXP-009 `zero_a` → R1 `zero_a`（跨进程） | 300 | 0 | 300/300 | 0.0 / 0.0 / 0.0 |

- `zero_a` vs `zero_c`（空重复臂）：8 个事件字段差异 **全为 0**，触网侧别全部落在"双臂同集"（1/4/1）→ 零假设臂完全退化，说明流程本身无抖动。
- 跨进程复现（EXP-009 → R1）位级一致，且 EXP-009 `zero_a` 的 6 次触网索引与 R1 `zero_a` **逐索引相同**：64101 `[67]`、64102 `[3,30,43,53]`、64103 `[19]`。基线 6 次触网是**可跨进程复现的物理事实**，不是记账噪声。
- EXP-009 其余零残差臂 `zero_b` 触网 1（64101 `[29]`）、正对照 `positive_late` 触网 3（`[73]`/`[15]`/`[58]`）；900 条记录不变量违背 **0**。

### 7.3 探针完整性（补充项 S1）

17 条触网记录的 commanded residual：非零关节索引集合 = `{1}`（唯一），幅值 = `0.007499999832361937`（唯一），`authorized_steps` ∈ {6, 7}，
`residual_cmd_outside_authorized_max_rad = 0.0`（全部 17 条），与 manifest 声明 `near_b = j1_m050__full_gate / joint_index 1 / action −0.5 / residual −0.0075 rad / full_gate` 严格吻合（`probe_matches_declaration` 17/17 = true）。
`zero_a` / `zero_c` 同集记录的 residual 全零。全部 300 条 `near_b` 记录的越权 residual 违规记录数 = 0，`residual_scale=0.015 × |action| 0.5 = 0.0075` 一致。
→ 触网不是"探针泄漏到未授权步"造成的假信号。

---

## 8. 触网 episode 原始记录摘录（6 条，字段原样）

以下 6 条从 `artifacts/drop_serve/.../seedXXXX/episodes.json` 的 `near_b` 数组按索引原样读出；`NaN` 为原文件字面标记；`residual_authorized_steps` 中间条目折叠处以注释标明（折叠依据：同记录内各步 `residual_cmd_rad` 逐位相同，已脚本断言）。未做任何单位、符号或精度转换。

**seed64101 / near_b / `episode_index=4`** — `hit_net` + `serve_state=2`：事件链停在过网门（state 2→3）之前
```json
{
  "contact": true,
  "near_side_bounce": true,
  "net_cross": false,
  "far_side_bounce": false,
  "net_contact": true,
  "landed": false,
  "legal_serve": false,
  "success": false,
  "failure_reason": "hit_net",
  "landing_xy": [NaN, NaN],
  "landing_error": null,
  "target_xy": [2.4700000286102295, 0.0],
  "target_idx": -1,
  "serve_state": 2,
  "physical_grasp": true,
  "hand_contact_count": 0,
  "release_time": 0.9194999999999265,
  "release_position": [0.14847912971227825, -0.21624413311721527, 1.3025254389329832],
  "release_velocity": [-0.10025093923798166, -0.10840166142044225, -0.28031074648861226],
  "prestrike_ball_pos": [0.13418798314151473, -0.23173908185382613, 1.1620266331000884],
  "prestrike_ball_vel": [0.07870002180599565, -0.08244627536414352, -1.4298220865853901],
  "post_release_hand_contacts": 0,
  "residual_authorized_steps": [
    {"step": 48, "phase": 0.12058823555707932, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.007499992847442627},
    // step 49–53 共 5 条已省略：本记录 7 个 authorized step 的 residual_cmd_rad 全部逐位相同（distinct=1），完整原样串见 item6.near_b_net_contact_raw_records
    {"step": 54, "phase": 0.8264706134796143, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.0}
  ],
  "residual_cmd_outside_authorized_max_rad": 0.0,
  "residual_ctrl_minus_reference_outside_authorized_max_rad": 0.03549247980117798
}
```
同 index `zero_a` 对照（事件链 8 字段 / 终止字段 / 释放三字段）：

- `contact=True  near_side_bounce=True  net_cross=True  far_side_bounce=True  net_contact=False  landed=True  legal_serve=True  success=True`
- `failure_reason=''  serve_state=4  landing_error=0.2199264019727707`
- `release_time=0.9194999999999265  release_position=[0.14847912971227825, -0.21624413311721527, 1.3025254389329832]  release_velocity=[-0.10025093923798166, -0.10840166142044225, -0.28031074648861226]` → 与本记录逐位相同

**seed64101 / near_b / `episode_index=74`** — `landed_out_of_table` + `serve_state=2`：触网后球出界，早于 timeout 分支
```json
{
  "contact": true,
  "near_side_bounce": true,
  "net_cross": false,
  "far_side_bounce": false,
  "net_contact": true,
  "landed": false,
  "legal_serve": false,
  "success": false,
  "failure_reason": "landed_out_of_table",
  "landing_xy": [NaN, NaN],
  "landing_error": null,
  "target_xy": [2.4700000286102295, 0.0],
  "target_idx": -1,
  "serve_state": 2,
  "physical_grasp": true,
  "hand_contact_count": 0,
  "release_time": 0.8804999999999308,
  "release_position": [0.14884625779679986, -0.21864979615225438, 1.3036080609971583],
  "release_velocity": [-0.10270142564486424, -0.11189647276539189, -0.2917408684449543],
  "prestrike_ball_pos": [0.13407131313440734, -0.23478525989433735, 1.159339323329427],
  "prestrike_ball_vel": [0.05624252185520083, -0.08948665543945368, -1.485570446634164],
  "post_release_hand_contacts": 0,
  "residual_authorized_steps": [
    {"step": 47, "phase": 0.23235294222831726, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.007499992847442627},
    // step 48–51 共 4 条已省略：本记录 6 个 authorized step 的 residual_cmd_rad 全部逐位相同（distinct=1），完整原样串见 item6.near_b_net_contact_raw_records
    {"step": 52, "phase": 0.820588231086731, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.0}
  ],
  "residual_cmd_outside_authorized_max_rad": 0.0,
  "residual_ctrl_minus_reference_outside_authorized_max_rad": 0.025610744953155518
}
```
同 index `zero_a` 对照（事件链 8 字段 / 终止字段 / 释放三字段）：

- `contact=True  near_side_bounce=True  net_cross=True  far_side_bounce=True  net_contact=False  landed=True  legal_serve=True  success=True`
- `failure_reason=''  serve_state=4  landing_error=0.04587195813655853`
- `release_time=0.8804999999999308  release_position=[0.14884625779679986, -0.21864979615225438, 1.3036080609971583]  release_velocity=[-0.10270142564486424, -0.11189647276539189, -0.2917408684449543]` → 与本记录逐位相同

**seed64102 / near_b / `episode_index=3`** — 双臂同 index 触网（同集 `zero_a` 也触网且非法）
```json
{
  "contact": true,
  "near_side_bounce": true,
  "net_cross": false,
  "far_side_bounce": false,
  "net_contact": true,
  "landed": false,
  "legal_serve": false,
  "success": false,
  "failure_reason": "landed_out_of_table",
  "landing_xy": [NaN, NaN],
  "landing_error": null,
  "target_xy": [2.4700000286102295, 0.0],
  "target_idx": -1,
  "serve_state": 2,
  "physical_grasp": true,
  "hand_contact_count": 0,
  "release_time": 0.9579999999999222,
  "release_position": [0.1478833293265737, -0.21531212042527625, 1.2999939276194965],
  "release_velocity": [-0.09512060114990348, -0.09168464051455184, -0.29778053309714],
  "prestrike_ball_pos": [0.1344270170315187, -0.22830619942537295, 1.1591013949292823],
  "prestrike_ball_vel": [0.013011070629980484, -0.08280946914204436, -1.4957465278782514],
  "post_release_hand_contacts": 0,
  "residual_authorized_steps": [
    {"step": 50, "phase": 0.12941177189350128, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.007499992847442627},
    // step 51–54 共 4 条已省略：本记录 6 个 authorized step 的 residual_cmd_rad 全部逐位相同（distinct=1），完整原样串见 item6.near_b_net_contact_raw_records
    {"step": 55, "phase": 0.7176470756530762, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.0}
  ],
  "residual_cmd_outside_authorized_max_rad": 0.0,
  "residual_ctrl_minus_reference_outside_authorized_max_rad": 0.02532958984375
}
```
同 index `zero_a` 对照（事件链 8 字段 / 终止字段 / 释放三字段）：

- `contact=True  near_side_bounce=True  net_cross=False  far_side_bounce=False  net_contact=True  landed=False  legal_serve=False  success=False`
- `failure_reason='hit_net'  serve_state=2  landing_error=None`
- `release_time=0.9579999999999222  release_position=[0.1478833293265737, -0.21531212042527625, 1.2999939276194965]  release_velocity=[-0.09512060114990348, -0.09168464051455184, -0.29778053309714]` → 与本记录逐位相同

**seed64103 / near_b / `episode_index=19`** — `near_b` 非法而同集 `zero_a` 合法：配对侧差异，不是记录缺件
```json
{
  "contact": true,
  "near_side_bounce": true,
  "net_cross": false,
  "far_side_bounce": false,
  "net_contact": true,
  "landed": false,
  "legal_serve": false,
  "success": false,
  "failure_reason": "hit_net",
  "landing_xy": [NaN, NaN],
  "landing_error": null,
  "target_xy": [2.4700000286102295, 0.0],
  "target_idx": -1,
  "serve_state": 2,
  "physical_grasp": true,
  "hand_contact_count": 0,
  "release_time": 0.8999999999999286,
  "release_position": [0.14830771636208587, -0.21751306994132366, 1.302279992700466],
  "release_velocity": [-0.11015836119540637, -0.11288117032141382, -0.30845870911786555],
  "prestrike_ball_pos": [0.13278573606273755, -0.23345370708389737, 1.1607267932121277],
  "prestrike_ball_vel": [0.04139451683139936, -0.0975685090380726, -1.4852610108794346],
  "post_release_hand_contacts": 0,
  "residual_authorized_steps": [
    {"step": 48, "phase": 0.23529411852359772, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.007499992847442627},
    // step 49–52 共 4 条已省略：本记录 6 个 authorized step 的 residual_cmd_rad 全部逐位相同（distinct=1），完整原样串见 item6.near_b_net_contact_raw_records
    {"step": 53, "phase": 0.8235294222831726, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.0}
  ],
  "residual_cmd_outside_authorized_max_rad": 0.0,
  "residual_ctrl_minus_reference_outside_authorized_max_rad": 0.010215342044830322
}
```
同 index `zero_a` 对照（事件链 8 字段 / 终止字段 / 释放三字段）：

- `contact=True  near_side_bounce=True  net_cross=True  far_side_bounce=True  net_contact=True  landed=True  legal_serve=True  success=True`
- `failure_reason=''  serve_state=4  landing_error=0.23455019295215607`
- `release_time=0.8999999999999286  release_position=[0.14830771636208587, -0.21751306994132366, 1.302279992700466]  release_velocity=[-0.11015836119540637, -0.11288117032141382, -0.30845870911786555]` → 与本记录逐位相同

**seed64101 / near_b / `episode_index=59`** — 触网仍 `legal_serve=True` 且落台：net contact 不必然杀发球
```json
{
  "contact": true,
  "near_side_bounce": true,
  "net_cross": true,
  "far_side_bounce": true,
  "net_contact": true,
  "landed": true,
  "legal_serve": true,
  "success": true,
  "failure_reason": "",
  "landing_xy": [2.232802629470825, -0.006457141134887934],
  "landing_error": 0.23728527128696442,
  "target_xy": [2.4700000286102295, 0.0],
  "target_idx": -1,
  "serve_state": 4,
  "physical_grasp": true,
  "hand_contact_count": 0,
  "release_time": 0.9209999999999263,
  "release_position": [0.1482374041858589, -0.21676210475932653, 1.3016001958504864],
  "release_velocity": [-0.10110223266897869, -0.10693355614178814, -0.30449487457289015],
  "prestrike_ball_pos": [0.13386962888295786, -0.23199415234636897, 1.1584879416746254],
  "prestrike_ball_vel": [0.05606917706522391, -0.08299690349978674, -1.4817705714724143],
  "post_release_hand_contacts": 0,
  "residual_authorized_steps": [
    {"step": 49, "phase": 0.2294117659330368, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.007499992847442627},
    // step 50–53 共 4 条已省略：本记录 6 个 authorized step 的 residual_cmd_rad 全部逐位相同（distinct=1），完整原样串见 item6.near_b_net_contact_raw_records
    {"step": 54, "phase": 0.8176470398902893, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.0}
  ],
  "residual_cmd_outside_authorized_max_rad": 0.0,
  "residual_ctrl_minus_reference_outside_authorized_max_rad": 0.016322791576385498
}
```
同 index `zero_a` 对照（事件链 8 字段 / 终止字段 / 释放三字段）：

- `contact=True  near_side_bounce=True  net_cross=True  far_side_bounce=True  net_contact=False  landed=True  legal_serve=True  success=True`
- `failure_reason=''  serve_state=4  landing_error=0.21095781028270721`
- `release_time=0.9209999999999263  release_position=[0.1482374041858589, -0.21676210475932653, 1.3016001958504864]  release_velocity=[-0.10110223266897869, -0.10693355614178814, -0.30449487457289015]` → 与本记录逐位相同

**seed64103 / near_b / `episode_index=16`** — 触网 + `target_miss`：链完整，`landing_error=0.31476 m ≥ 0.30 m`
```json
{
  "contact": true,
  "near_side_bounce": true,
  "net_cross": true,
  "far_side_bounce": true,
  "net_contact": true,
  "landed": true,
  "legal_serve": true,
  "success": false,
  "failure_reason": "target_miss",
  "landing_xy": [2.1558425426483154, -0.019418537616729736],
  "landing_error": 0.3147570490837097,
  "target_xy": [2.4700000286102295, 0.0],
  "target_idx": -1,
  "serve_state": 4,
  "physical_grasp": true,
  "hand_contact_count": 0,
  "release_time": 0.9212499999999263,
  "release_position": [0.14817741049153124, -0.21689169089159943, 1.301373727397211],
  "release_velocity": [-0.10061957095226245, -0.10886951028582324, -0.3119629337061716],
  "prestrike_ball_pos": [0.13394930097012067, -0.2323191702866493, 1.1584729259648567],
  "prestrike_ball_vel": [0.03823907336482635, -0.08977475845393178, -1.5015827517267908],
  "post_release_hand_contacts": 0,
  "residual_authorized_steps": [
    {"step": 49, "phase": 0.22794117033481598, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.007499992847442627},
    // step 50–53 共 4 条已省略：本记录 6 个 authorized step 的 residual_cmd_rad 全部逐位相同（distinct=1），完整原样串见 item6.near_b_net_contact_raw_records
    {"step": 54, "phase": 0.8161764740943909, "residual_cmd_rad": [0.0, -0.007499999832361937, 0.0, 0.0, 0.0, 0.0, 0.0], "residual_cmd_max_abs_rad": 0.007499999832361937, "ctrl_minus_current_clamped_reference_max_abs_rad": 0.0}
  ],
  "residual_cmd_outside_authorized_max_rad": 0.0,
  "residual_ctrl_minus_reference_outside_authorized_max_rad": 0.009646177291870117
}
```
同 index `zero_a` 对照（事件链 8 字段 / 终止字段 / 释放三字段）：

- `contact=True  near_side_bounce=True  net_cross=True  far_side_bounce=True  net_contact=False  landed=True  legal_serve=True  success=True`
- `failure_reason=''  serve_state=4  landing_error=0.2585141360759735`
- `release_time=0.9212499999999263  release_position=[0.14817741049153124, -0.21689169089159943, 1.301373727397211]  release_velocity=[-0.10061957095226245, -0.10886951028582324, -0.3119629337061716]` → 与本记录逐位相同

---

## 9. 已测与未测

### 已测（全部由脚本从原始 JSON 确定性重现）

- 17 次 `near_b` 触网的逐 seed 计数、索引、率与分母口径；`zero_a` / `zero_c` / `near_a` 的对应量。
- `failure_reason` 与 `serve_state` 的条件 × seed 分布（分母 = 全部完整 episode）。
- `net_cross` / `legal_serve` / `landed` / `far_side_bounce` 的 16 格一致性矩阵与 L1–L13 不变量违背计数（R1 1200 条 + EXP-009 900 条）。
- 半记录 / 状态机矛盾检测（含 NaN / `null` / `-1` 哨兵的设计内性判定与单列普查）。
- 同索引配对的 `release_time` / `release_position` / `release_velocity` 严格相等（位级）、`pair_atol = 1e-10` 下的 misaligned 计数。
- 触网侧别（双臂 / 仅探针 / 仅参考）与 legal 翻转计数（−9 / +5 = −4）。
- 17 次触网的三分支归因（触网仍合法落台 / 触网且 legal=0 / 触网且未落台）及链停位置（state 2、`net_cross=false`）。
- 全字段重复记录（桶内与跨 seed）与事件签名重复（含"签名相同但释放状态不同"的区分）。
- 覆盖网格（12 桶 × 100）与声明/实际 episode 总数（含 per-seed manifest 与 aggregate 两侧）。
- 复算值与 `seed_metrics.json` / aggregate `pooled_conditions` 报告值逐字段差（abs_diff 0.0）。
- EXP-009 与 R1 的物理相关 6 键 SHA256 全等；EXP-009 → R1 跨进程释放状态位级一致；EXP-009 三臂的链一致性与触网索引。
- 探针 residual 的关节索引 / 幅值 / 授权步范围与 manifest 声明一致。
- 输入 JSON 的严格 JSON 可解析性探测（裸 `NaN` → 不合格，已在交付 JSON 中改写并记录）。
- 脚本判据有效性（反向验证）：对 R1 输入的临时副本各做 1 处篡改，未篡改对照 `exit 0 / 全部判据通过`，每处篡改都使相应判据转假（篡改副本与临时输出已全部删除，未落入仓库）：

  | 篡改（单条记录） | 触发的判据 |
  |---|---|
  | `near_b[64101][59].failure_reason` → `hit_net`（原为链完集） | V3、V4 |
  | `near_b[64101][0].legal_serve` → `false` | V3、V7 |
  | `near_b[64101][0].net_cross` → `false` | V3、V7 |
  | `near_b[64101][0].serve_state` → `5` | V3 |
  | `near_b[64101][4].landing_error` → `0.2`（`landing_xy` 仍为 NaN 哨兵） | V3、V4、V7 |
  | `near_b[64101][4].target_idx` → `3` | V4 |
  | `near_b[64101][10].release_time` += `1e-6` | V5 |
  | `near_b[64101][11]` ← 整条复制 `[10]` | V5、V6、V7 |
  | `seed64102/near_b` 末条删除（99/100） | V1、V2、V5、V7 |
  | `near_b[64101][4]` residual 挪到非声明关节 | **仅 S1**（补充项；V 判据仍真 → `exit 0`，即越权探针不会自动否决本次 8 项自洽结论，需并列阅读） |

### 未测（不在 WP0-B 范围，禁止由本审计推断）

- **0 新仿真**：未复现任何 episode、未重跑物理、未验证 MuJoCo 层接触判定本身的正确性（`_net_geom_id` 接触检测的物理保真度不在本包范围）。
- 门 11 的 mean-error 有效配对覆盖率 **0.9433** 与门 5/6/7 的配对 bootstrap CI 半宽未复算（本审计只复算事件链计数、率、配对释放一致性与链型，不做 bootstrap 重采样）。
- `near_b` 触网是否对应真实"擦网下坠"轨迹（需逐帧球轨迹/几何复核，本包无此数据面）。
- 该触网超额在其它幅值（如 −0.00375 rad 的 `near_a` 之外）、其它窗口（`late_gate` 等）、其它 joint、其它 seed（含 held-out 65001–65003）上的行为——**均未测**，因此结论不得外推。
- policy / reward / checkpoint 选择、G1 状态、PPO 就绪性：本审计无任何意见。
- `PROJECT_STATUS.md` 实际写入（按指示只做建议，见 §11）。

---

## 10. 复算命令与产物哈希

复算（只读输入，写到新目录；若目标已存在则拒绝覆盖）：

```bash
cd /data/wdy/Projects/agibot_tennis_lab
python3 scripts/mujoco_rl/audit_r1_near_b_event_chain.py
# 输出（stdout）：{"out": "...event_chain_audit.json", "verdict": {...}} ；退出码 0 = 全部判据通过
```

显式指定输入（复核他人副本时可用；脚本要求输出路径必须在 `artifacts/drop_serve/research_inventory/` 下）：

```bash
python3 scripts/mujoco_rl/audit_r1_near_b_event_chain.py \
  --r1-root     artifacts/drop_serve/ppo_center/paired_sensitivity/20261118-2307_EXP-20261118-009-R1_formal \
  --r1-aggregate artifacts/drop_serve/ppo_center/paired_sensitivity/20261118-2330_EXP-20261118-009-R1_aggregate \
  --exp009-root artifacts/drop_serve/ppo_center/evaluator_calibration/20261118-1910_EXP-20261118-009_formal \
  --out         artifacts/drop_serve/research_inventory/r1_near_b_event_audit/event_chain_audit.json
```

| 产物 / 输入 | 绝对路径 | SHA256 |
|---|---|---|
| 审计脚本（本次新建） | `/data/wdy/Projects/agibot_tennis_lab/scripts/mujoco_rl/audit_r1_near_b_event_chain.py` | `b871ae0fb4b89a8c1a3c9c400fc4e53327d4b532e2c520883b74dd4cab6e492d` |
| 汇总 JSON（本次新建） | `/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/research_inventory/r1_near_b_event_audit/event_chain_audit.json` | `d9683afaad355bf0e8cff25671b12db106fe7cf3f2915d8cdebbef278ddae7e3` |
| 本审计报告 | `/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/audits/R1_NEAR_B_EVENT_AUDIT.md` | 见仓库当前值（`sha256sum`） |

JSON 内含 28 个输入文件的逐文件 SHA256（`meta.input_sha256`）。主要原始输入：

```
54316d19c1589574c523c15d43110e39f8deb53fbc34f4b0ba1fdd02162965d5  .../20261118-2307_EXP-20261118-009-R1_formal/seed64101/episodes.json
549273e85a22376499454e894ae0bfd4627622de1f2f8d077d062a7cc8101f0d  .../20261118-2307_EXP-20261118-009-R1_formal/seed64102/episodes.json
1e7fda8ead396054bc7f6627715b30c338153feb8fe57951ab0768a3c980bb5c  .../20261118-2307_EXP-20261118-009-R1_formal/seed64103/episodes.json
4af7c9e82de32ed07259086c49cdea3549bbf5f452cd145076d3272c021ecc50  .../20261118-1910_EXP-20261118-009_formal/seed64101/episodes.json
0db09bcadb2a902eec3be29e29d1a795cacbfaccb4c46cd99aa1ba581a8832e0  .../20261118-1910_EXP-20261118-009_formal/seed64102/episodes.json
7ec523fcee1aaf28306bacad453dd7242b3b54ded4eec1472958cb047450cd7c  .../20261118-1910_EXP-20261118-009_formal/seed64103/episodes.json
640f7f5453d99e14d9b25f994b0faae235b9b785501f7d44e7e6342c663d89dc  .../20261118-2330_EXP-20261118-009-R1_aggregate/metrics.json
```

时间戳无关的确定性校验（两次运行 payload 必须一致）：

```bash
python3 - <<'PY'
import json,hashlib
p="artifacts/drop_serve/research_inventory/r1_near_b_event_audit/event_chain_audit.json"
d=json.load(open(p)); d["meta"].pop("generated_at_utc")
print(hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":")).encode()).hexdigest())
PY
# 本次值：e3cbc4d6660d7a398dd860e5ee6ad130cefa1d2ba490bf57464856efa0259c2b
```

---

## 11. 结论标签、适用范围与下一步

**结论标签**：`Supported`。
**精确措辞**："`near_b` roll 探针在该配置（中心目标 `[2.47, 0.0]`、scene `580d6cb4…` / `drop_serve.py` `3b0a1b96…` / reference `17166c30…` 哈希组合、`full_gate` 窗口、−0.0075 rad）下的 17 次触网与逐 episode 原始事件链自洽，可判定为真实测量而非记账产物；因此该探针在本配置下安全退化。"
**不得**写成"roll 关节不安全"、"roll 自由度对触网敏感"或任何跨窗口 / 跨幅值 / 跨 joint 的通用结论；**不得**据此改变 R1 的 `protocol_invalid`。

**是否建议更新 `PROJECT_STATUS.md`（仅建议文本，未写入该文件）**：

> - WP0-B 仪器性复核完成（0 新 episode，纯确定性复算）：EXP-20261118-009-R1 的 17 次 `near_b` 触网与逐 episode 事件链自洽——L1–L13 违背 0/1200、半记录 0、12 桶 × 恰好 100、分母为全部完整 episode、900 对同索引释放三字段位级一致、复算计数与 `metrics.json` 差 0.0。EXP-009 与 R1 的 6 个物理相关 SHA256 全等，`zero_a` 6 次触网跨进程逐索引重现。
> - 由此：门 10 的 `near_b` 触网率 5.67 % 是**真实退化**，R1 判读 **仍为 `protocol_invalid`**，不沿用数据不变；"该探针在本配置下安全退化"记为 `Supported`（严格限定于本配置，非通用关节结论）。
> - 新增可复算正面事实：配对合法性 / 跨进程位级可复现性可记为受限 `Verified`。
> - 新增待修可观测性缺陷：正式 `episodes.json` 含裸 `NaN`，非 RFC-8259 严格 JSON（`jq` 解析失败），下游严格解析器会整体挂掉——建议纳入 EXP-20261119-010 可观测性 v2 合同（不改既有产物，只改写出格式）。
> - G1 状态不变，正式 PPO 维持 NO-GO。

**下一阶段是否需要用户批准**：

- WP0-B 本身已收口，不需要批准即可结束。
- 需要用户决定的只有两件事：(1) 是否采纳上面 `PROJECT_STATUS.md` 的建议文本并授权写入；(2) 是否把"裸 `NaN` → 严格 JSON"的写出改动列入 WP1 / EXP-20261119-010 可观测性 v2 合同（该改动涉及未来 run 的写出代码路径，不在本包只读权限内）。
- 后续任何新仿真、held-out seed、PPO 均仍为不可执行项。
