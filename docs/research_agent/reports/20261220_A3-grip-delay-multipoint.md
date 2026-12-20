# A3 桌面拾球的跨引擎、延迟与接触复核

**Supported。** 在同一组五个理想定位点，MuJoCo 完整抓持 5/5，PhysX 指尖内接球模型 1/5。唯一共同通过的位置在近桌边向内 6 cm、横向零偏移。原始 PhysX 网格在中心试了四档预紧，均未通过。阻碍扩大球位的直接表现是离桌后接触力归零。20 ms 加丢帧还会引起关节越界或提前推球。当前结果不支持上机，不足以认定需要强化学习。

[中心点双端动作视频](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/center_side_by_side.mp4)使用各引擎独立输出的原始状态，由 MuJoCo 统一渲染。约 9.4 秒，包含站立、伸手、闭合、试提和保持。只展示中心点成功样例，切换指尖碰撞模型的细节不能通过视频判断。

![五个离散位置的对照](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/five_points.png)

## 实际修改和测试范围

沿用自由基座、自由球、站位前移 1 cm，踝中心距桌边约 59.5 cm。身体 31 路加左手 10 路主动关节的目标位置和状态反馈均为 50 Hz，物理 4 kHz。腰腿沿用现有参考姿态、重心与支撑分配反馈、重力补偿和关节 PD，未使用训练策略。足载、基座状态与指力源自仿真。仅合成静止球起始的 /ball/point 与 /P1/pose 消息，没有接入真实动捕、运行上游追踪或测量硬件延迟。

1. 新增三指补闭合、接触模型对照与低预紧控制。p17 用 120 ms 平滑预紧，增加开闭行程的 1.7%，从 5.18 s 起累计三指各达到 0.02 N 的连续四次采样。末段保持位置，触觉决定是否开始试提。未实现持续恒力调节。
2. 新增接收侧限幅、合成丢帧和延迟的逐包核验。指令只在新包到达时更换。接收端可获得最新关节反馈是假设，真实可编程性待确认。
3. 新增逐点配对、失败轨迹短窗回放、传感力与指尖几何复算、图和视频。各组分开报告，未扩大到未测位置。

开发合计 92 条已启动记录，其中张手 26 条、抓球 66 条。另有 5 个独立回放，包含一个阳性对照，无新增成功样本。共复核 2,902,668 个原仿真帧、36,350 份反馈包，命令重放最大绝对差约 2.22×10⁻¹⁶ rad。静态和单元检查通过，最终 tests/table_lift 为 64 项通过。单个开发种子、每格一次，中心点参与选型，不使用这些计数估算真实成功概率。长度单位诊断提前停止，只有 3/6，未合并任何场景成功率。

## 五点逐项结果

原门槛要求三指各 ≥0.02 N 连续 50 ms，试提 1 cm，抬升约 15 cm 并保持 2 s。全程保留双脚支撑、足移、手桌净空、力矩请求、关节速度和位置保护以及过早触发检查。离桌后首次全手无正接触力即失败。数值覆盖所有已启动 B，包括提前停止的回合。

| 深度 / 横向偏移 | MuJoCo 终止高度 | PhysX 内接球终止高度 | PhysX 结果 |
|---|---:|---:|---|
| 6 / 0 cm | 149.72 mm | 149.81 mm | 保持 2 秒 |
| 2 / −7 cm | 149.69 mm | 150.10 mm | 保持 0.6775 秒时失力 |
| 2 / +7 cm | 149.79 mm | 6.24 mm | 试提时失力 |
| 10 / −7 cm | 149.84 mm | 82.12 mm | 抬升时失力 |
| 10 / +7 cm | 149.80 mm | 58.11 mm | 抬升时失力 |

MuJoCo 和 PhysX 在已有帧上的最大足移均值分别为 7.39、2.63 mm，最差 7.62、3.42 mm，限值 10 mm。两端最小手桌净空 4.10、4.93 mm，要求至少 2 mm。两端最差请求力矩比分别为 0.832、0.905，速度比分别为 0.955、0.244。两个张手中心对照均通过。没有站立保护触发，提前结束样本无法验证其后的平衡。

## 为什么要先检查手

- [指尖几何复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/tip_geometry.json)表明三份网格从 2471、2152、2152 个顶点简化至各 129 个顶点。辅助球半径为 2 mm，完全位于原始凸包内，但按 PhysX 简化凸包各支撑平面的最大有符号距离，分别超出 0.200、0.139、0.121 mm。它们仅与球交互。碰撞表示会改变接触，未分离求解器、联动与接触刚度的贡献。基于该变体的结果均不能当作原网格通过证据。
- [三指力复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/force_review.json)显示中心点保持期食指平均力为 0.106 N 与 1.859 N，P95 为 0.107 N 与 2.220 N。对应全程食指峰值为 0.175 N 与 3.743 N。后者较同等待的高预紧对照 7.927 N 已下降约 53%。按合成单点 255 g 的量程假设对理想输入离线抽样，PhysX 食指 471 个样本中 16 个超过该上限。单点估计不能代替实际阵列标定。
- [失败窗复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/report.md)在原始失力帧后保留同一条命令观察 2 ms。四例都曾再出现正力，只有 2 cm、−7 cm 在 1.25 ms 后恢复三指负载。另三例的球相对手掌最大位移为 0.196 至 0.257 mm。没有证据证明四例均实际落地，全部继续计失败。
- [本地整合包说明](/data/wdy/Projects/robot_assets/a3_31dof_omnihand_left_bundle/README.md)列出 OmniHand T2_1 来源、10 路主动与 6 路联动。此前 [A3 接口核查](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/reports/20261219_A3-sensors-physx.md)的独立触觉接口资料对应 O10。不能据此断言本机左手装配、指腹材料、足底载荷话题和触觉布局。

## 延迟和丢帧

中心点相同扰动逐组对比。表内按 MuJoCo / PhysX 内接球模型排列。g80 与 g70 只在收到新命令时限制力矩对应的目标位置，并把食指和无名指的 PIP 目标步幅限制为 0.0043、0.0039 rad。传感器回程延迟未测。

| 接收方式 | 理想输入 | 4 ms 组合 | 20 ms 加两次计划丢包 | 仅关节误差 |
|---|---|---|---|---|
| 直接接收 | 通过 / 通过 | 通过 / 失力 | 力矩 / 力矩 | 静置 / 通过 |
| g80 | 通过 / 失力 | 静置 / 过早 | 推球 / 力矩 | 通过 / 失力 |
| g70 | 通过 / 通过 | 过早 / 失力 | 推球 / 力矩 | 过早 / 通过 |

两种组合都包含关节位置、速度、执行偏差、足载噪声、指力量化和模拟定位误差。20 ms 组计划丢发送序号 100、250，所有该组回合都在第二次计划丢帧前停止。MuJoCo 的峰值速度比由 1.469 降至约 0.94，但仍把球推离目标超过 5 mm。不能声称已耐受一周期时延，也不能把 4 ms 单独认定为失效原因。静置失败发生在接触前，过早表示试提早于独立物理判据。详见[分条复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-094849Z_EXP-20261220-TL15_receiver/report.md)。

## 运行与原证据

| 范围 | 实际 / 预算 | 分支 | 结论边界 | 原始记录 |
|---|---:|---|---|---|
| [TL14-close](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-015756Z_EXP-20261219-TL14_close/report.md) | 8/8 | F | 三档补闭合均触发目标端力矩保护 | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-015756Z_EXP-20261219-TL14_close/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-015756Z_EXP-20261219-TL14_close/review.json) |
| [TL14B-contact](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/report.md) | 8/8 | F | 改变接触距离和求解配置未恢复 | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/review.json) |
| [TL14C-units](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/report.md) | 3/6 | F | 厘米组张手力矩超限，整批未进入抓取，覆盖不足 | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/review.json) |
| [TL14D-inside](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020450Z_EXP-20261219-TL14D_inside/report.md) | 8/8 | F | 内接球最长共同负载 20 ms | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020450Z_EXP-20261219-TL14D_inside/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020450Z_EXP-20261219-TL14D_inside/review.json) |
| [TL14E-steady](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/report.md) | 8/8 | S | 高预紧双端过，食指峰值 8.016 N | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/review.json) |
| [TL14F-preload](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/report.md) | 15/15 | S | 低预紧 p17 供开发，原网格 0/4 | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/review.json) |
| [TL15-receiver](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-094849Z_EXP-20261220-TL15_receiver/report.md) | 30/30 | F | 没有双端通过的组合扰动配置 | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-094849Z_EXP-20261220-TL15_receiver/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-094849Z_EXP-20261220-TL15_receiver/review.json) |
| [TL16-points](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/report.md) | 12/12 | F | 理想输入双端 1/5 | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/review.json) |
| [TL16B-replay](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/report.md) | 5/5 | M | 仅 1/4 在短窗内重新三指达标 | [逐条](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/episodes.json) · [复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/review.json) |

[证据索引与 SHA256](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/series_evidence.json)记录各批清单、合同输入、复算、报告与展示材料。逐回合 NPZ 由 episodes.json 内 path 和 sha256 索引，各批独立进程运行。所有产物仅在本地，未推送。

## 下一步

**Inferred。** 建议先核实目标设备左手型号和指尖几何，固定共同接触模型后重做原网格对照与力差检查，再处理带延迟的关节跟踪。现有数据还不能区分学习策略能改善多少。保持现有判据，不以扩大参数搜索、PPO 或实机尝试替代这项核对。未利用真机数据，不切换正式基线，不更新发球 PROJECT_STATUS.md。
