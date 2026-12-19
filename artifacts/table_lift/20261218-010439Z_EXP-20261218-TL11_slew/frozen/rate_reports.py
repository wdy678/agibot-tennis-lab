"""Read-only summaries of the rate and station studies, plus new Markdown files."""
from pathlib import Path
from collections import Counter
import csv, json, hashlib

ROOT=Path(__file__).resolve().parents[2]
base=ROOT/"artifacts/table_lift"
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
runs={k:next(base.glob("*_EXP-20261217-"+k+"_*")) for k in ["TL06","TL06B","TL08","TL08B","TL08C"]}
summaries={
"TL06":"身体目标直接保持 20 ms 未通过张手对照。两组均未启动抓球，腰腿失稳未获证实。",
"TL06B":"身体 50 Hz 下发、接收端分十步线性衔接，原腰腿控制完成 5/5。发送端均值方案在中心张手时腰腿尚有支撑，但左腕请求超限。",
"TL08":"前移 6 cm 新增 18 cm 深处一个点，丢失近端三个点。前移 3 cm 无新增，丢失四点。未见严格扩展。",
"TL08B":"前移 1 cm 在同一开发点集保留原 14 个点，新增 p13。前移 1.5 cm 张手时未满足静置约束，抓取全部未启动。",
"TL08C":"原站位与前移 1 cm 在同一批新球位均为 9/12，常规 6/6，远端 3/6。两者失败点相同，未复现扩展收益。"}
notes={
"TL06":"第 11422 步，2.8555 s，球速 5.712 mm/s，球心高度误差 −0.00141 mm，未触手，水平位移为零。足位移最大 1.704 mm。该现象不支持把失败归因于腰腿。D50 的原始目标最大步变约 0.0356 rad。",
"TL06B":"M50 在第 10080 步的左腕偏航请求绝对值 6.035 N·m，高于模型 6 N·m。该量是限幅前的请求。L50 每 20 ms 发一个身体目标，每 2 ms 用前一个目标与最新目标做因果线性插值，约滞后一帧。控制内部与反馈仍为 500 Hz。没有低频状态和硬件接口测试。",
"TL08":"按站位 0、30、60 mm 分别在原九点通过 9、8、6 个，在外十点通过 5、2、6 个。原位 p13 逆解未收敛，两个更近站位的近点逆解失败涉及关节下限。G30 的四次 W_rest 均在第 11257 步，球未接触手，记录的瞬时速度为 5.686–5.696 mm/s。不得解读为跌倒。运动过程未安排迈步。",
"TL08B":"独立新运行与 TL08 G0 作开发比较。p13 距近边 180 mm，横向偏移零。G10 在这里保持抬升 149.62–150.71 mm，腰部侧倾请求峰值为模型上限的 81.13%。G10 的另外四个失败来自定位。p09、p16 的橙色轮廓宽度 101、103 像素，超过当前检测器 100 像素上限。p12 被图像右边界裁切。p14 定位误差 0.5174 mm，超过 0.5 mm。G15 因张手停止，不能将其抓取成功率记为零。",
"TL08C":"两个站位的 far4 均未识别，far5、far6 均未通过当前逆解检查。每组 12 个新位置中 9 个进入动力学并完成。分母包含这三次前置失败。中心两次仅作流程检查。没有新增或丢失，结果不支持 1 cm 前移普遍提升覆盖。"}
def fmt(x):
    return "—" if x is None else f"{x:.4f}"
def write_new(p,content):
    if p.exists():
        assert p.read_text()==content,p
    else:
        p.write_text(content)
for k,r in runs.items():
    m=read(r/"manifest.json")
    cfg=read(r/"frozen/config.json")
    eps=read(r/"episodes.json")
    stats=read(r/"metrics.json")
    ind=read(r/"independent.json")
    review=read(r/"review.json")
    start=m["started_utc"]
    end=(r/"run.log").read_text().splitlines()[-1].split()[0]
    lines=[f"# {k} 运行报告","","## 1. 结论","",f"**Supported · 分支 {stats['branch']}**。"+summaries[k],
      "",f"合同 [{m['contract']}]({r}/frozen/{m['contract']}.md)，运行 {r.name}。","",
      "## 2. 实际执行","",f"UTC {start} 至 {end}。Python {m['python'].split()[0]}，MuJoCo {m['mujoco']}，NumPy {m['numpy']}，git_available=false。使用本地 EGL 渲染。无复跑、训练、物理或门槛调整。",
      "","实际命令在原工作区运行。以下为本次记录，原运行目录禁止重用。","", "```bash"," ".join(m["command"]),"```","",
      f"模型 SHA256 {m['snapshot']['frozen/model.mjb']}。配置 SHA256 {m['snapshot']['frozen/config.json']}。脚本、参考与输入哈希见清单。",
      "","## 3. 覆盖","",f"开发 seed {m['seed']}，每条件每点一次，正式 0。计划 {len(m['planned'])}，实际启动 {len(eps)}，有物理轨迹 {ind['trajectories']}，未启动 {len(stats['missing'])}。A 为中心张手，B 为抓取。每组分母含该组的所有已启动失败。未启动不作成功率估计。未完整覆盖的组不能宣称通过。","",
      "| 条件 | 计划 | 启动 | 通过 | 未启动 |","|---|---:|---:|---:|---:|"]
    for name,g in stats["groups"].items():
        lines.append(f"| {name} | {g['planned']} | {g['started']} | {g['passed']} | {g['planned']-g['started']} |")
    if k=="TL08C":
        lines+=["","表内包含中心检查。扣除各组中心 B 后，以下主分析仅含新点。"]
    lines+=["","## 4. 主要结果","","身体目标按 31 路映射，手指 10 路每 2 ms 更新，接触采样 4 kHz。通过需满足全部冻结门槛，包括定位 ≤0.5 mm、预备球速 ≤5 mm/s、实际和预测净空 ≥2 mm、零手桌接触、双足持续支持检查和位移 ≤10 mm、每路请求不超上限。抓取还要满足三指连续 50 ms 每指 ≥0.02 N、试提停留 7–13 mm、保持 140–160 mm 满 2 s、滑移 ≤3 mm、水平漂移 ≤5 mm。下表仅使用各字段有观测的轨迹，含已执行的中止片段。单位 mm，力矩列为占各自上限的比例。","","| 组 | 指标 | 有效数 | 均值 | P90 | 最差 |","|---|---|---:|---:|---:|---:|"]
    for name,g in stats.get("new_only",stats)["groups"].items():
        if not g["started"]:continue
        for field in ["max_feet_mm","min_clearance_mm","min_forecast_mm","peak_ratio","max_jump_rad","min_hold_mm","max_hold_mm","max_slip_mm","max_drift_mm"]:
            v=g[field]
            if v["n"]:
                lines.append(f"| {name} | {field} | {v['n']} | {v['mean']:.5f} | {v['p90']:.5f} | {v['worst']:.5f} |")
    lines+=["","## 5. 逐点结果","","位置按距近桌边深度和相对中心的左右偏移表示，单位 mm，正值向机器人左侧。无轨迹的失败链接到原始相机图。峰值为对模型上限的占比。","",
            "| 原件 | 深度 | 横向 | 结果 | 末阶段 | 足移 mm | 净空 mm | 请求占比 | 保持抬升 mm |","|---|---:|---:|---|---|---:|---:|---:|---|"]
    for e in eps:
        x,y=cfg["positions_mm"][e["bucket"]]
        status="通过" if e["passed"] else ",".join(e["failures"])
        a=e.get("hold_range_mm")
        h=f"{a[0]:.2f}–{a[1]:.2f}" if a else "—"
        lines.append(f"| [{e['key']}]({r}/{e.get('path',e['image'])}) | {60+x} | {y} | {status} | {e.get('last_phase','预检查')} | {fmt(e.get('max_feet_mm'))} | {fmt(e.get('min_clearance_mm'))} | {fmt(e.get('peak_ratio'))} | {h} |")
    lines+=["","## 6. 失败与诊断","",notes[k],"",
            "故障计数为 "+("、".join(f"{a} × {n}" for a,n in ind["failures"].items()) or "零")+"。具体终止步及原因见逐回合文件。",
            "","## 7. 对照与独立复算","",
            f"本次按冻结配置核验哈希，逐步回放控制和事件链，另外从原始接触对复核三指及足底载荷、抬升、接触、足位移和时钟。{ind['frames']:,} 帧中手桌接触为零，重建身体生效目标最大误差 {max(e['body_error_rad'] for e in ind['sites'].values()):.3g} rad。",
            "","C500 每 2 ms 下发，D50 每 20 ms 保持，M50 每 20 ms 发送过去十个候选的均值，L50 每 20 ms 发送并在接收端插值。G 后数字为 L50 身体站位前移毫米数。指令日志中 candidate 为计算结果，command 为每步生效值，mask 为接收端写入，外部发送时刻见对应 tx.json 或 TL06 的 mask。","",
            "## 8. 已测与未测","","仅限本次固定起姿、单帧静止球、理想本体状态和压力。未测实物插值、50 Hz 状态反馈、手的真实频率、延迟、标定误差、连续覆盖概率或动作部署。",
            "","## 9. 原始证据","",
            " · ".join(f"[{f}]({r}/{f})" for f in ["manifest.json","episodes.json","metrics.json","run.log","review.json","independent.json","frozen/config.json"]),
            "","## 10. 收尾","",f"分支 {stats['branch']} 到此停止。保留证据，不修改正式基线与 PROJECT_STATUS.md。实际硬件能力仍需核实。"]
    write_new(r/"report.md","\n".join(lines)+"\n")

a,b,c,u,v=runs.values()
f=v/"paired_points.csv"
if not f.exists():
    with f.open("x",newline="",encoding="utf-8-sig") as out:
        w=csv.writer(out)
        w.writerow(["set","station_advance_mm","point","depth_from_edge_mm","lateral_mm","outcome","phase","max_feet_mm","min_clearance_mm","peak_ratio","original"])
        for r in [c,u,v]:
            cfg=read(r/"frozen/config.json")
            for e in read(r/"episodes.json"):
                if e["arm"]=="A" or (r==v and e["bucket"]=="smoke"):continue
                x,y=cfg["positions_mm"][e["bucket"]]
                w.writerow(["new" if r==v else "development",e["advance_mm"],e["bucket"],x+60,y,
                    "pass" if e["passed"] else ",".join(e["failures"]),e.get("last_phase","preflight"),e.get("max_feet_mm"),e.get("min_clearance_mm"),e.get("peak_ratio"),r/e.get("path",e["image"])])
report=f"""# A3 桌面拾球 | 50 Hz 身体指令与站位比较

**Supported。** 现有腰腿控制在身体 50 Hz 发送、接收侧每 2 ms 线性插值的仿真中完成原五点拾球。推荐保留原站位为对照，将前移 1 cm 作为远端开发候选。新球位没有显示出普遍优势。

[18 cm 远端抓取视频]({u}/G10_p13_B_50hz.mp4) · [逐点图]({v}/stance_map.png) · [100 个配对测试记录]({f})

![站位与新点]({v}/stance_map.png)

## 控制条件

- 保留原全身参考、双足与水平质心约束、关节 PD、动力学补偿、足底支持反馈和手指闭合逻辑。未训练新腰腿策略。新增脚本仅控制模拟下发、站位坐标和实验记录。
- TL06 的 50 Hz 零阶保持在 2.8555 s 触发球静置检查。球速 5.712 mm/s，高度误差 −0.00141 mm，手未碰球，双脚最大位移 1.704 mm。无法从这次触发推断身体失稳或抓取失败。TL06B 的均值方案在 2.52 s 请求左腕偏航 6.035 N·m，超过模型 6 N·m。两种方案均止于中心张手。
- TL06B 独立试验中，500 Hz 基准和接收侧插值的 50 Hz 方案各自通过中心张手和全部 5 个抓取点。插值方案抓取最大足移 8.203 mm，手桌最低净空 3.784 mm，保持 149.59–151.24 mm 满 2 s。所有身体目标由各自仿真的当前状态生成。接收端从上次发送值到本次发送值作因果插值，约滞后一帧。保持 500 Hz 状态、控制计算与手指目标，4 kHz 物理步及仿真压力。未验证只有 50 Hz 状态回传或只支持保持的硬件。
- 物理门槛与观测窗口保持不变。124 个已启动样本中，97 个具有物理轨迹，27 个止于视觉或逆解。3,462,566 帧逐步复核，未发现手桌接触。样本包含张手、重复中心及不同干预，不合并计算成功率。测试套件 32 项通过。

## 站位与覆盖

站距按左右踝中心连线到桌面近边水平距离计算。每回合独立平移机器人起始位置，固定桌、球、相机和其余初态。用站位平移量将本体和视觉输入转换到控制器局部坐标。各点只运行一次，未测试迈步。深度是球心在桌面上的投影距近边的距离。

| 前移 | 踝到桌边 | 原九点 | 另十点 | 开发点合计 | 最远通过深度 |
|---|---:|---:|---:|---:|---:|
| 0 | 60.5 cm | 9/9 | 5/10 | 14/19 | 16.2 cm |
| 1 cm | 59.5 cm | 9/9 | 6/10 | 15/19 | 18 cm |
| 1.5 cm | 59.0 cm | 未测 | 未测 | 张手对照时静置超限 | 未测 |
| 3 cm | 57.5 cm | 8/9 | 2/10 | 10/19 | 16.2 cm |
| 6 cm | 54.5 cm | 6/9 | 6/10 | 12/19 | 18 cm |

TL08B 以 TL08 的 G0 为已冻结开发参照。前移 1 cm 新增的 p13 位于横向中心，距桌边 18 cm。该点腰部侧倾请求峰值 37.32 N·m，达对应模型上限的 81.13%。全组 15 次有效抓取最小净空 3.697 mm，最大足位移 8.022 mm，保持满 2 s。四个失败点都在视觉检查停止。前移 6 cm 新增同一点，但在近桌边 2 cm 的右侧及中央、6 cm 的右侧损失三点。前移 3 cm 有四次球静置预检查超速，其余失败见逐点表。站近不能保证覆盖单调增加。

**新位置检查命中 N。** 固定 G0 和 G10 后，采用另一个种子按六常规、六远端生成 12 个新球位。两站位均为常规 6/6、远端 3/6，总计 9/12。深度 17.7 cm 横向 −7 cm 的点未定位，深度 17.8 cm 横向 +1.4 和 +3.9 cm 的两点未通过逆解。其余九点实际执行并通过。中心 smoke 单列。前移只在开发样本中显示增益，未建立连续可抓范围或独立成功率。

## 复核与后续

| 合同与分支 | 计划 | 启动 | 逐回合 | 离线复核 |
|---|---:|---:|---|---|
"""
for k,r in runs.items():
    m=read(r/"metrics.json")
    report+=f"| [{k} · {m['branch']}]({r}/report.md) | {m['started']+len(m['missing'])} | {m['started']} | [episodes.json]({r}/episodes.json) | [independent.json]({r}/independent.json) |\n"
report+=f"""
协议约定张手或中心失败即停该组。未启动的 34 个样本不作推断。冻结脚本、每条原始会话、配置、命令和失败项详见各报告。另有[离线核查器]({ROOT}/scripts/table_lift/rate_review.py)及[制图脚本]({ROOT}/scripts/table_lift/stance_map.py)。本次结果仅作拾球开发依据，保持旧基线和 PROJECT_STATUS.md 不变。

建议先获取身体状态、下发和驱动生效目标的同步记录，确认 20 ms 指令之间的处理方式、实物反馈频率与延迟。另需核对静置超速的来源、手指反馈、视觉边缘定位和远端逆解约束。本次未接入实物、动捕、实际部署程序或进行训练。
"""
write_new(ROOT/"docs/research_agent/reports/20261217_A3-body-50hz-stance.md",report)
for r in runs.values():
    files=[p for p in r.iterdir() if p.is_file() and p.name!="delivery_sha256.json"]
    files+=[Path(__file__).parent/n for n in ("rate_review.py","rate_reports.py","stance_replay.py","stance_map.py")]
    values={str(p):sha(p) for p in sorted(files)}
    write_new(r/"delivery_sha256.json",json.dumps(values,indent=2)+"\n")
