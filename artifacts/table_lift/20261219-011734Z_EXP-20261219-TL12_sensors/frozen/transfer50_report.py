"""Deterministic TL09–11 summaries, with failures and missing trials in the tables."""
import csv
from io import StringIO
import json
from pathlib import Path
import shlex
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
base=ROOT/"artifacts/table_lift"


def read(d,file):
    return json.loads((d/file).read_text())


def write(path,text):
    if path.exists():
        assert path.read_text()==text
    else:
        path.write_text(text)


def report(d):
    man=read(d,"manifest.json")
    cfg=read(d,"frozen/config.json")
    eps=read(d,"episodes.json")
    stats=read(d,"metrics.json")
    rev=read(d,"review.json")
    dev="TL09" in d.name
    final="TL11" in d.name
    assert set(rev)==set(e["key"] for e in eps)
    frames=sum(r.get("frames",0) for r in rev.values())
    ticks=sum(r.get("tx",0) for r in rev.values())
    err=max(r.get("applied_error_rad",0) for r in rev.values())
    assert all(e["seed"]==man["seed"] for e in eps)
    run_end=(d/"run.log").read_text().splitlines()[-1].split(" ")[0]
    contract=ROOT/"docs/research_agent/contracts"/(man["contract"]+".md")
    title="50 Hz 控制方式选择" if dev else "限速后的跨版本复测" if final else "跨版本复测与速度风险"
    conclusion=("中心限幅保持 ZL 和插值 R 均通过 A/B。直接保持 Z 在伸手时拇指力矩请求超限。选择 ZL 做跨版本复测。" if dev else
        "两端共同通过 14/25，目标环境通过 24/25。手指限速后未见速度越界。仅支持下列离散仿真点。" if final else
        "两端共同通过 13/25，目标环境通过 24/25。通过预注册保留判据，额外的 URDF 速度诊断失败，不能据此部署。")
    r=[f"# A3 桌面拾球 | {title}", "", "## 1. 结论", "",
       f"**Supported · 分支 {stats['branch']}**。{conclusion}", "",
       f"[{man['contract']}]({contract}) · {d.name}", "", "## 2. 实际执行", "",
       f"运行时间 {man['started_utc']} 至 {run_end}，UTC。git_available=false。Python {man['python'].split()[0]}、NumPy {man['numpy']}。开发 seed {man['seed']}。无正式留出评测。",
       "", "在 env_isaaclab 中执行，复跑须另取输出路径。", "", "```bash",
       "source scripts/table_lift/whole50_env.sh",shlex.join(man["command"]),"```","",
       "使用 TL05 的自由基座模型，沿用 TL00 的拇指碰撞对齐。球自由运动，无手球绑定、骨盆固定或附加平衡力。踝关节距桌边 59.5 cm。先静立 0.4 s，再从髋部附近伸手 2 s，连续下探、三指闭合、试提、抬升与保持。控制器根据水平质心误差、速度、双足载荷和关节状态计算支撑补偿及踝部目标，腰部偏航与左臂按初始球位求逆解。未训练强化学习策略。",
       "", "身体 31 路与左手 10 路同一帧下发。20 ms 一次的输入包括仿真浮基、关节位姿与速度、上一物理步的双足载荷及拇指、食指、无名指法向载荷。四次连续采样均 ≥0.02 N 才试提。独立物理判据仍用 4 kHz 轨迹和原物理触发时钟。控制阶段不使用球真值、未来轨迹和评测事件。模拟定位器仅用初始场景生成一对带时间戳的消息。", ""]
    if dev:
        r+=["Z 和 ZL 在两帧间保持 41 个目标，ZL 依据当前 PD 请求限制目标。R 仅在接收端每 2 ms 作因果插值。这一功能在硬件上未经确认。",""]
    else:
        r+=["S 使用 MuJoCo 3.1.6。T 在隔离目录安装 MuJoCo 3.3.7，从相同 XML 与资产独立编译。两端都有独立的 3.1.6 控制进程，通过本地管道收发受限数据，物理步长 0.25 ms，implicitfast 积分。均采用 ZL，20 ms 内下发目标完全保持。无接收端插值。每个物理步的模型内部 PD 仍在工作。", "",
            "执行前核对体质量、关节限位、传动、PD、接触参数及重力。代码与资产散列、参考样条系数、控制版本、初始相机复算在 manifest.json 中。"]
        if final:
            r+=["食指和无名指近端指间关节每个控制周期的目标变化限于 ±0.0043 rad，其他设定沿用 TL10。"]
    r+=["","## 3. 覆盖","",f"计划 {len(man['planned'])} 回合，启动 {len(eps)}，物理轨迹 {sum('path' in e for e in eps)} 条。未启动 {', '.join(stats['missing']) or '0'}。正式样本 0。协议执行未更改验收阈值。","",
        f"重新从原始记录核对 {frames:,} 个物理帧和 {ticks:,} 个控制周期。逐帧重建接触载荷、判定阶段和终止条件，逐包复算输入、控制目标和生效值。生效值最大绝对误差 {err:.3g} rad。","",
        "## 4. 主要结果","",
        "每组完整分母包含定位、逆解及物理失败。张手单列。原判据包括站立、足移 ≤10 mm、净空和预测净空 ≥2 mm、力矩请求不超模型限值、真实三指接触、试提、无掉落、抬升 140–160 mm 连续 2 s、保持期滑移 ≤3 mm、水平漂移 ≤5 mm。"]
    if dev:
        r+=["", "各版本每桶仅一次，均值、P90、最差值均为原值。Z 的 B 因 A 失败按计划未启动。ZL、R 各通过 A 1/1 及 B 1/1。"]
    else:
        diag=read(d,"diagnostics.json")["records"]
        r+=["","| 环境 | 张手 | 原九点 | 原 19 点 | 新 6 点 | 零偏差总计 | 中心偏差诊断 |","|---|---:|---:|---:|---:|---:|---:|"]
        for g in "ST":
            def count(key):
                block=stats["groups"][g+"_"+key]
                return f"{len(block['passed'])}/{block['n']}"
            passed=[e for e in eps if e["domain"]==g and e["passed"] and e["arm"]=="B" and e["bucket"] not in cfg["bias_mm"]]
            r+=[f"| {g} | {count('A')} | {count('inner')} | {count('old')} | {count('new')} | {len(passed)}/25 | {count('bias')} |"]
        r+=["","原九点包含在 19 点中。中心偏差为 x、y 正负方向各 0.4 mm。各环境独立计数。按原点、新点、偏差、张手分组的有效数、均值、P90 和最差值见 metrics.json。以下为零偏差成功回合的极值，失败点不计入持稳指标。","",
            "| 环境 | 成功覆盖 | 保持抬升 mm | 保持时长 s | 最大足移 mm | 最低净空 mm | 最低预测 mm | 最大滑移 mm | 最大漂移 mm | 最高力矩占比 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for g in "ST":
            good=[e for e in eps if e["domain"]==g and e["passed"] and e["arm"]=="B" and e["bucket"] not in cfg["bias_mm"]]
            def v(key):
                return np.array([e[key] for e in good])
            assert v("post_off_loss_frames").max()==v("hand_table_steps").max()==0
            r+=[f"| {g} | {len(good)}/25 | {v('hold_range_mm').min():.3f}–{v('hold_range_mm').max():.3f} | {v('hold_s').min():.2f} | {v('max_feet_mm').max():.3f} | {v('min_clearance_mm').min():.3f} | {v('min_forecast_mm').min():.3f} | {v('max_slip_mm').max():.3f} | {v('max_drift_mm').max():.3f} | {v('peak_ratio').max():.2%} |"]
        r+=["",f"![实测球位]({d}/coverage.png)"]
    r+=["","## 5. 逐目标结果","","深度和横向偏移单位为 mm，横向正值向机器人左侧。偏差组复用中心实际位置。空项表示未进入对应阶段。","",
       "| 回合 | 深度 | 横向 | 结果 | 足移 mm | 净空 mm | 保持 s | 请求峰值占比 |","|---|---:|---:|---|---:|---:|---:|---:|"]
    table=[]
    for e in eps:
        k=e["bucket"]
        x,y=cfg["points_mm"][k]
        result="通过" if e["passed"] else ", ".join(e["failures"])
        def num(key):
            return f"{e[key]:.3f}" if key in e else "—"
        r+=[f"| {e['key']} | {60+x} | {y} | {result} | {num('max_feet_mm')} | {num('min_clearance_mm')} | {num('hold_s')} | {num('peak_ratio')} |"]
        table.append(dict(key=e["key"],depth_mm=60+x,lateral_mm=y,bias_x_mm=e["bias_mm"][0],bias_y_mm=e["bias_mm"][1],result=result,
            **{k:e.get(k) for k in ("steps","max_feet_mm","min_clearance_mm","min_forecast_mm","peak_ratio","hold_s","max_slip_mm","max_drift_mm","controller_lift","lift_start","path","sha256")}))
    with StringIO(newline="") as stream:
        c=csv.DictWriter(stream,fieldnames=list(table[0]))
        c.writeheader()
        c.writerows(table)
        path=d/"points.csv"
        data=stream.getvalue().encode("utf-8-sig")
        if path.exists():
            assert path.read_bytes()==data
        else:
            path.write_bytes(data)
    r+=["","## 6. 失败原因与诊断",""]
    if dev:
        r+=["Z 在 0.820 s 请求拇指外展 0.6147 N·m，模型上限 0.588 N·m。按约定停止。","",
            "## 7. 对照与选择","","限幅保持 ZL 避免该次超限。插值 R 在中心同样通过，硬件插值能力未知。选择无需接收端插值的 ZL。后续 TL10 独立发现 ZL 的指速超限，本次成功仅对应任务门槛。"]
    else:
        rest=[v["rest"] for v in diag.values() if "rest" in v]
        assert all(not r["hand_ball_frames"] and abs(r["speed_mm_s"][2])>5 for r in rest)
        r+=[f"S 的 {len(rest)} 次 W_rest 均在 {rest[0]['t_s']:.3f} s。向下速度 {min(abs(a['speed_mm_s'][2]) for a in rest):.3f}–{max(abs(a['speed_mm_s'][2]) for a in rest):.3f} mm/s 超过 5 mm/s，最大球高偏差 {max(abs(a['ball_delta_mm'][2]) for a in rest):.5f} mm。手未碰球。按失败计数。浮动基座未因足移或失去支撑触发停止。球桌法向微振为可能解释，未单独验证起因。","",
            "两端 p14（深度 18 cm、向左 7 cm）起始球位有效，固定掌姿的逆运动学迭代在零提升高度未收敛，未进入动力学。该结果不能证明球位物理不可达。","",
            f"独立核对 {len(diag)} 条物理轨迹。URDF 速度最高占比 {max(v['speed_ratio'] for v in diag.values()):.3%}，速度超限的物理帧数 {sum(v['velocity_exceed_frames'] for v in diag.values()):,}，位置超限帧数 {sum(v['position_exceed_frames'] for v in diag.values())}，最小位置余量 {min(v['position_margin_rad'] for v in diag.values()):.6f} rad。累计手碰桌 {sum(v['hand_table_frames'] for v in diag.values())} 帧。","",
            "## 7. 对照与消融","",
            f"源环境通过的 {len(stats['retained'])} 个球位全部在目标环境通过，目标独有 {len(stats['gained'])} 个。两端都通过原九点，满足 S 的保留要求。预注册要求未覆盖全桌，不能将该判决推广至连续区域。"]
        if final:
            compare=read(d,"compare.json")
            assert compare["supported"]
            r+=["","相较 TL10，限速版在 S 增加 p18，T 未变，两端均无丢点。S 的通过数从 13 增至 14，T 仍为 24。消除了已测指速越界。原有球静置失败仍存在。"]
        else:
            r+=["","额外诊断显示伸手时食指和无名指末端联动关节速度偏高。该结果触发同一任务下的独立 TL11 修正。"]
    r+=["","## 8. 已测与未测","","仅使用离线 ROS 2 Humble CDR 模拟 /ball/point 和 /P1/pose。假设 P1 已对齐骨盆、无定位时延。没有运行 VRPN、DDS 或师兄仓库的适配器，没有实测遮挡、延迟、噪声、关节零位、底层 PD、真实手指力与足底支持。没有运行 Isaac/PhysX、原厂部署总线或实机。","",
         "## 9. 原始证据",""]
    for file in ["manifest.json","frozen/config.json","episodes.json","metrics.json","run.log","review.json","points.csv","diagnostics.json","compare.json"]:
        if (d/file).exists():
            r+=[f"- [{file}]({d/file})"]
    r+=["","## 10. 后续","","停在本次开发判读。核实真实输入、关节限值和延迟后再决定迁移安排。维持发球 PROJECT_STATUS.md 和正式基线不变。"]
    write(d/"report.md","\n".join(r)+"\n")


if __name__=="__main__":
    for key in ("TL09_all50","TL10_transfer","TL11_slew"):
        d,=base.glob("*_EXP-20261218-"+key)
        report(d)
        print(d)
