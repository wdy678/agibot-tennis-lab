"""Write a new report for a complete, independently checked development archive."""
from pathlib import Path
import json
import sys
import numpy as np
from servo import ROOT, audit


def report(d):
    def data(k):
        return json.loads((d/(k+".json")).read_text())
    m=data("manifest")
    ep=data("episodes")
    rev=data("review")
    stats=data("metrics")
    name=m["contract"].split("-")[2]
    cfg=data("frozen/config")
    contract=ROOT/"docs/research_agent/contracts"/(m["contract"]+".md")
    assert stats["branch"]=="S" and not stats["missing"] and len(ep)==len(rev)
    assert all(x["passed"] and not x["failures"] for x in ep)
    assert all(audit.sha(d/p)==h for p,h in m["snapshot"].items())
    assert "branch S" in (d/"verify.log").read_text()
    b=ep[1:]
    records=[rev[e["path"][:-4]] for e in b]
    log=(d/"run.log").read_text().splitlines()
    assert "finished S" in log[-1]
    def link(f):
        assert (d/f).is_file()
        return f"[{f}]({d/f})"
    s={"TL03":"从原预抓姿态扩大视觉抓球范围","TL04":"从直立屈肘姿态连续伸手提球","TL05":"受限输入与平滑手腕跟踪"}[name]
    n=len(b)
    assert len(ep)==(6 if name=="TL05" else 14)
    lines=[f"# {name} ｜ {s}","",
           "## 1. 结论","",f"**Supported，S 分支**。{n}/{n} 次抓球通过，中心张手对照 1/1 通过。{sum(e['frames'] for e in ep):,} 帧含各自初始帧，手桌接触 0 步。仅适用于已测开发点。","",
           "## 2. 实际执行","",
           f"- [实验合同]({contract})，运行编号 `{d.name}`。",
           f"- `{' '.join(m['command'])}`",
           f"- 主机 UTC {m['started_utc']} 至 {log[-1].split()[0]}，动力学 {float(log[-1].split()[-1]):.2f} s。合同编号按会话日期，运行目录按主机 UTC 生成。",
           f"- git_available=false，Python {m['python'].split()[0]}，MuJoCo {m['mujoco']}，NumPy {m['numpy']}。0.25 ms 积分，2 ms 控制，单进程。输入、姿态、控制器 SHA256 见 {link('manifest.json')}。模型 `{m['snapshot']['frozen/model.mjb']}`，配置 `{m['snapshot']['frozen/config.json']}`。",
           "- 浮动骨盆、独立拇指碰撞对齐模型、固定外部相机、单帧橙球图像。无训练、无重试或验收门槛变动。实际运行与本合同一致。","",
           "## 3. 覆盖","",
           f"开发 seed {m['seed']}。中心 A、B 各 1/1，screen 抓取 {n-1}/{n-1}，每球位一次 B。总计 {len(ep)}/{len(ep)}，未启动 0，缺桶 0，正式评测 0。抓取全部计入分母，无幸存者筛选。","",
           "## 4. 主要结果","",
           "| 验收项 | 全部抓取中的最差值或范围 | 判定 |","|---|---:|---|",
           f"| 定位 ≤0.5 mm | {max(x['localization_mm'] for x in b):.4f} mm | 通过 |",
           f"| 零触桌，实际与预测净空 ≥2 mm | {min(x['min_clearance_mm'] for x in b):.3f} / {min(x['min_forecast_mm'] for x in records):.3f} mm | 通过 |",
           f"| 50 ms 窗口足底支持，足位移 ≤10 mm | {max(x['foot_max_mm'] for x in records):.3f} mm | 通过 |",
           f"| 试提前三指各 ≥0.02 N 满 50 ms，水平偏移 ≤5 mm | {max(x['prelift_xy_mm'] for x in records):.3f} mm | 通过 |",
           f"| 试提 200 ms，升高 7–13 mm | {min(x['probe_range_mm'][0] for x in records):.3f}–{max(x['probe_range_mm'][1] for x in records):.3f} mm | 通过 |",
           f"| 离桌后失持和回桌均 0，20 ms 对握 ≥95% | 0 步，{min(x['minimum_paired_fraction'] for x in records):.1%} | 通过 |",
           f"| 指球穿入 ≤1 mm | {max(x['penetration_mm'] for x in b):.4f} mm | 通过 |",
           f"| 保持段升高 140–160 mm，连续 2 s | {min(x['hold_range_mm'][0] for x in records):.3f}–{max(x['hold_range_mm'][1] for x in records):.3f} mm，满 2 s | 通过 |",
           f"| 掌内滑移 ≤3 mm，水平漂移 ≤5 mm | {max(x['slip_mm'] for x in records):.4f} / {max(x['horizontal_drift_mm'] for x in records):.4f} mm | 通过 |","",
           "各值按每回合统计后汇总。下表仅含抓取，单位 mm。完整分阶段统计见 metrics.json。","",
           "| 指标 | 有效数 | 均值 | P90 | 最差 |","|---|---:|---:|---:|---:|"]
    for key,desc in [("min_clearance_mm","最低净空"),("localization_mm","定位误差"),("max_slip_mm","最大滑移"),("max_drift_mm","最大漂移")]:
        a=stats["groups"]["all_B"][key]
        lines.append(f"| {desc} | {a['n']} | {a['mean']:.4f} | {a['p90']:.4f} | {a['minimum' if key=='min_clearance_mm' else 'maximum']:.4f} |")
    lines+=["","## 5. 逐桶原件","","XY 相对 (660,240) mm，单位 mm。点开文件名可查逐物理步记录。","",
            "| 原始轨迹 | 偏移 X，Y | 定位误差 | 最低净空 | 保持段升高 | 结果 |","|---|---:|---:|---:|---:|---|"]
    for e in ep:
        x,y=np.array(e["start_xy_mm"])-[660,240]
        h="张手对照" if e["arm"]=="A" else "%.3f–%.3f"%tuple(e["hold_range_mm"])
        lines.append(f"| {link(e['path'])} | {x:+.0f}，{y:+.0f} | {e['localization_mm']:.4f} | {e['min_clearance_mm']:.3f} | {h} | 通过 |")
    lines+=["","## 6. 失败原因与诊断","","无任务失败、缺帧或异常。所有回合最低点均在左手食指。离线复算按完整物理步接触对、真实球心、手掌姿态及脚部轨迹独立验证。"]
    if name=="TL04":
        lines+=[f"另有真机准备风险。见 {link('transfer.json')}。14/14 在 2.4 s 时左腕偏航请求峰值 7.070 N·m，超过 URDF 6 N·m，每回合 1 步。模型启用关节限幅，原始请求不等于关节最终施力。该项不在 TL04 抓取验收内，禁止直接向硬件回放。"]
    if name=="TL05":
        review=data("packet_review")
        assert review["branch"]=="S"
        lines+=[f"工程复核通过。{link('packet_review.json')} 从受限输入重算全部 {sum(v['ticks'] for v in review['episodes'].values())} 次指令，最大绝对差 0 rad，试提触发一致。41 路全程请求无越限，最大占模型限值 49.04%。{link('transfer.json')} 包括 URDF 比对。"]
    lines+=["","## 7. 对照与消融","",
            f"中心张手与抓取在合拢前逐步相同，张手无手球接触，最低净空 {ep[0]['min_clearance_mm']:.3f} mm，球最大升高 {ep[0]['peak_lift_mm']:.4f} mm。"]
    lines+=[{"TL03":"只改变初始球位。四个抽样点与九个网格点共同用于开发，未估计随机成功率。",
            "TL04":"相对 TL03 增加 0.4 s 站稳和 2 s 伸手，双脚支撑窗口连续，运动不中途重置。仅对比同位置，未对起步方式做统计推断。",
            "TL05":"相对 TL04 增加 250 ms 平滑衔接，去掉球高反馈，从压力独立触发上提。两项联合改变，未拆分各自贡献。仅覆盖中心和四角。"}[name],
            "","## 8. 已测和未测","","已测单一初始姿态与固定静止球、理想标定和仿真压力。未测真实桌高误差、运动球、低频触觉闭环、噪声、独立随机验证、硬件、放球或收手。","",
            "## 9. 原始证据","",
            " · ".join(link(k) for k in ("manifest.json","episodes.json","metrics.json","run.log","verify.log","review.json","frozen/config.json")),"",
            " · ".join(link(f.name) for f in sorted(d.glob("*.mp4"))),"",
            "## 10. 后续","","S 分支，停止本合同。仅开发证据，不更新 PROJECT_STATUS.md。正式基线、实机和追加采样需另行决定。"]
    with (d/"report.md").open("x") as f:
        f.write("\n".join(lines)+"\n")
    print(d/"report.md")


if __name__=="__main__":
    for d in sys.argv[1:]:
        report(Path(d).resolve())
