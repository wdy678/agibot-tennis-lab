"""Write a report only after the raw replay audit. Run-local and append-only."""
from pathlib import Path
import json
import numpy as np
from servo import audit


def read(root,name):
    return json.loads((root/(name+".json")).read_text())


def write(root,verdict,detail,coverage,next_step):
    d=Path(root).resolve()
    m,rows,score,review=[read(d,n) for n in ("manifest","episodes","metrics","review")]
    assert audit.sha(d/"episodes.json")==review["episodes_sha"]
    assert all(audit.sha(d/e["path"])==e["sha256"] and
               review["episodes"][e["key"]]["safe_pass"]==e["safe_pass"] for e in rows)
    assert score["launched"]==len(rows)==len(review["episodes"])
    planned=score["planned"]
    end=(d/"run.log").read_text().splitlines()[-1].split()[0]
    lines=[f"# {m['contract']} 开发筛查", "", "## 1. 结论", "",
           f"**Supported，分支 {score['branch']}。** {verdict}", "",d.name, "",
           "## 2. 实际执行","",f"UTC {m['started_utc']} 至 {end}。Git {m['commit']}，dirty={m['dirty']}。"
           f"Python {m['python'].split()[0]}，NumPy {m['numpy']}，MuJoCo {m['mujoco']}，SAPIEN {m['sapien']}。"
           "配置和初态检查见 frozen/config.json，合同、脚本、模型和输入校验值见 manifest.json。",
           "","原命令使用当前项目的 Python 环境与本地 SAPIEN 目录。下列为历史调用，复现时须改用新的目录名。",
           "","\x60\x60\x60bash","source scripts/table_lift/whole50_env.sh",
           'export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"',
           " ".join(m["command"]),"\x60\x60\x60","","## 3. 覆盖","",
           f"计划 {planned}，已启动 {len(rows)}，未启动 {len(score['missing'])}。开发 seed {m['seed']}，独立进程。正式 0。"
           f"复核 {review['frames']:,} 个物理帧和 {review['ticks']:,} 个控制周期。{coverage}"]
    if score["missing"]:
        lines+=["","未启动项目为 "+"、".join(score["missing"])+"。覆盖不全，不予验收。"]
    lines+=["","## 4–5. 结果与各桶指标","",
            "A 是张手对照，B 是抓球。S 为 MuJoCo，P 为 PhysX。每个标识均为一次独立启动，提前停止计失败。"
            "通过要求原事件链、足移与支撑、手桌净空和请求力矩达标，并且关节位置与速度无越界。"
            "峰值比是相对模型标称上限的比值。B 要求三指各 ≥0.02 N 连续 50 ms，1 cm 试提后抬至约 15 cm，保持 2 s。",
            "","| 条目 | 结果 | 三指最长 ms | 最大足移 mm | 最低手桌净空 mm | 峰值请求比 | 峰值速度比 | 保持 s |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for e in rows:
        outcome="通过" if e["safe_pass"] else ", ".join(e["failures"] or ["关节越界"])
        lines.append(f"| {e['key']} | {outcome} | {e['longest_tripod_ms']:.2f} | {e['max_feet_mm']:.3f} | "
                     f"{e['min_clearance_mm']:.3f} | {e['peak_ratio']:.4f} | {e['max_speed_ratio']:.4f} | {e['hold_s']:.2f} |")
    lines+=["","## 6–7. 失败原因和对照","",detail,""]
    for arm in "AB":
        sub=[e for e in rows if e["arm"]==arm]
        if sub:
            foot=[e["max_feet_mm"] for e in sub]
            lines.append(f"- {arm} 的记录数为 {len(sub)}，足移峰值均值 {np.mean(foot):.3f} mm，最大 {max(foot):.3f} mm。提前结束会缩短观察期。")
    lines+=["","## 8. 已测与未测","","仅限表内开发条件。没有独立多 seed 验证、实测动捕、真实触觉、底层驱动标定、训练或实机测试。"
             "各配置间不合并成功率。","", "## 9. 原始证据",""]
    lines += [f"- [{n}]({d/n})" for n in ("manifest.json","frozen/config.json","episodes.json","metrics.json","review.json","run.log")]
    lines+=["","逐回合原始记录按 episodes.json 内的 path 定位。","","## 10. 下一步","",next_step+
            " 本次不更新发球 PROJECT_STATUS.md，不改变正式基线。",""]
    with (d/"report.md").open("x") as file:
        file.write("\n".join(lines))
