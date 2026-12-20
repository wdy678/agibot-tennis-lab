"""Report per-trial force histories, including failures and sensor saturation."""
import json
from pathlib import Path
import sys

import numpy as np
from pair_report import read
from servo import audit
from sensor_screen import GRAM
from criteria import TRIPOD


def evidence(root):
    root = Path(root)
    review = read(root, "review")
    assert audit.sha(root/"episodes.json") == review["episodes_sha"]
    results = {}
    for e in read(root, "episodes"):
        if e["arm"] != "B":
            continue
        assert audit.sha(root/e["path"]) == e["sha256"]
        with np.load(root/e["path"]) as z:
            forces = z["force"][:, TRIPOD]
            np.testing.assert_array_equal(forces.max(0), e["peak_N"])
            ticks = z["ticks"]
            if e["domain"] == "S":
                ticks = np.maximum(0, ticks-1)
            loads = forces[ticks]
            dt = np.diff(z["command"][:, [35, 38]], axis=0)
            result = dict(peak_N=e["peak_N"], samples=len(loads),
                          over_range=(loads > GRAM * 255).sum(0).tolist(),
                          max_pip_step_rad=float(np.max(abs(dt))),
                          terminal_speed_mm_s=e["last_speed_mm_s"],
                          terminal_step=e["steps"], passed=e["safe_pass"])
            if e["hold_s"] == 2.:
                hold = forces[-8000:]
                assert len(hold) == 8000
                result.update(hold_mean_N=hold.mean(0).tolist(),
                              hold_p95_N=np.quantile(hold, .95, axis=0).tolist())
            results[e["key"]] = result
    data = dict(script_sha=audit.sha(Path(__file__)), episodes_sha=review["episodes_sha"],
                order=["thumb", "index", "ring"], range_N=255*GRAM, trials=results)
    path = root/"force_review.json"
    if not path.exists():
        with path.open("x") as stream:
            json.dump(data, stream, indent=2)
    assert data == read(root, "force_review")
    return results


def details(root):
    results = evidence(root)
    if not results:
        return ""
    def fmt(values):
        return " / ".join(f"{x:.3f}" for x in values) if values else "无完整保持"
    lines = ["", "各指顺序为拇指、食指、无名指。全程峰值与末两秒的均值和 P95 来自物理帧，单位 N。"
             "仅对完成保持的记录给出保持段力，提前触发的失败仍计失败。超量程统计为各指按 50 Hz 抽样时"
             "超过单点 255 g 合成上限的次数，包含理想组的离线估算，不能作为硬件量程。另见 force_review.json。",
             "", "| B 条目 | 峰值 | 保持均值 | 保持 P95 | 超量程次 / 采样数 |", "|---|---|---|---|---|"]
    for key, item in results.items():
        lines.append(f"| {key} | {fmt(item['peak_N'])} | {fmt(item.get('hold_mean_N'))} | "
                     f"{fmt(item.get('hold_p95_N'))} | {item['over_range']} / {item['samples']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        print(details(Path(folder)))
