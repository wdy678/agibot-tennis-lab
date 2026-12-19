#!/usr/bin/env bash
set -uo pipefail

project_root="/data/wdy/Projects/agibot_tennis_lab"
python_bin="/data/wdy/miniconda3/envs/env_isaaclab/bin/python"
task_name="Agibot-A3-31dof-TableTennis-Racket-Fixed"
motion_dir="$project_root/source/agibot_tennis_lab/agibot_tennis_lab/tasks/table_tennis_fixed/robots/a3_31dof_racket/table_tennis"
checkpoint="$project_root/logs/rsl_rl/agibot_a3_omnihand_phase2_long/2026-10-22_00-05-25_serve_precision_resume/model_15549.pt"
visible_log="/data/wdy/tmp/omnihand_final_scene_visible.log"

cd "$project_root" || exit 1

echo "============================================================"
echo "Agibot 最终权重场景回放"
echo "权重: $checkpoint"
echo "日志: $visible_log"
echo "首次重建 RTX 着色器时，窗口可能显示无响应 1～3 分钟。"
echo "此时请选择‘等待’，不要选择‘强制退出’。"
echo "回放开始后，可在本终端按 Ctrl+C 结束。"
echo "============================================================"

PYTHONUNBUFFERED=1 "$python_bin" scripts/rsl_rl/play.py \
    --task "$task_name" \
    --motion_file_1 "$motion_dir/forehand_hit_v3.npz" \
    --motion_file_2 "$motion_dir/backhand_hit_v3.npz" \
    --checkpoint "$checkpoint" \
    2>&1 | tee "$visible_log"

status=${PIPESTATUS[0]}
echo
echo "Isaac Sim 已结束，退出码: $status"
read -r -p "按回车关闭这个终端……"
exit "$status"
