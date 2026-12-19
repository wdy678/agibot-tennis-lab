#!/usr/bin/env bash
set -u

training_unit="agibot-omnihand-training.service"
training_log="/data/wdy/tmp/omnihand_phase2_resume_20261022.log"
run_dir="/data/wdy/Projects/agibot_tennis_lab/logs/rsl_rl/agibot_a3_omnihand_phase2_long"
watcher_log="/data/wdy/tmp/shutdown_after_phase2.log"
final_iteration="15549"

printf '%s watcher_started\n' "$(date --iso-8601=seconds)" >> "$watcher_log"

while systemctl --user is-active --quiet "$training_unit"; do
    sleep 30
done

final_model="$(find "$run_dir" -path '*serve_precision_resume*' -type f -name "model_${final_iteration}.pt" -print -quit 2>/dev/null)"
if grep -a -q "Learning iteration ${final_iteration}/15550" "$training_log" && [[ -n "$final_model" ]]; then
    printf '%s clean_training_completion model=%s powering_off\n' \
        "$(date --iso-8601=seconds)" "$final_model" >> "$watcher_log"
    sync
    /usr/bin/systemctl poweroff
else
    printf '%s shutdown_cancelled training_not_cleanly_complete\n' \
        "$(date --iso-8601=seconds)" >> "$watcher_log"
    exit 1
fi
