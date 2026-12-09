#!/usr/bin/env bash
set -euo pipefail

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$test_dir/../.." && pwd -P)

usage() {
  printf '用法 bash %s [--stage-diagnosis DIR]\n' "$0"
}

if [[ ${1:-} == --help && $# == 1 ]]; then
  usage
  exit 0
fi
if [[ ${1:-} == --stage-diagnosis && $# == 2 ]]; then
  exec bash "$test_dir/stage-probe.sh" "$2"
fi
if (( $# != 0 )); then
  usage >&2
  exit 2
fi

source "$repo_dir/scripts/node-config.sh"
mkdir -p -- "$arena_mr_trial_dir"
logs=$(mktemp -d "$arena_mr_trial_dir/arena-iluvatar-test5-t1.XXXXXX")
printf 'TEST5_MR_T1_LOG_DIR %s\n' "$logs"

read_result_dir() {
  local label=$1 log=$2 directory
  directory=$(sed -n "s/^${label} //p" "$log" | tail -n 1)
  if [[ -z "$directory" || ! -d "$directory" ]]; then
    printf '在 %s 中找不到 %s 对应的输出目录。\n' "$log" "$label" >&2
    return 1
  fi
  printf '%s\n' "$directory"
}

bash "$repo_dir/scripts/run-test5.sh" 2>&1 | tee "$logs/baseline.log"
work_dir=$(read_result_dir TEST5_MR_WORK_DIR "$logs/baseline.log")
four_layer_dir=$(read_result_dir TEST5_MR_4L_DIR "$logs/baseline.log")

bash "$test_dir/profile-audit.sh" "$four_layer_dir" "$work_dir/source" 2>&1 | tee "$logs/audit.log"
audit_dir=$(read_result_dir TEST5_MR_PROFILE_AUDIT_DIR "$logs/audit.log")

bash "$test_dir/check-tp-rules.sh" "$four_layer_dir" "$audit_dir" 2>&1 | tee "$logs/tp-rules.log"
tp_rules_dir=$(read_result_dir TEST5_MR_TP_RULES_DIR "$logs/tp-rules.log")

bash "$test_dir/stage-diagnosis.sh" "$tp_rules_dir" 2>&1 | tee "$logs/stage-diagnosis.log"
stage_diag_dir=$(read_result_dir TEST5_MR_STAGE_DIAG_DIR "$logs/stage-diagnosis.log")

bash "$test_dir/stage-probe.sh" "$stage_diag_dir" 2>&1 | tee "$logs/stage-probe.log"
