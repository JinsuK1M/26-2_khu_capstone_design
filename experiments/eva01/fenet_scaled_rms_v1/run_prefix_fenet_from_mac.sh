#!/usr/bin/env bash
# Mac에서 실행. 기존 보드 모델을 다시 변환하지 않고 검사 코드만 SSH로 전달한다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$HERE/src/check_prefix_fenet_chain.py"
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_prefix_fenet_$(date +%Y%m%d_%H%M%S)_$$.log"
SCRIPT_HASH=$(shasum -a 256 "$SCRIPT" | awk '{print $1}') || exit $?
printf '맥북 저장 로그: %s\n기존 모델로 k4 → FENet 연속 실행을 검사합니다.\n' "$LOG"
REMOTE="cd /home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1 && /usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s /home/youngcc/yolox_project/.venv/bin/python -X faulthandler -u - $SCRIPT_HASH"
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 "$REMOTE" < "$SCRIPT" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
printf '\n[맥북] 원격 명령 종료 코드=%s\n로그: %s\n' "$STATUS" "$LOG" | tee -a "$LOG"
exit "$STATUS"
