#!/usr/bin/env bash
# 맥북에서 실행. 정규화 입력부터 HM 비트스트림까지 실제로 연결하며 모델은 변경하지 않는다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$HERE/src/check_board_encode_path.py"
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_board_encode_$(date +%Y%m%d_%H%M%S)_$$.log"
SCRIPT_HASH=$(shasum -a 256 "$SCRIPT" | awk '{print $1}') || exit $?
printf '맥북 저장 로그: %s\n실제 k4 → FENet → 양자화 → HM 연속 부호화 시험(QP20)을 시작합니다.\n' "$LOG"
REMOTE="cd /home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1 && EVA_DIAGNOSTIC_SCRIPT_SHA256=$SCRIPT_HASH /usr/bin/time -v timeout --signal=TERM --kill-after=30s 600s /home/youngcc/yolox_project/.venv/bin/python -X faulthandler -u - --qp 20"
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 "$REMOTE" < "$SCRIPT" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
printf '\n[맥북] 원격 명령 종료 코드=%s\n로그: %s\n' "$STATUS" "$LOG" | tee -a "$LOG"
exit "$STATUS"
