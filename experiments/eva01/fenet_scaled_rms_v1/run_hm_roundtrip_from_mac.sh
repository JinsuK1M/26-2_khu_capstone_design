#!/usr/bin/env bash
# 맥북에서 실행. 기존 보드 코드/HM과 저장된 FENet 출력을 이용하며 모델은 변경하지 않는다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$HERE/src/check_hm_roundtrip.py"
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_hm_roundtrip_$(date +%Y%m%d_%H%M%S)_$$.log"
SCRIPT_HASH=$(shasum -a 256 "$SCRIPT" | awk '{print $1}') || exit $?
printf '맥북 저장 로그: %s\n저장된 FENet 출력 →10비트 타일 → HM 압축/복호화 시험(QP20)을 시작합니다.\n' "$LOG"
REMOTE="cd /home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1 && EVA_DIAGNOSTIC_SCRIPT_SHA256=$SCRIPT_HASH /usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s /home/youngcc/yolox_project/.venv/bin/python -X faulthandler -u - --qp 20"
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 "$REMOTE" < "$SCRIPT" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
printf '\n[맥북] 원격 명령 종료 코드=%s\n로그: %s\n' "$STATUS" "$LOG" | tee -a "$LOG"
exit "$STATUS"
