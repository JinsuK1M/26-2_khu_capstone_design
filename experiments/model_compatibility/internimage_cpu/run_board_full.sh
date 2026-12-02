#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p reports models
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="reports/board_full_${STAMP}.log"
{
  date -Is
  uname -a
  free -h
  cat /proc/swaps
  echo "전체 CPU FP32, 640x640, batch1; 메모리 상한 설정 없음"
} > "$LOG"
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 1800s \
  .venv_full/bin/python -u src/run_full_model_cpu.py \
  --checkpoint models/dino_h.pth >> "$LOG" 2>&1
STATUS=$?
printf '\nexit_code=%s\n' "$STATUS" >> "$LOG"
free -h >> "$LOG"
dmesg --ctime 2>&1 | tail -n 100 > "reports/kernel_${STAMP}.log"
tail -n 70 "$LOG"
printf '\n종료 코드: %s\n로그: %s\n' "$STATUS" "$LOG"
exit "$STATUS"
