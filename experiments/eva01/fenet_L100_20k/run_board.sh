#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
PYTHON="$HOME/yolox_project/.venv/bin/python"
VARIANT=${1:-fixed}
case "$VARIANT" in original|fixed) ;; *) echo "variant는 original 또는 fixed"; exit 2;; esac
if [ ! -x "$PYTHON" ]; then echo "기존 보드 Python 경로 확인 필요"; exit 1; fi
LOG="runs/board_check_$(date +%Y%m%d_%H%M%S).log"
printf '진행 로그: %s\n' "$LOG"
printf '1/3: 원본 무결성·CPU 샘플 비교 및 정적 상수 접기 후보 검증\n'
CPU_ARGS=()
if [ "$VARIANT" = fixed ]; then CPU_ARGS+=(--prepare-fixed); fi
"$PYTHON" -u src/verify_cpu.py "${CPU_ARGS[@]}" 2>&1 | tee "$LOG"
printf '\n2/3: FENet RKNN 빌드 (%s)\n' "$VARIANT" | tee -a "$LOG"
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 1200s "$PYTHON" -u src/build_rknn.py --variant "$VARIANT" 2>&1 | tee -a "$LOG" | sed -u '/^D /d'
printf '\n3/3: 실제 보드 CORE0 실행·특징 비교\n' | tee -a "$LOG"
FEATURE="$HOME/yolox_project/experiments/eva01_board_k4_layout_v2/runs/npu_20261124_153821_484855/npu_output_nchw.npy"
TEST_ARGS=()
if [ -f "$FEATURE" ]; then
  TEST_ARGS+=(--feature "$FEATURE")
  printf '저장된 실제 EVA 보드 특징으로 FENet 연결도 추가 확인합니다.\n' | tee -a "$LOG"
fi
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s "$PYTHON" -u src/test_npu.py --variant "$VARIANT" "${TEST_ARGS[@]}" 2>&1 | tee -a "$LOG"
printf '\n컴파일러 CPU 배치·fallback 경고 발췌:\n'
grep -E 'CPU|fallback|exceeded|limitations' "$LOG" | tail -n 60 || true
printf '\nFENet 검사 완료. 코덱·서버·최종 탐지는 다음 단계입니다.\n'
