#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p runs
PYTHON="$HOME/yolox_project/.venv/bin/python"
VARIANT=${1:-fixed}
case "$VARIANT" in original|fixed) ;; *) echo "variant는 original 또는 fixed"; exit 2;; esac
LOG="runs/board_check_$(date +%Y%m%d_%H%M%S)_$$.log"
# 부모 셸과 자식 프로그램의 메시지를 한 번에 기록한다. 기존 로그는 보존한다.
(
  set -Eeuo pipefail
  STAGE="startup"
  on_error() {
    local code=$1
    trap - ERR
    printf '\n검사 중단: stage=%s exit_code=%s\n로그: %s\n' "$STAGE" "$code" "$LOG"
    if [ "$code" = 137 ]; then
      printf 'SIGKILL 계열 종료입니다. OOM 여부는 커널 기록의 시간/PID와 대조해야 합니다.\n'
    fi
    exit "$code"
  }
  trap 'on_error "$?"' ERR
  trap 'printf "\n사용자 중단: stage=%s exit_code=130\n" "$STAGE"; exit 130' INT
  export PYTHONFAULTHANDLER=1
  printf '진행 로그: %s\n' "$LOG"
  printf '검사 시작: %s\n' "$(date -Is)"
  printf 'Python: %s\n' "$PYTHON"
  if [ ! -x "$PYTHON" ]; then echo "기존 보드 Python 경로 확인 필요"; exit 1; fi
  STAGE="Python import diagnosis"
  printf '\n0/3: Python 시작·import·메모리·커널 OOM 기록 확인\n'
  /usr/bin/time -v timeout --signal=TERM --kill-after=10s 120s "$PYTHON" -X faulthandler -u src/diagnose_startup.py
  STAGE="CPU verification"
  printf '\n1/3: 원본 무결성·CPU 샘플 비교 및 정적 상수 접기 후보 검증\n'
  if [ "$VARIANT" = fixed ]; then
    /usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s "$PYTHON" -X faulthandler -u src/verify_cpu.py --prepare-fixed
  else
    /usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s "$PYTHON" -X faulthandler -u src/verify_cpu.py
  fi
  STAGE="RKNN build"
  printf '\n2/3: FENet RKNN 빌드 (%s)\n' "$VARIANT"
  /usr/bin/time -v timeout --signal=TERM --kill-after=30s 1200s "$PYTHON" -X faulthandler -u src/build_rknn.py --variant "$VARIANT"
  STAGE="RKNN runtime"
  printf '\n3/3: 실제 보드 CORE0 실행·특징 비교\n'
  FEATURE="$HOME/yolox_project/experiments/eva01_board_k4_layout_v2/runs/npu_20261124_153821_484855/npu_output_nchw.npy"
  if [ -f "$FEATURE" ]; then
    printf '저장된 실제 EVA 보드 특징으로 FENet 연결도 추가 확인합니다.\n'
    /usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s "$PYTHON" -X faulthandler -u src/test_npu.py --variant "$VARIANT" --feature "$FEATURE"
  else
    /usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s "$PYTHON" -X faulthandler -u src/test_npu.py --variant "$VARIANT"
  fi
  printf '\nFENet 검사 완료. 코덱·서버·최종 탐지는 다음 단계입니다.\n'
) 2>&1 | tee "$LOG" | sed -u '/^D /d'
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -ne 0 ]; then
  printf '\n실행기 종료 코드=%s. 위 마지막 단계와 로그를 확인하세요.\n' "$STATUS" | tee -a "$LOG"
  exit "$STATUS"
fi
printf '\n컴파일러 CPU 배치·fallback 경고 발췌:\n'
grep -E 'CPU|fallback|exceeded|limitations' "$LOG" | tail -n 60 || true
exit 0
