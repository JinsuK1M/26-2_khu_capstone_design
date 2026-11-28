#!/usr/bin/env bash
# 맥북에서 실행. 이미 CPU 검증된 정적 FENet을 보드에서 변환/실행하고 Mac에 기록한다.
set -uo pipefail
MODE=${1:-all}
case "$MODE" in all|test) ;; *) printf '사용법: bash %s [all|test]\n' "$0"; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_npu_check_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '맥북 저장 로그: %s\n' "$LOG"
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 bash -s -- "$MODE" <<'BOARD' 2>&1 | tee "$LOG"
set -Eeuo pipefail
MODE=$1
ROOT=/home/youngcc/yolox_project/experiments/eva01_fenet_L100_20k
PYTHON=/home/youngcc/yolox_project/.venv/bin/python
cd "$ROOT"
STAGE=preflight
on_exit() {
    code=$?
    trap - EXIT
    printf '\n[보드] 단계=%s, 종료 코드=%s, 시각=' "$STAGE" "$code"
    date -Is
    exit "$code"
}
trap on_exit EXIT
printf '[보드] RKNN 검사 준비: '
date -Is
printf '[보드] 부팅 ID: '
cat /proc/sys/kernel/random/boot_id
free -h
if pgrep -f '^/home/youngcc/yolox_project/.venv/bin/python .*src/(verify_cpu|build_rknn|test_npu)\.py' >/dev/null; then
    printf '[보드] 기존 검사 프로세스가 있습니다. 중복 실행을 중단합니다.\n'
    exit 3
fi
printf '\n[보드] 검사 코드 해시 확인\n'
printf '%s  %s\n' '5492d668ada6208e879ae22a4fde28cb14e624c4af3d6fc2f6d313b93dd08862' 'src/common.py' | sha256sum -c -
printf '%s  %s\n' 'eea5a880600e7a5b0bdb50428daef6f26fe2f789f5c25692b91a2bb890b73efc' 'src/build_rknn.py' | sha256sum -c -
printf '%s  %s\n' 'c2838ea988673cbc1bcb0eb8cb48efce9cfc698c006b6bf9eb112a02e129426c' 'src/test_npu.py' | sha256sum -c -
printf '\n[보드] CPU 검증 완료 기록과 현재 정적 ONNX 일치 확인\n'
python3 -u - <<'PREFLIGHT'
from pathlib import Path
import hashlib,json
root = Path.cwd()
meta = json.loads((root/'configs/fixed_model.json').read_text())
fixed = root/'models/fenet_eva_k4_fixed.onnx'
digest = hashlib.sha256(fixed.read_bytes()).hexdigest()
if meta['onnx_sha256'] != digest:
    raise RuntimeError('정적 ONNX 해시 불일치. 빌드하지 않습니다.')
if meta['parent_onnx_sha256'] != 'e8ac1c4f9efa2051f2202784abe16d5d2ccc4eadc9402562133f62ea1bfa11cd':
    raise RuntimeError('정적 ONNX의 원본 해시 불일치.')
matched = None
for path in sorted((root/'runs').glob('cpu_*/report.json'), key=lambda p:p.stat().st_mtime, reverse=True):
    try:
        report = json.loads(path.read_text())
    except (OSError,UnicodeError,json.JSONDecodeError):
        continue
    if report.get('state') == 'completed' and report.get('fixed_model',{}).get('onnx_sha256') == digest:
        if len(report.get('fixed_vs_torch',[])) == 3 and len(report.get('original_vs_torch',[])) == 3:
            matched = path
            break
if matched is None:
    raise RuntimeError('현재 정적 ONNX와 일치하는 CPU 검사 완료 기록이 없습니다.')
print('CPU 검사 기록:',matched,flush=True)
print('현재 보드 정적 ONNX SHA256:',digest,flush=True)
print('Mac 생성 파일과 해시가 같을 필요는 없습니다. 이 보드에서 CPU 검증된 파일을 사용합니다.',flush=True)
PREFLIGHT
sync
if [ "$MODE" = all ]; then
    STAGE='RKNN build'
    printf '\n[보드] 1/2: 정적 FENet RKNN 변환 (최대 1200초, 정상 소요시간을 의미하지 않음)\n'
    /usr/bin/time -v timeout --signal=TERM --kill-after=30s 1200s \
        "$PYTHON" -X faulthandler -u src/build_rknn.py --variant fixed
    sync
else
    printf '\n[보드] 기존 빌드를 사용해 실행 검사만 수행합니다.\n'
fi
STAGE='RKNN runtime'
printf '\n[보드] 2/2: 실제 CORE0 실행·특징 비교 (최대 300초)\n'
FEATURE=/home/youngcc/yolox_project/experiments/eva01_board_k4_layout_v2/runs/npu_20261124_153821_484855/npu_output_nchw.npy
EXTRA=()
if [ -f "$FEATURE" ]; then
    EXTRA=(--feature "$FEATURE")
    printf '[보드] 저장된 EVA 보드 특징으로 FENet 연결도 추가 확인합니다.\n'
fi
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s \
    "$PYTHON" -X faulthandler -u src/test_npu.py --variant fixed "${EXTRA[@]}"
sync
STAGE=completed
printf '\n[보드] FENet 변환·실행·잠정 수치 점검 통과. 코덱·DRNet·최종 탐지·mAP 검증은 별도입니다.\n'
BOARD
STATUS=${PIPESTATUS[0]}
printf '\n[맥북] 원격 명령 종료 코드=%s\n로그: %s\n' "$STATUS" "$LOG" | tee -a "$LOG"
if [ "$STATUS" -eq 255 ]; then
    printf 'SSH 연결이 종료됐습니다. 이 코드만으로 보드 재부팅을 확정하지 않습니다.\n' | tee -a "$LOG"
fi
exit "$STATUS"
