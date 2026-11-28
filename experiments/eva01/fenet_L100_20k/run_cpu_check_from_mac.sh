#!/usr/bin/env bash
# 맥북에서 실행. 보드 검사 출력을 맥북에 보관하며 기존 실험 결과는 삭제하지 않는다.
set -uo pipefail
MODE=${1:-check}
case "$MODE" in check|--repair) ;; *) printf '사용법: bash %s [--repair]\n' "$0"; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_cpu_check_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '맥북 저장 로그: %s\n' "$LOG"
run_check() {
    if [ "$MODE" = --repair ]; then
        ARCHIVE="$HERE/../eva01_fenet_L100_20k_bundle_data.tar.gz"
        LOCAL_HASH=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}') || return $?
        if [ "$LOCAL_HASH" != efa0c817f5f1ee15e4b11c625dcb4cb0aec8a88b4cf8096053432f0bdbb8b3c9 ]; then
            printf '[맥북] 원본 압축파일 해시 불일치. 전송하지 않습니다.\n'
            return 2
        fi
        LOCAL_HASH=$(shasum -a 256 "$HERE/src/repair_bundle_manifest.py" | awk '{print $1}') || return $?
        if [ "$LOCAL_HASH" != b74696384f4555f323b4f8f785b954b9aa72429e525498bccf9223dd2fe4d958 ]; then
            printf '[맥북] 복구 도구 해시 불일치. 전송하지 않습니다.\n'
            return 2
        fi
        printf '[맥북] 정상 데이터와 복구 도구 재전송 시작 (약 77MiB). 비밀번호 입력이 필요합니다.\n'
        scp "$ARCHIVE" "$HERE/src/repair_bundle_manifest.py" \
            youngcc@100.106.42.54:~/yolox_project/experiments/ || return $?
        printf '[맥북] 전송 완료. 보드 검사 연결을 위해 비밀번호를 한 번 더 입력하세요.\n'
    fi
    ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 bash -s -- "$MODE" <<'BOARD'
set -Eeuo pipefail
MODE=$1
ROOT=/home/youngcc/yolox_project/experiments/eva01_fenet_L100_20k
PYTHON=/home/youngcc/yolox_project/.venv/bin/python
cd "$ROOT"
on_exit() {
    code=$?
    trap - EXIT
    printf '\n[보드] 종료 코드=%s, 시각=' "$code"
    date -Is
    exit "$code"
}
trap on_exit EXIT
printf '[보드] CPU 검사 준비: '
date -Is
printf '[보드] 부팅 ID: '
cat /proc/sys/kernel/random/boot_id
printf '[보드] 부팅 시각: '
uptime -s
free -h
findmnt -T "$ROOT"
df -h "$ROOT"
if pgrep -f '^/home/youngcc/yolox_project/.venv/bin/python .*src/(verify_cpu|build_rknn|test_npu)\.py' >/dev/null; then
    printf '[보드] 기존 검사 프로세스가 있습니다. 중복 실행을 중단합니다.\n'
    exit 3
fi
printf '\n[보드] 복구 전 실제 파일 크기 (읽기만 수행)\n'
python3 -u - <<'SIZES'
from pathlib import Path
import json
root = Path('/home/youngcc/yolox_project/experiments/eva01_fenet_L100_20k')
expected = {'coco500_ids.txt': 3404, 'fenet_eva_k4.onnx': 77975234, 'samples/input_0.npy': 2726016, 'samples/input_1.npy': 2726016, 'samples/input_2.npy': 2726016, 'samples/output_torch_0.npy': 147584, 'samples/output_torch_1.npy': 147584, 'samples/output_torch_2.npy': 147584, 'spec.json': 1471, 'verify_onnx.py': 2486}
for name, size in expected.items():
    path = root / 'bundle' / name
    try:
        info = path.stat()
        print(f'{name}: 실제={info.st_size}B / 기대={size}B / 할당블록={info.st_blocks}', flush=True)
    except OSError as error:
        print(f'{name}: {error!r}', flush=True)
SIZES
if [ "$MODE" = --repair ]; then
    printf '\n[보드] 전달 복구 도구 검증\n'
    printf '%s  %s\n' 'b74696384f4555f323b4f8f785b954b9aa72429e525498bccf9223dd2fe4d958' '../repair_bundle_manifest.py' | sha256sum -c -
    cp ../repair_bundle_manifest.py src/repair_bundle_manifest.py
    printf '\n[보드] 원본 해시 확인 및 백업 후 복구\n'
    "$PYTHON" -u src/repair_bundle_manifest.py \
        --restore-archive ../eva01_fenet_L100_20k_bundle_data.tar.gz
fi
printf '\n[보드] 파일 저장 반영 요청(sync)\n'
sync
printf '\n[보드] 저장 반영 후 전체 무결성 재확인\n'
"$PYTHON" -u src/repair_bundle_manifest.py
printf '\n[보드] CPU 검사 코드 무결성 확인\n'
printf '%s  %s\n' '5492d668ada6208e879ae22a4fde28cb14e624c4af3d6fc2f6d313b93dd08862' 'src/common.py' | sha256sum -c -
printf '%s  %s\n' '5b1af2b24d957e3886c02b4569583ccaacc3ce2c99e623a028c05b3c0868cf5f' 'src/verify_cpu.py' | sha256sum -c -
printf '\n[보드] CPU 샘플 비교 및 정적 ONNX 검증 (최대 300초)\n'
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 300s \
    "$PYTHON" -X faulthandler -u src/verify_cpu.py --prepare-fixed
printf '\n[보드] CPU 검사 통과. RKNN 변환과 NPU 실행은 아직 하지 않았습니다.\n'
BOARD
}
run_check 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
printf '\n[맥북] 전송/원격 명령 종료 코드=%s\n로그: %s\n' "$STATUS" "$LOG" | tee -a "$LOG"
if [ "$STATUS" -eq 255 ]; then
    printf 'SSH 연결이 종료됐습니다. 이 코드만으로 보드 재부팅을 확정하지 않습니다.\n' | tee -a "$LOG"
fi
exit "$STATUS"
