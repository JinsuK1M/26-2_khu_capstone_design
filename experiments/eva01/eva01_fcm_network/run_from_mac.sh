#!/usr/bin/env bash
# 맥북에서 실행. 모델은 전송/변환하지 않고 새 통신 시험 도구만 설치한다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${1:-both}
case "$MODE" in saved|board|both) ;; *) echo '사용법: bash run_from_mac.sh [saved|board|both]'; exit 2 ;; esac
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_network_$(date +%Y%m%d_%H%M%S)_$$.log"
ARCHIVE="$HERE/eva01_fcm_network_tools.tar.gz"
test -s "$ARCHIVE" || { echo "전달 도구가 없습니다: $ARCHIVE"; exit 2; }
HASH=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}') || exit $?
printf '맥북 저장 로그: %s\n서버가 eva_fcm / L100 2만 장 DRNet으로 켜져 있어야 합니다.\n' "$LOG"
scp -o ConnectTimeout=15 "$ARCHIVE" youngcc@100.106.42.54:yolox_project/experiments/eva01_fcm_network_tools.tar.gz 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
# 도구 설치는 파일별 해시 검사 후 실시. 기존에 내용이 다른 파일은 덮어쓰지 않는다.
INSTALL="import hashlib,io,json,os,pathlib,tarfile; root=pathlib.Path.home()/'yolox_project/experiments'; data=(root/'eva01_fcm_network_tools.tar.gz').read_bytes(); assert hashlib.sha256(data).hexdigest()=='$HASH', '압축파일 해시 불일치'; archive=tarfile.open(fileobj=io.BytesIO(data),mode='r:gz'); members=archive.getmembers(); assert all(m.isfile() and not pathlib.PurePosixPath(m.name).is_absolute() and '..' not in pathlib.PurePosixPath(m.name).parts and (m.name.startswith('eva01_fcm_network/') or m.name=='eva01_fenet_scaled_rms_v1/src/check_board_encode_path.py') for m in members), '전달 파일 경로/형식 오류'; files={m.name:archive.extractfile(m).read() for m in members}; manifest=json.loads(files.pop('eva01_fcm_network/configs/delivery_manifest.json')); assert set(files)==set(manifest), '전달 목록 불일치'; assert all(len(b)==manifest[n]['bytes'] and hashlib.sha256(b).hexdigest()==manifest[n]['sha256'] for n,b in files.items()), '내부 파일 해시 불일치'; assert all(not (root/n).exists() or (root/n).read_bytes()==b for n,b in files.items()), '기존 통신 도구와 내용이 다릅니다. 덮어쓰지 않습니다.'; [( (root/n).parent.mkdir(parents=True,exist_ok=True), (root/n).write_bytes(b)) for n,b in files.items()]; os.sync(); print('새 통신 도구 설치·파일 검증 완료:',len(files),'개',flush=True)"
ssh -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 "/home/youngcc/yolox_project/.venv/bin/python -u -" <<< "$INSTALL" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
if [ "$MODE" = both ]; then MODES='saved board'; else MODES="$MODE"; fi
for SOURCE in $MODES; do
    printf '\n[맥북] %s 시험 시작\n' "$SOURCE" | tee -a "$LOG"
    REMOTE="cd /home/youngcc/yolox_project/experiments/eva01_fcm_network && /usr/bin/time -v timeout --signal=TERM --kill-after=15s 600s /home/youngcc/yolox_project/.venv/bin/python -X faulthandler -u src/check_network.py --source $SOURCE --repeat 3"
    ssh -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 "$REMOTE" 2>&1 | tee -a "$LOG"
    STATUS=${PIPESTATUS[0]}
    if [ "$STATUS" -ne 0 ]; then
        printf '\n시험 중단: source=%s exit_code=%s\n로그: %s\n' "$SOURCE" "$STATUS" "$LOG" | tee -a "$LOG"
        exit "$STATUS"
    fi
done
printf '\n선택한 시험 완료. 로그: %s\n' "$LOG" | tee -a "$LOG"
