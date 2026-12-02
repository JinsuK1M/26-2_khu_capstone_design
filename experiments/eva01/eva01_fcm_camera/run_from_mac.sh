#!/usr/bin/env bash
# 맥북에서 실행. 서버가 L100 2만 장 DRNet으로 켜져 있어야 한다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_camera_$(date +%Y%m%d_%H%M%S)_$$.log"
ARCHIVE="$HERE/eva01_fcm_camera_tools.tar.gz"
test -s "$ARCHIVE" || { echo "전달 도구 없음: $ARCHIVE"; exit 2; }
HASH=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}') || exit $?
printf '맥북 저장 로그: %s\n카메라 시험60초. 미리보기: http://127.0.0.1:8086\n다른 카메라 프로그램은 먼저 종료해 주세요.\n' "$LOG"
scp -o ConnectTimeout=15 "$ARCHIVE" youngcc@100.106.42.54:yolox_project/experiments/eva01_fcm_camera_tools.tar.gz 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
INSTALL="import hashlib,io,json,os,pathlib,tarfile; root=pathlib.Path.home()/'yolox_project/experiments'; data=(root/'eva01_fcm_camera_tools.tar.gz').read_bytes(); assert hashlib.sha256(data).hexdigest()=='$HASH', '압축파일 해시 불일치'; archive=tarfile.open(fileobj=io.BytesIO(data),mode='r:gz'); members=archive.getmembers(); assert all(m.isfile() and not pathlib.PurePosixPath(m.name).is_absolute() and '..' not in pathlib.PurePosixPath(m.name).parts and (m.name.startswith('eva01_fcm_camera/') or m.name=='eva01_fenet_scaled_rms_v1/src/check_board_encode_path.py') for m in members), '전달 파일 경로/형식 오류'; files={m.name:archive.extractfile(m).read() for m in members}; manifest=json.loads(files.pop('eva01_fcm_camera/configs/delivery_manifest.json')); assert set(files)==set(manifest), '전달 목록 불일치'; assert all(len(b)==manifest[n]['bytes'] and hashlib.sha256(b).hexdigest()==manifest[n]['sha256'] for n,b in files.items()), '내부 파일 해시 불일치'; assert all(not (root/n).exists() or (root/n).read_bytes()==b for n,b in files.items()), '기존 통신 도구와 내용이 다릅니다. 덮어쓰지 않습니다.'; [( (root/n).parent.mkdir(parents=True,exist_ok=True), (root/n).write_bytes(b)) for n,b in files.items()]; os.sync(); print('새 통신 도구 설치·파일 검증 완료:',len(files),'개',flush=True)"
ssh -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 "/home/youngcc/yolox_project/.venv/bin/python -u -" <<< "$INSTALL" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
REMOTE="cd /home/youngcc/yolox_project/experiments/eva01_fcm_camera && /usr/bin/time -v timeout --signal=TERM --kill-after=15s 300s /home/youngcc/yolox_project/.venv/bin/python -X faulthandler -u src/live_camera.py --seconds 60 --preview-port 8086"
ssh -o ConnectTimeout=15 -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -L 127.0.0.1:8086:127.0.0.1:8086 -T youngcc@100.106.42.54 "$REMOTE" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
printf '\n카메라 시험 종료 코드=%s\n로그: %s\n' "$STATUS" "$LOG" | tee -a "$LOG"
exit "$STATUS"
