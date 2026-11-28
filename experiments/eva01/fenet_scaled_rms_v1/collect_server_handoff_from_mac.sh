#!/usr/bin/env bash
# 맥북에서 실행. 보드의 검증 샘플을 묶어 맥북에만 내려받는다. 팀원에게 보내지 않는다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$HERE/src/pack_server_handoff.py"
NAME=eva01_L100_20k_qp20_board_handoff_20261129_015932.tar.gz
mkdir -p "$HERE/runs" "$HERE/transfers"
LOG="$HERE/runs/mac_handoff_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '맥북 저장 로그: %s\n보드에서 자료를 묶고 맥북으로 내려받습니다.\n' "$LOG"
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 \
    '/home/youngcc/yolox_project/.venv/bin/python -u -' < "$SCRIPT" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -ne 0 ]; then printf '자료 준비 실패. 로그: %s\n' "$LOG";exit "$STATUS";fi
EXPECTED=$(awk -F= '/^HANDOFF_ARCHIVE_SHA256=/{print $2}' "$LOG" | tail -n 1)
if [[ ! "$EXPECTED" =~ ^[0-9a-f]{64}$ ]]; then printf '보드 묶음 해시를 확인할 수 없습니다.\n';exit 2;fi
DEST="$HERE/transfers/$NAME"
PART="$DEST.$$.part"
printf '\n자료 다운로드를 위해 보드 비밀번호를 한 번 더 입력하세요.\n'
scp "youngcc@100.106.42.54:/home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1/transfers/$NAME" "$PART" || exit $?
ACTUAL=$(shasum -a 256 "$PART" | awk '{print $1}') || exit $?
if [ "$ACTUAL" != "$EXPECTED" ]; then printf '다운로드 해시 불일치. 임시 파일은 보관했습니다: %s\n' "$PART";exit 2;fi
python3 - "$PART" <<'VERIFY'
import sys,tarfile,json,hashlib
from pathlib import PurePosixPath
with tarfile.open(sys.argv[1],'r:gz') as tf:
    members=tf.getmembers()
    if len(members)!=len({m.name for m in members}):raise RuntimeError('중복 파일 이름')
    for m in members:
        if not m.isfile() or PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts:raise RuntimeError('예상하지 않은 파일 경로/형식')
    manifest=json.loads(tf.extractfile('manifest.json').read())
    if {m.name for m in members}!=set(manifest['files'])|{'manifest.json'}:raise RuntimeError('묶음 파일 목록 불일치')
    for name,meta in manifest['files'].items():
        value=tf.extractfile(name).read()
        if len(value)!=meta['bytes'] or hashlib.sha256(value).hexdigest()!=meta['sha256']:raise RuntimeError('내부 해시/크기 불일치: '+name)
print('다운로드와 내부 파일 전체 검증 완료:',len(manifest['files']),'개')
VERIFY
STATUS=$?
if [ "$STATUS" -ne 0 ]; then exit "$STATUS";fi
if [ -e "$DEST" ]; then
    OLD=$(shasum -a 256 "$DEST" | awk '{print $1}') || exit $?
    if [ "$OLD" = "$EXPECTED" ]; then rm "$PART";else mv "$DEST" "$DEST.before_$(date +%Y%m%d_%H%M%S)_$$.bak" && mv "$PART" "$DEST" || exit $?;fi
else mv "$PART" "$DEST" || exit $?;fi
printf '\n맥북 전달 파일: %s\nSHA256: %s\n팀원에게 자동 전송하지 않았습니다.\n' "$DEST" "$EXPECTED" | tee -a "$LOG"
