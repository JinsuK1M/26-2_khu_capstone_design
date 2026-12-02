#!/usr/bin/env bash
# Mac: full87k camera test with loopback preview. Old20k tools remain intact.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ARCHIVE="$HERE/eva01_fcm_camera_full87k_tools.tar.gz"
REMOTE=youngcc@100.106.42.54
RUN_ID="camera_full_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$HERE/runs/$RUN_ID"
LOG="$HERE/runs/$RUN_ID/mac_camera.log"
test -s "$ARCHIVE" || { echo "전달 도구 없음: $ARCHIVE";exit 2; }
HASH=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}') || exit $?
EXPECTED=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$HERE/configs/delivery.json") || exit $?
if [ "$HASH" != "$EXPECTED" ];then echo '전달 도구 해시 불일치';exit 2;fi
printf '맥북 로그: %s\n최종87k 카메라60초. 서버는 같은 최종 DRNet으로 유지하세요.\n미리보기: http://127.0.0.1:8087\n다른 카메라 프로그램은 먼저 종료해 주세요.\n' "$LOG"
scp -o ConnectTimeout=15 "$ARCHIVE" "$REMOTE:yolox_project/experiments/eva01_fcm_camera_full87k_tools.tar.gz" 2>&1 | tee "$LOG"
CODE=${PIPESTATUS[0]};if [ "$CODE" -ne 0 ];then exit "$CODE";fi
ssh -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes -L 127.0.0.1:8087:127.0.0.1:8087 -T "$REMOTE" \
  bash -s -- "$HASH" "$RUN_ID" < "$HERE/remote_camera.sh" 2>&1 | tee -a "$LOG"
CODE=${PIPESTATUS[0]}
printf '\n통신 검사 종료 코드=%s. 결과를 내려받습니다.\n' "$CODE" | tee -a "$LOG"
scp -o ConnectTimeout=15 "$REMOTE:yolox_project/experiments/eva01_fcm_camera_full87k/runs/$RUN_ID/results.tar.gz" \
  "$HERE/runs/$RUN_ID/results.tar.gz" 2>&1 | tee -a "$LOG"
DOWNLOAD=${PIPESTATUS[0]}
if [ "$DOWNLOAD" -eq 0 ];then
  python3 - "$HERE/runs/$RUN_ID/results.tar.gz" <<'CHECK'
from pathlib import Path,PurePosixPath
import tarfile,json,hashlib,sys
p=Path(sys.argv[1]);dest=p.parent/'board_results'
with tarfile.open(p,'r:gz') as tf:
 members=tf.getmembers()
 if len({m.name for m in members})!=len(members):raise RuntimeError('중복 결과 경로')
 for m in members:
  n=PurePosixPath(m.name)
  if not m.isfile() or len(n.parts)!=1 or n.is_absolute() or '..' in n.parts:raise RuntimeError('잘못된 결과 경로')
 data={m.name:tf.extractfile(m).read() for m in members}
 manifest=json.loads(data['result_manifest.json'])
 for name,v in manifest.items():
  b=data[name]
  if len(b)!=v['bytes'] or hashlib.sha256(b).hexdigest()!=v['sha256']:raise RuntimeError('결과 해시 불일치: '+name)
 dest.mkdir()
 for name,b in data.items():(dest/name).write_bytes(b)
 if 'report.json' in data:
  r=json.loads(data['report.json']);print('상태:',r['state'],'처리 프레임:',r.get('processed_frames',0))
  print(json.dumps(r.get('medians',{}),ensure_ascii=False,indent=2))
 print('다운로드/내부 해시 검증 완료:',dest)
CHECK
  VERIFY=$?
  if [ "$VERIFY" -ne 0 ] && [ "$CODE" -eq 0 ];then CODE=$VERIFY;fi
else
  echo '다운로드 실패. 위 맥북 로그를 확인하세요.'
  if [ "$CODE" -eq 0 ];then CODE=$DOWNLOAD;fi
fi
printf '\n종료 코드=%s\n로그: %s\n' "$CODE" "$LOG"
exit "$CODE"
