#!/usr/bin/env bash
# Mac launcher: upload isolated validation assets, run on board, retrieve evidence.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ARCHIVE="$HERE/transfers/eva01_fenet_L100_full_validation_tools.tar.gz"
REMOTE=youngcc@100.106.42.54
RUN_ID="board_full_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$HERE/runs/$RUN_ID"
LOG="$HERE/runs/$RUN_ID/mac_check.log"
if [ ! -s "$ARCHIVE" ];then echo "전송 패키지 없음: $ARCHIVE";exit 2;fi
HASH=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}') || exit $?
EXPECTED=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$HERE/configs/delivery.json") || exit $?
if [ "$HASH" != "$EXPECTED" ];then echo '로컬 전달 패키지 해시 불일치';exit 2;fi
printf '맥북 로그: %s\n최종87k 별도 검증입니다. 서버는 켜지 않아도 됩니다. 현재20k 운영 모델은 유지합니다.\n' "$LOG"
scp -o ConnectTimeout=15 "$ARCHIVE" "$REMOTE:yolox_project/experiments/eva01_fenet_L100_full_validation_tools.tar.gz" 2>&1 | tee "$LOG"
CODE=${PIPESTATUS[0]};if [ "$CODE" -ne 0 ];then exit "$CODE";fi
ssh -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T "$REMOTE" \
  bash -s -- "$HASH" "$RUN_ID" < "$HERE/remote_check.sh" 2>&1 | tee -a "$LOG"
CODE=${PIPESTATUS[0]}
printf '\n보드 검사 종료 코드=%s. 결과 묶음을 내려받습니다.\n' "$CODE" | tee -a "$LOG"
scp -o ConnectTimeout=15 "$REMOTE:yolox_project/experiments/eva01_fenet_L100_full_validation/runs/$RUN_ID/results.tar.gz" \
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
 report=dest/'report.json'
 if report.is_file():
  r=json.loads(report.read_text());print('상태:',r['state'],'단계:',r.get('stage'))
  for row in r.get('samples',[]):print('sample',row['sample'],'relativeL2',row['vs_torch']['relative_l2'],'ms',row['npu_api_ms']['median'])
  if 'chain' in r:print('누적 상대L2:',r['chain']['vs_cpu_prefix_and_fenet']['relative_l2'])
  print('golden/HM 일치:',r.get('golden_hm_exact_match'))
 print('다운로드/내부 해시 검증 완료:',dest)
CHECK
  VERIFY=$?
  if [ "$VERIFY" -ne 0 ] && [ "$CODE" -eq 0 ];then CODE=$VERIFY;fi
else
  printf '결과 다운로드 실패. 보드 실행 로그: %s\n' "$LOG"
  if [ "$CODE" -eq 0 ];then CODE=$DOWNLOAD;fi
fi
printf '\n종료 코드=%s\n로그: %s\n' "$CODE" "$LOG"
exit "$CODE"
