#!/usr/bin/env bash
# Called on Orange Pi through SSH. Never changes the 20k live configuration.
set -Eeuo pipefail
EXPECTED_ARCHIVE=$1
RUN_ID=$2
case "$RUN_ID" in board_full_[0-9_]*) ;; *) echo 'Invalid run identifier';exit 2;; esac
ROOT="$HOME/yolox_project/experiments/eva01_fenet_L100_full_validation"
ARCHIVE="$HOME/yolox_project/experiments/eva01_fenet_L100_full_validation_tools.tar.gz"
PYTHON="$HOME/yolox_project/.venv/bin/python"
"$PYTHON" -u - "$ARCHIVE" "$ROOT" "$EXPECTED_ARCHIVE" <<'INSTALL'
from pathlib import Path,PurePosixPath
import sys,hashlib,tarfile,json,os,shutil
archive,root=Path(sys.argv[1]),Path(sys.argv[2]);expected=sys.argv[3]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(1024**2),b''):h.update(data)
 return h.hexdigest()
if sha(archive)!=expected:raise RuntimeError('전송 압축파일 해시 불일치')
if shutil.disk_usage(root.parent).free<512*1024**2:raise RuntimeError('검사 작업용 여유 공간 512MiB 필요')
with tarfile.open(archive,'r:gz') as tf:
 members=tf.getmembers();prefix='eva01_fenet_L100_full_validation/'
 if len({m.name for m in members})!=len(members):raise RuntimeError('중복 경로')
 for m in members:
  p=PurePosixPath(m.name)
  if not m.isfile() or p.is_absolute() or '..' in p.parts or not m.name.startswith(prefix):raise RuntimeError('압축 경로/파일 형식 오류')
 contents={m.name[len(prefix):]:tf.extractfile(m).read() for m in members}
 manifest=json.loads(contents.pop('configs/package_files.json'))
 if set(manifest['files'])!=set(contents):raise RuntimeError('패키지 파일 목록 불일치')
 for name,data in contents.items():
  v=manifest['files'][name]
  if len(data)!=v['bytes'] or hashlib.sha256(data).hexdigest()!=v['sha256']:raise RuntimeError('내부 파일 불일치: '+name)
  path=root/name
  if path.exists() and (not path.is_file() or path.is_symlink() or path.read_bytes()!=data):raise RuntimeError('기존 파일이 다릅니다. 덮어쓰지 않고 중단: '+name)
 contents['configs/package_files.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
 for name,data in contents.items():
  path=root/name
  if path.is_symlink():raise RuntimeError('링크 경로 사용 불가')
  path.parent.mkdir(parents=True,exist_ok=True)
  if path.exists() and path.read_bytes()==data:continue
  temp=path.with_name(path.name+'.install.tmp')
  with temp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
  temp.replace(path)
os.sync()
print('별도 최종본 검사 도구 설치·무결성 검증 완료:',len(contents),'개',flush=True)
INSTALL
cd "$ROOT"
exec 9> "$ROOT/.validation.lock"
flock -n 9 || { echo '같은 최종본 검사가 이미 실행 중입니다.';exit 3; }
FOLDER="$ROOT/runs/$RUN_ID"
# The payload contains files only, so a fresh install has no runs directory.
mkdir -p "$ROOT/runs"
mkdir "$FOLDER"
exec > >(tee -a "$FOLDER/board_check.log") 2>&1
finish() {
  code=$?;trap - EXIT
  "$PYTHON" - "$FOLDER" "$code" <<'COLLECT'
from pathlib import Path
import sys,json,tarfile,hashlib,os
p=Path(sys.argv[1]);code=int(sys.argv[2]);(p/'exit_status.json').write_text(json.dumps({'exit_code':code,'production_models_replaced':False})+'\n')
files=[v for v in p.iterdir() if v.is_file() and v.suffix not in ('.rknn','.gz') and v.name!='result_manifest.json']
manifest={v.name:{'bytes':v.stat().st_size,'sha256':hashlib.sha256(v.read_bytes()).hexdigest()} for v in files if v.name!='board_check.log'}
(p/'result_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(p/'results.tar.gz','w:gz') as tf:
 for f in files+[p/'result_manifest.json']:tf.add(f,arcname=f.name)
os.sync();print('보드 종료 코드:',code,'결과 묶음:',p/'results.tar.gz',flush=True)
COLLECT
  exit "$code"
}
trap finish EXIT
printf '검사 시작: ';date -Is
printf '부팅 ID: ';cat /proc/sys/kernel/random/boot_id
free -h
printf '1/2: 최종87k FENet 독립 프로세스 RKNN 빌드\n'
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 1500s \
  "$PYTHON" -X faulthandler -u src/build_rknn.py --run "$FOLDER"
printf '2/2: 샘플 NPU + k4 연속 + 최종 golden HM6개 검사\n'
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 600s \
  "$PYTHON" -X faulthandler -u src/test_board.py --run "$FOLDER"
printf '별도 최종본 검사 완료. 현재 카메라/서버 모델은 교체하지 않았습니다.\n'
