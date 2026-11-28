#!/usr/bin/env bash
# 맥북에서 실행. 기존 FENet 실험을 보존하고 별도 후보를 전송/시험한다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ARCHIVE="$HERE/../eva01_fenet_scaled_rms_v1_tools.tar.gz"
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_scaled_rms_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '맥북 저장 로그: %s\n' "$LOG"
run_check() {
    ACTUAL=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}') || return $?
    if [ "$ACTUAL" != 0fd69ff14556edc36d1c16637d8bec97f896ae9b5c5687e1c44dc0192357b7c0 ]; then printf 'Mac 전달 파일 해시 불일치\n'; return 2; fi
    printf '[맥북] 별도 시험 후보 전송 (약69MiB). 보드 비밀번호를 입력하세요.\n'
    scp "$ARCHIVE" youngcc@100.106.42.54:~/yolox_project/experiments/ || return $?
    printf '[맥북] 전송 완료. 검사 연결 비밀번호를 한 번 더 입력하세요.\n'
    ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 bash -s <<'BOARD'
set -Eeuo pipefail
ROOT=/home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1
PYTHON=/home/youngcc/yolox_project/.venv/bin/python
on_exit() {
    code=$?; trap - EXIT
    sync || true
    printf '\n[보드] 종료 코드=%s, 시각=' "$code"; date -Is
    exit "$code"
}
trap on_exit EXIT
printf '[보드] 별도 RMS 후보 검사 준비: '; date -Is
printf '[보드] 부팅 ID: '; cat /proc/sys/kernel/random/boot_id
free -h
if pgrep -f '^/home/youngcc/yolox_project/.venv/bin/python .*src/(verify_cpu|build_rknn|test_npu|run_board_check)\.py' >/dev/null; then
    printf '다른 검사가 실행 중입니다. 중복 실행을 중단합니다.\n';exit 3
fi
printf '%s  %s\n' '5492d668ada6208e879ae22a4fde28cb14e624c4af3d6fc2f6d313b93dd08862' '/home/youngcc/yolox_project/experiments/eva01_fenet_L100_20k/src/common.py' | sha256sum -c -
python3 -u - <<'INSTALL'
from pathlib import Path
import tarfile,tempfile,hashlib,shutil
root=Path('/home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1')
archive=root.parent/'eva01_fenet_scaled_rms_v1_tools.tar.gz'
expected={'README.txt': {'bytes': 2237, 'sha256': 'af5916c76faf565cdff74bde34436c12f6a4102435dcdf943ef0927410ba1791'}, 'configs/candidate.json': {'bytes': 3456, 'sha256': 'a461ff21af8556f1a9b6173d2c240be3c87d58cff078aa99940f63255a10c1b6'}, 'models/fenet_scaled_rms.onnx': {'bytes': 77952156, 'sha256': 'ea5300c11b205c48548d9b50b22609b3cacd08eff30183eaf13418b20d2ebfbc'}, 'src/run_board_check.py': {'bytes': 8899, 'sha256': 'b9243e106e4adabd4f1339570c313478a72d924b28f72c4594103e9d84a27b34'}}
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024**2),b''):h.update(data)
    return h.hexdigest()
if sha(archive)!='0fd69ff14556edc36d1c16637d8bec97f896ae9b5c5687e1c44dc0192357b7c0':raise RuntimeError('전송 압축파일 해시 불일치')
root.mkdir(parents=True,exist_ok=True)
if shutil.disk_usage(root).free < sum(v['bytes'] for v in expected.values())+256*1024**2:
    raise RuntimeError('후보 설치/변환용 여유 공간이 부족합니다.')
with tempfile.TemporaryDirectory(prefix='.install_',dir=root) as temp:
    stage=Path(temp)
    with tarfile.open(archive,'r:gz') as tf:
        members=tf.getmembers()
        if len(members)!=len(expected) or {m.name for m in members}!=set(expected):raise RuntimeError('압축 내부 파일 목록 불일치')
        for m in members:
            meta=expected[m.name]
            if not m.isfile() or m.size!=meta['bytes']:raise RuntimeError('압축 내부 파일 형식/크기 불일치')
            dest=stage/m.name;dest.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as src,dest.open('wb') as out:shutil.copyfileobj(src,out)
            if sha(dest)!=meta['sha256']:raise RuntimeError('후보 파일 해시 불일치: '+m.name)
    for name,meta in expected.items():
        dest=root/name
        if dest.exists() and (not dest.is_file() or sha(dest)!=meta['sha256']):
            raise RuntimeError('기존 후보 파일과 다르므로 덮어쓰지 않습니다: '+str(dest))
    for name in expected:
        dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():(stage/name).replace(dest)
print('후보 설치·전체 해시 확인 완료. 기존 FENet 폴더는 보존했습니다.',flush=True)
INSTALL
sync
cd "$ROOT"
/usr/bin/time -v timeout --signal=TERM --kill-after=30s 1500s \
    "$PYTHON" -X faulthandler -u src/run_board_check.py
BOARD
}
run_check 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
printf '\n[맥북] 전송/원격 명령 종료 코드=%s\n로그: %s\n' "$STATUS" "$LOG" | tee -a "$LOG"
exit "$STATUS"
