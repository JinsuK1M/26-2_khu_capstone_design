#!/usr/bin/env bash
# 맥북에서 실행. 이미 전송한 모델은 유지하고 실행 코드만 보강한다.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ARCHIVE="$HERE/../eva01_fenet_scaled_rms_v1_process_patch.tar.gz"
mkdir -p "$HERE/runs"
LOG="$HERE/runs/mac_scaled_rms_process_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '맥북 저장 로그: %s\n' "$LOG"
run_check() {
    ACTUAL=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}') || return $?
    if [ "$ACTUAL" != 93a89c4e21e34eab8724b60fd80639a24038844db90bd4a469b9e70dc28ad2aa ]; then printf '실행 코드 패치 해시 불일치\n';return 2;fi
    printf '[맥북] 실행 코드 패치만 전송합니다. 모델 재전송은 하지 않습니다.\n'
    scp "$ARCHIVE" youngcc@100.106.42.54:~/yolox_project/experiments/ || return $?
    printf '[맥북] 전송 완료. 실행 연결 비밀번호를 한 번 더 입력하세요.\n'
    ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -T youngcc@100.106.42.54 bash -s <<'BOARD'
set -Eeuo pipefail
ROOT=/home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1
PYTHON=/home/youngcc/yolox_project/.venv/bin/python
on_exit() {
    code=$?;trap - EXIT;sync || true
    printf '\n[보드] 종료 코드=%s, 시각=' "$code";date -Is;exit "$code"
}
trap on_exit EXIT
printf '[보드] 프로세스 분리 패치 검사: ';date -Is
printf '[보드] 부팅 ID: ';cat /proc/sys/kernel/random/boot_id
if pgrep -f '^/home/youngcc/yolox_project/.venv/bin/python .*src/(verify_cpu|build_rknn|test_npu|run_board_check|build_candidate)\.py' >/dev/null; then
    printf '다른 검사가 실행 중입니다. 중복 실행을 중단합니다.\n';exit 3
fi
printf '%s  %s\n' '5492d668ada6208e879ae22a4fde28cb14e624c4af3d6fc2f6d313b93dd08862' '/home/youngcc/yolox_project/experiments/eva01_fenet_L100_20k/src/common.py' | sha256sum -c -
python3 -u - <<'INSTALL'
from pathlib import Path
from datetime import datetime
import tarfile,tempfile,hashlib,shutil,json
root=Path('/home/youngcc/yolox_project/experiments/eva01_fenet_scaled_rms_v1')
archive=root.parent/'eva01_fenet_scaled_rms_v1_process_patch.tar.gz'
expected={'src/run_board_check.py': {'bytes': 9031, 'sha256': '6b4fbb7fd8ffddc419a8e04a4846b105c5843eb92ff949c38f0f1dc3b41bab64'}, 'src/build_candidate.py': {'bytes': 2705, 'sha256': 'e8bad1c76bf8eda57b6895ff9583f188c1005df56b651284faf8f0d37a09f714'}}
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024**2),b''):h.update(data)
    return h.hexdigest()
if sha(archive)!='93a89c4e21e34eab8724b60fd80639a24038844db90bd4a469b9e70dc28ad2aa':raise RuntimeError('코드 패치 전송 해시 불일치')
model=root/'models/fenet_scaled_rms.onnx'
if not model.is_file() or sha(model)!='ea5300c11b205c48548d9b50b22609b3cacd08eff30183eaf13418b20d2ebfbc':
    raise RuntimeError('기존에 설치한 후보 모델이 없거나 다릅니다. 모델을 바꾸지 않고 중단합니다.')
meta=json.loads((root/'configs/candidate.json').read_text())
if meta['candidate_sha256']!=sha(model):raise RuntimeError('후보 설정 해시 불일치')
stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
with tempfile.TemporaryDirectory(prefix='.process_patch_',dir=root) as temp:
    stage=Path(temp)
    with tarfile.open(archive,'r:gz') as tf:
        members=tf.getmembers()
        if len(members)!=len(expected) or {m.name for m in members}!=set(expected):raise RuntimeError('패치 파일 목록 불일치')
        for m in members:
            item=expected[m.name]
            if not m.isfile() or m.size!=item['bytes']:raise RuntimeError('패치 형식/크기 불일치')
            dest=stage/m.name;dest.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as src,dest.open('wb') as out:shutil.copyfileobj(src,out)
            if sha(dest)!=item['sha256']:raise RuntimeError('패치 내부 해시 불일치')
    for name,item in expected.items():
        dest=root/name
        if dest.exists() and not dest.is_file():raise RuntimeError('코드 경로가 일반 파일이 아닙니다.')
    for name,item in expected.items():
        dest=root/name
        if dest.exists() and sha(dest)==item['sha256']:continue
        if dest.exists():shutil.copy2(dest,dest.with_name(dest.name+'.before_process_patch_'+stamp+'.bak'))
        dest.parent.mkdir(parents=True,exist_ok=True);(stage/name).replace(dest)
print('실행 코드 패치 완료. 이전 코드/결과와 후보 모델은 보존했습니다.',flush=True)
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
