"""모델 실행 전 환경과 공식 체크포인트 구조를 읽기 전용으로 확인합니다."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import pickletools
import platform
import subprocess
import sys
import zipfile
from datetime import datetime

root = Path(__file__).resolve().parents[1]
repo = root / 'yolov5'
weight = root / 'models/yolov5x6_v6.2.pt'
revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
expected = '915bbf294bb74c859f0b41f1c23bc395014ea679'
if revision != expected:
    raise RuntimeError('YOLOv5 v7.0 소스 버전 불일치: ' + revision)
with zipfile.ZipFile(weight) as archive:
    bad = archive.testzip()
    if bad:
        raise RuntimeError('체크포인트 ZIP 손상: ' + bad)
    names = [n for n in archive.namelist() if n.endswith('/data.pkl')]
    if len(names) != 1:
        raise RuntimeError('예상하지 못한 체크포인트 구조')
    globals_found = sorted({arg for op, arg, _ in pickletools.genops(archive.read(names[0])) if op.name == 'GLOBAL'})
packages = {}
for name in ('torch', 'torchvision', 'numpy', 'onnx', 'onnxruntime', 'rknn-toolkit2', 'rknn-toolkit-lite2'):
    try:
        packages[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        packages[name] = '설치 안 됨'
memory = {line.split(':')[0]: line.split(':', 1)[1].strip()
          for line in Path('/proc/meminfo').read_text().splitlines()
          if line.split(':')[0] in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree')}
report = dict(stage='설치 환경·체크포인트 목록 확인', platform=platform.platform(), machine=platform.machine(),
              python=sys.executable, source_revision=revision,
              checkpoint_source='https://github.com/ultralytics/yolov5/releases/download/v6.2/yolov5x6.pt',
              checkpoint_bytes=weight.stat().st_size,
              checkpoint_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
              checkpoint_globals=globals_found, packages=packages, memory=memory,
              note='모델 로딩·ONNX/RKNN 변환·NPU 실행은 아직 하지 않았습니다. 이 단계의 오류는 보드 메모리 한계의 증거가 아닙니다.')
folder = root / 'runs' / ('setup_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
folder.mkdir(parents=True, exist_ok=False)
(folder / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
print('저장:', folder, flush=True)
