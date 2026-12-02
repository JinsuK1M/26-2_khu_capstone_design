from pathlib import Path
import hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'bundle/bundle_fenet_L100_full'
MODEL = ROOT/'models/fenet_full_stable_rms32.onnx'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def verify():
    manifest=json.loads((ROOT/'configs/package_files.json').read_text())
    for name,item in manifest['files'].items():
        path=ROOT/name
        if not path.is_file() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise RuntimeError('검사 패키지 파일 불일치: '+name)
    result=json.loads((ROOT/'results/local_validation.json').read_text())
    if result['state']!='completed' or sha(MODEL)!=result['candidate_onnx_sha256']:
        raise RuntimeError('새 가중치 CPU/RMS 검증 기록 불일치')
    return result


def metrics(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError('배열 형상 또는 유한값 불일치')
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel()
    return {'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)),
        'cosine':float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)),
        'max_abs':float(np.abs(a-b).max())}


def normalized(outputs,shape):
    if outputs is None or len(outputs)!=1:raise RuntimeError('RKNN 출력 개수 불일치')
    y=np.asarray(outputs[0])
    if y.shape==(shape[0],shape[2],shape[3],shape[1]):y=y.transpose(0,3,1,2)
    if y.shape!=shape or y.dtype.kind!='f' or not np.isfinite(y).all():raise RuntimeError('RKNN 출력 규격 불일치')
    return np.ascontiguousarray(y,dtype=np.float32)
