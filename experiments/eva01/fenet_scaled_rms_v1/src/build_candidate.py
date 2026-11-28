"""RKNNLite를 불러오지 않는 독립 프로세스에서 후보를 변환한다."""
from pathlib import Path
from time import perf_counter
import argparse,hashlib,json,sys

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024**2),b''):h.update(part)
    return h.hexdigest()


def write_json(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    source=ROOT/'models/fenet_scaled_rms.onnx'
    report={'state':'running','scope':'독립 프로세스의 후보 RKNN 변환만. NPU 실행/수치 검증 아님.','python':sys.version.split()[0]}
    engine=None
    def stage(message):
        report['stage']=message;write_json(args.report,report)
        print('[독립 빌드]',message,flush=True)
    try:
        stage('후보 해시 확인')
        meta=json.loads((ROOT/'configs/candidate.json').read_text())
        source_hash=sha(source)
        if source_hash!=meta['candidate_sha256']:raise RuntimeError('후보 ONNX 해시 불일치')
        report['source_onnx_sha256']=source_hash
        stage('깨끗한 프로세스에서 rknn.api import 시작')
        from rknn.api import RKNN
        engine=RKNN(verbose=True)
        if engine.config(target_platform='rk3588') not in (0,None):raise RuntimeError('config 실패')
        stage('ONNX 로딩 시작')
        if engine.load_onnx(model=str(source))!=0:raise RuntimeError('후보 ONNX 로딩 실패')
        stage('INT8 없이 후보 빌드 시작')
        tick=perf_counter()
        if engine.build(do_quantization=False)!=0:raise RuntimeError('후보 RKNN 빌드 실패')
        report['build_seconds']=perf_counter()-tick
        stage('새 실행 폴더에 RKNN 저장')
        if engine.export_rknn(str(args.output))!=0:raise RuntimeError('후보 RKNN 저장 실패')
        report.update(state='completed',rknn_file=str(args.output),rknn_sha256=sha(args.output),rknn_bytes=args.output.stat().st_size)
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        if engine is not None:engine.release()
        write_json(args.report,report)
        print('독립 빌드 기록:',args.report,flush=True)


if __name__=='__main__':main()
