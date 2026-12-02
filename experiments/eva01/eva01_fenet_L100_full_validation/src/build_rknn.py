"""Final candidate build in a fresh process, without RKNNLite imports."""
from pathlib import Path
from time import perf_counter
import argparse,sys
from shared import MODEL,verify,sha,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    folder=a.run.resolve();folder.mkdir(parents=True,exist_ok=True)
    target=folder/'fenet_full_stable_rms32_fp.rknn';record=folder/'build_report.json'
    if target.exists() or record.exists():raise RuntimeError('새 실행 폴더를 사용하세요. 기존 산출물은 덮어쓰지 않습니다.')
    r={'state':'running','scope':'Final87k FENet RKNN build only; not NPU inference.','python':sys.version.split()[0]};engine=None
    try:
        verify();r['source_onnx_sha256']=sha(MODEL);save(record,r)
        print('[빌드] rknn.api import / RK3588 FP 빌드 시작',flush=True)
        from rknn.api import RKNN
        import importlib.metadata as md
        r['toolkit_version']=md.version('rknn-toolkit2')
        engine=RKNN(verbose=True)
        if engine.config(target_platform='rk3588') not in (0,None):raise RuntimeError('config 실패')
        if engine.load_onnx(model=str(MODEL))!=0:raise RuntimeError('load_onnx 실패')
        t=perf_counter()
        if engine.build(do_quantization=False)!=0:raise RuntimeError('build 실패')
        r['build_s']=perf_counter()-t
        if engine.export_rknn(str(target))!=0:raise RuntimeError('export 실패')
        r.update(state='completed',rknn_file=target.name,rknn_sha256=sha(target),rknn_bytes=target.stat().st_size)
    except BaseException as e:r.update(state='failed',error=repr(e));raise
    finally:
        if engine is not None:engine.release()
        save(record,r);print('독립 빌드 결과:',record,flush=True)


if __name__=='__main__':main()
