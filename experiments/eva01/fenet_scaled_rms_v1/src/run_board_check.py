"""원본 RKNN 배치 비교 및 RMS 배율 조정 후보의 별도 RKNN 변환/실행 검사."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import hashlib,json,sys,subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=Path.home()/'yolox_project/experiments/eva01_fenet_L100_20k'
print('[수치 검사] Python 시작',sys.version.split()[0],flush=True)
sys.path.insert(0,str(BASE/'src'))
import numpy as np
import onnxruntime as ort
from common import verify_bundle,select_onnx,load_sample,metrics,sha,write_json,INPUT,OUTPUT


def cpu_session(path):
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])


def normalized(outputs):
    if outputs is None or len(outputs)!=1:raise RuntimeError('RKNN 출력 개수 불일치')
    y=np.asarray(outputs[0])
    if y.shape==(1,12,12,256):y=y.transpose(0,3,1,2)
    if y.shape!=OUTPUT or y.dtype.kind!='f' or not np.isfinite(y).all():
        raise RuntimeError('RKNN 출력 형상/유한값 불일치')
    return np.ascontiguousarray(y,dtype=np.float32)


def load_engine(path):
    from rknnlite.api import RKNNLite
    engine=RKNNLite()
    try:
        if engine.load_rknn(str(path))!=0:raise RuntimeError('RKNN 모델 로딩 실패')
        if engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('CORE0 초기화 실패')
        return engine
    except BaseException:
        engine.release();raise


def main():
    folder=ROOT/'runs'/('numeric_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    report={'state':'running','scope':'RMS 동치 배율 조정 후보의 CPU 비교/기존 RKNN 입력 배치 비교/새 RKNN 실행. 코덱, 전체 검출, mAP, 정식 속도 벤치마크 아님.','npu_core':'NPU_CORE_0'}
    def stage(message):
        report['stage']=message;write_json(folder/'report.json',report)
        print('[수치 검사]',message,flush=True)
    try:
        stage('원본 번들 및 후보 해시 검사')
        verify_bundle()
        meta=json.loads((ROOT/'configs/candidate.json').read_text())
        candidate=ROOT/'models/fenet_scaled_rms.onnx'
        if sha(candidate)!=meta['candidate_sha256']:raise RuntimeError('후보 ONNX 해시 불일치')
        original,original_sha=select_onnx('fixed')
        report.update(candidate=meta,board_fixed_onnx_sha256=original_sha)
        old_session=cpu_session(original);new_session=cpu_session(candidate)
        cases=[];checks=[]
        for i in range(3):
            x,reference=load_sample(i)
            old=old_session.run(['y'],{'features':x})[0]
            new=new_session.run(['y'],{'features':x})[0]
            a=metrics(new,reference);b=metrics(new,old)
            if a['relative_l2']>1e-4 or b['relative_l2']>1e-5:
                raise RuntimeError('후보 CPU 동치 검사 실패. RKNN 변환하지 않습니다.')
            checks.append({'sample':i,'candidate_vs_torch':a,'candidate_vs_board_fixed':b})
            cases.append(('sample_'+str(i),x,reference,new))
            print(f'[CPU 동치] 샘플{i}: 기존 출력 대비 상대L2={b["relative_l2"]:.3e}',flush=True)
        feature=Path.home()/'yolox_project/experiments/eva01_board_k4_layout_v2/runs/npu_20261124_153821_484855/npu_output_nchw.npy'
        if feature.is_file():
            x=np.load(feature,allow_pickle=False)
            if x.shape!=INPUT or x.dtype!=np.float32 or not np.isfinite(x).all():raise RuntimeError('실제 보드 특징 규격 불일치')
            x=np.ascontiguousarray(x)
            old=old_session.run(['y'],{'features':x})[0];new=new_session.run(['y'],{'features':x})[0]
            difference=metrics(new,old)
            if difference['relative_l2']>1e-5:raise RuntimeError('실제 보드 특징의 후보 CPU 동치 검사 실패')
            checks.append({'sample':'saved_board_feature','candidate_vs_board_fixed':difference})
            cases.append(('saved_board_feature',x,old,new))
            report['extra_input_sha256']=sha(feature)
        report['cpu_checks']=checks
        del old_session,new_session
        stage('기존 RKNN의 NCHW 자동 변환 / 명시적 NHWC 입력 비교')
        build=json.loads((BASE/'configs/build_result_fixed.json').read_text())
        baseline=BASE/build['rknn_file']
        if build['onnx_sha256']!=original_sha or sha(baseline)!=build['rknn_sha256']:
            raise RuntimeError('기존 RKNN 모델 해시 불일치')
        report['baseline_rknn_sha256']=build['rknn_sha256']
        engine=load_engine(baseline)
        layout_results={};layout_outputs={}
        try:
            for layout in ('nchw','nhwc'):
                x=cases[0][1] if layout=='nchw' else np.ascontiguousarray(cases[0][1].transpose(0,2,3,1))
                normalized(engine.inference(inputs=[x],data_format=layout))
                tick=perf_counter();y=normalized(engine.inference(inputs=[x],data_format=layout))
                elapsed=(perf_counter()-tick)*1000
                layout_outputs[layout]=y
                layout_results[layout]={'vs_torch':metrics(y,cases[0][2]),'diagnostic_call_with_validation_ms':elapsed}
                print('[입력 배치]',layout,'상대L2=',layout_results[layout]['vs_torch']['relative_l2'],flush=True)
        finally:engine.release()
        report['baseline_layout_checks']=layout_results
        report['baseline_nhwc_vs_nchw']=metrics(layout_outputs['nhwc'],layout_outputs['nchw'])
        np.save(folder/'baseline_nhwc_sample0.npy',layout_outputs['nhwc'],allow_pickle=False)
        stage('배율 조정 후보 RKNN 빌드 (기존 모델/설정 덮어쓰지 않음)')
        target=folder/'fenet_scaled_rms_fp.rknn'
        child_report=folder/'build_report.json'
        subprocess.run([sys.executable,'-X','faulthandler','-u',str(ROOT/'src/build_candidate.py'),
                        '--output',str(target),'--report',str(child_report)],check=True)
        built=json.loads(child_report.read_text())
        if built.get('state')!='completed' or built.get('source_onnx_sha256')!=meta['candidate_sha256']:
            raise RuntimeError('독립 빌드 완료/소스 해시 확인 실패')
        if sha(target)!=built['rknn_sha256']:raise RuntimeError('독립 빌드 RKNN 파일 해시 불일치')
        report['build_seconds']=built['build_seconds']
        report['build_process']='separate Python process; no RKNNLite import in builder'
        report['candidate_rknn_file']=str(target.relative_to(ROOT));report['candidate_rknn_sha256']=built['rknn_sha256']
        stage('새 후보 CORE0 실행: 명시적 NHWC 입력, 워밍업3회, 샘플별5회')
        engine=load_engine(target)
        rows=[]
        try:
            first=np.ascontiguousarray(cases[0][1].transpose(0,2,3,1))
            for _ in range(3):normalized(engine.inference(inputs=[first],data_format='nhwc'))
            for name,x,reference,candidate_cpu in cases:
                inp=np.ascontiguousarray(x.transpose(0,2,3,1));durations=[]
                for i in range(5):
                    tick=perf_counter();outputs=engine.inference(inputs=[inp],data_format='nhwc')
                    durations.append((perf_counter()-tick)*1000)
                    y=normalized(outputs)
                compared=metrics(y,reference);vs_cpu=metrics(y,candidate_cpu)
                passed=bool(compared['relative_l2']<=.02 and compared['cosine']>=.999)
                np.save(folder/('npu_'+name+'.npy'),y,allow_pickle=False)
                np.save(folder/('cpu_'+name+'.npy'),candidate_cpu,allow_pickle=False)
                row={'sample':name,'comparison':compared,'vs_candidate_cpu':vs_cpu,'provisional_numeric_screen_pass':passed,'npu_api_ms':{'samples':durations,'median':float(np.median(durations)),'p95':float(np.percentile(durations,95))}}
                rows.append(row);report['samples']=rows
                write_json(folder/'report.json',report)
                print(f'[후보 NPU] {name}: 상대L2={compared["relative_l2"]:.6f}, cosine={compared["cosine"]:.9f}, 중앙값={row["npu_api_ms"]["median"]:.3f}ms, 점검통과={passed}',flush=True)
        finally:engine.release()
        passed=all(r['provisional_numeric_screen_pass'] for r in rows)
        report.update(state='completed' if passed else 'needs_review',execution_completed=True,provisional_numeric_screen_pass=passed,note='허용오차는 기존과 동일(relativeL2<=0.02,cosine>=0.999). 특징 수치 검사이며 코덱/탐지/mAP 검증은 아님.')
        return 0 if passed else 2
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        write_json(folder/'report.json',report)
        print('수치 검사 결과 폴더:',folder,flush=True)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':sys.exit(main())
