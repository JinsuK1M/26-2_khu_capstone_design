"""검증된 정규화 입력 버퍼 → 실제 EVA k4 → FENet 연속 호출. 코덱/서버 제외."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import hashlib,json,sys
import numpy as np
import onnxruntime as ort

PROJECT=Path.home()/'yolox_project/experiments'
ROOT=PROJECT/'eva01_fenet_scaled_rms_v1'
PREFIX=PROJECT/'eva01_board_k4_layout_v2'
FCM=PROJECT/'eva01_fenet_L100_20k'
VALIDATED='numeric_20261129_013417_649665'
PREFIX_SHA='b6d833638fe9e99e54b1fa8dd5fa13cb611c8216ae50965c8e27b302e531ebb6'
FENET_SHA='942670e34c2ff78fa64c62d9f8c06d9a1a4250efcbb9caf3343ccb0544f54dac'
ONNX_SHA='ea5300c11b205c48548d9b50b22609b3cacd08eff30183eaf13418b20d2ebfbc'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def write_json(path,obj):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def metrics(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('비교 텐서 규격/유한값 불일치')
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel()
    return {'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)),'cosine':float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)),'max_abs':float(np.abs(a-b).max())}


def output_nchw(outputs,shape):
    if outputs is None or len(outputs)!=1:raise RuntimeError('출력 개수 불일치')
    y=np.asarray(outputs[0])
    if y.shape==(shape[0],shape[2],shape[3],shape[1]):y=y.transpose(0,3,1,2)
    if y.shape!=shape or y.dtype.kind!='f' or not np.isfinite(y).all():raise RuntimeError('출력 형상/dtype/유한값 불일치')
    return np.ascontiguousarray(y,dtype=np.float32)


def main():
    folder=ROOT/'runs'/('prefix_fenet_chain_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True)
    report={'state':'running','scope':'검증된 고정 사진의 정규화 입력 버퍼 → 실제 보드 EVA 앞4블록 → 특징 검사/배치 변환 → FENet 출력. 파일읽기/이미지 전처리/초기화/워밍업/최종 출력 검사/저장 제외. 코덱·서버·카메라·탐지·mAP·정식 지연 비교 아님.','warmup':3,'measured_calls':5,'npu_core':'NPU_CORE_0','source_script_sha256_from_mac':sys.argv[1] if len(sys.argv)>1 else None}
    engines=[]
    def stage(message):
        report['stage']=message;write_json(folder/'report.json',report);print('[연결 검사]',message,flush=True)
    try:
        stage('검증된 모델/입력 버퍼/CPU 기준 해시 확인')
        contract=json.loads((PREFIX/'configs/contract.json').read_text())
        prefix_model=PREFIX/'models/eva01_k4_352_fp.rknn'
        if sha(prefix_model)!=PREFIX_SHA:raise RuntimeError('k4 모델 해시 불일치')
        validation=json.loads((ROOT/'runs'/VALIDATED/'report.json').read_text())
        if validation.get('state')!='completed' or validation.get('provisional_numeric_screen_pass') is not True:
            raise RuntimeError('FENet 수치 검사 완료 기록이 없습니다.')
        fenet_model=ROOT/validation['candidate_rknn_file']
        if validation['candidate_rknn_sha256']!=FENET_SHA or sha(fenet_model)!=FENET_SHA:
            raise RuntimeError('검증된 FENet RKNN과 다릅니다.')
        candidate=ROOT/'models/fenet_scaled_rms.onnx'
        if sha(candidate)!=ONNX_SHA:raise RuntimeError('FENet 후보 ONNX 해시 불일치')
        original=FCM/'bundle/fenet_eva_k4.onnx'
        if sha(original)!='e8ac1c4f9efa2051f2202784abe16d5d2ccc4eadc9402562133f62ea1bfa11cd':raise RuntimeError('원본 FENet ONNX 해시 불일치')
        for name,key in [('input_nchw.npy','input_sha256'),('reference_nchw.npy','reference_sha256')]:
            if sha(PREFIX/'inputs'/name)!=contract[key]:raise RuntimeError('기존 검증 입력/기준 해시 불일치: '+name)
        x=np.load(PREFIX/'inputs/input_nchw.npy',allow_pickle=False)
        reference_feature=np.load(PREFIX/'inputs/reference_nchw.npy',allow_pickle=False)
        if x.shape!=(1,3,352,352) or x.dtype!=np.float32 or not np.isfinite(x).all():raise RuntimeError('입력 버퍼 규격 오류')
        if reference_feature.shape!=(1,1408,22,22) or reference_feature.dtype!=np.float32 or not np.isfinite(reference_feature).all():raise RuntimeError('prefix CPU 기준 규격 오류')
        inputs=np.ascontiguousarray(x.transpose(0,2,3,1))
        opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        # ORT는 NPU 라이브러리보다 먼저 준비한다. 변환기/PyTorch는 불러오지 않는다.
        cpu_session=ort.InferenceSession(str(original),sess_options=opts,providers=['CPUExecutionProvider'])
        cpu_full_reference=cpu_session.run(['y'],{'features':reference_feature})[0]
        report.update(prefix_rknn_sha256=PREFIX_SHA,fenet_rknn_sha256=FENET_SHA,input_sha256=contract['input_sha256'],preprocessing_record=contract['preprocessing'])
        stage('k4와 FENet을 각각 CORE0에 초기화')
        from rknnlite.api import RKNNLite
        for path in (prefix_model,fenet_model):
            engine=RKNNLite();engines.append(engine)
            if engine.load_rknn(str(path))!=0:raise RuntimeError('RKNN 모델 로딩 실패')
            if engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('NPU 초기화 실패')
        durations=[]
        for i in range(8):
            tick=perf_counter()
            prefix_outputs=engines[0].inference(inputs=[inputs],data_format=['nhwc'])
            after_prefix=perf_counter()
            feature=output_nchw(prefix_outputs,(1,1408,22,22))
            fenet_input=np.ascontiguousarray(feature.transpose(0,2,3,1))
            after_bridge=perf_counter()
            y_outputs=engines[1].inference(inputs=[fenet_input],data_format='nhwc')
            end=perf_counter()
            y=output_nchw(y_outputs,(1,256,12,12))
            row={'prefix_api_ms':(after_prefix-tick)*1000,'feature_validation_and_pack_ms':(after_bridge-after_prefix)*1000,'fenet_api_ms':(end-after_bridge)*1000,'chain_ms':(end-tick)*1000}
            if i>=3:durations.append(row)
            print(f'{i+1}/8 '+('워밍업' if i<3 else '측정')+f': k4={row["prefix_api_ms"]:.2f}ms, FENet={row["fenet_api_ms"]:.2f}ms, 연결={row["chain_ms"]:.2f}ms',flush=True)
        stage('연속 실행 출력과 CPU 기준 비교')
        same_feature_cpu=cpu_session.run(['y'],{'features':feature})[0]
        prefix_error=metrics(feature,reference_feature)
        fenet_error=metrics(y,same_feature_cpu)
        combined_error=metrics(y,cpu_full_reference)
        screen=lambda m:m['relative_l2']<=.02 and m['cosine']>=.999
        passed=screen(prefix_error) and screen(fenet_error)
        measured={key:{'median':float(np.median([v[key] for v in durations])),'p95':float(np.percentile([v[key] for v in durations],95))} for key in durations[0]}
        np.save(folder/'prefix_feature_nchw.npy',feature,allow_pickle=False)
        np.save(folder/'fenet_y_nchw.npy',y,allow_pickle=False)
        np.save(folder/'cpu_fenet_same_npu_feature.npy',same_feature_cpu,allow_pickle=False)
        report.update(state='completed' if passed else 'needs_review',execution_completed=True,provisional_component_numeric_screen_pass=bool(passed),prefix_vs_cpu=prefix_error,fenet_on_same_npu_feature_vs_original_cpu=fenet_error,whole_prefix_fenet_vs_cpu=combined_error,whole_chain_error_note='CPU prefix 기준 → 원본 CPU FENet 대비 누적 차이. 탐지/mAP 판정 또는 정답 라벨 오차가 아님.',measured=measured,per_call=durations,output_shape=list(y.shape),output_dtype=str(y.dtype),latent_float32_bytes=int(y.nbytes),latent_bytes_note='압축 전 FENet 출력 원시 바이트. 양자화/HM/전송량이 아님.')
        return 0 if passed else 2
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        for engine in reversed(engines):engine.release()
        write_json(folder/'report.json',report)
        print('연결 검사 결과:',folder,flush=True);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':sys.exit(main())
