"""Isolated final87k NPU/chain/HM checks. Never changes current live models."""
from pathlib import Path
from time import perf_counter
import argparse,json,subprocess,sys
import numpy as np
import onnxruntime as ort
from shared import ROOT,BUNDLE,MODEL,sha,save,verify,metrics,normalized

PREFIX_SHA='b6d833638fe9e99e54b1fa8dd5fa13cb611c8216ae50965c8e27b302e531ebb6'
HM_HASHES={'bin/TAppEncoderStatic':'e66c479a4fdeae2c5bf82b177cdd6d2781107e8d550ce2805edb96a61caf714f',
    'bin/TAppDecoderStatic':'81f009e655573f7f17cf58cdb1996060789078c7b9e5cc208ab9871a0fb35549',
    'cfg/encoder_intra_main_rext.cfg':'47fd69a48c0c3b69d5ea9ab28ddb755e384e17311b63512ca3ce844af5195e98'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    folder=a.run.resolve();record=folder/'report.json'
    if record.exists():raise RuntimeError('이미 검사 기록이 있습니다. 새 실행 폴더 사용')
    r={'state':'running','model_version':'EVA FCM L100 full87k final','scope':'Actual board FENet sample numerics, fixed-image prefix→FENet and local HM checks. No server request, DRNet, camera, mAP or production replacement.',
        'npu_core':'NPU_CORE_0','warmup':3,'measured_calls':5,'numeric_screen':{'relative_l2_max':.02,'cosine_min':.999,'note':'Provisional feature numerical screen only, not detection quality acceptance.'}}
    engines=[]
    def stage(message):
        r['stage']=message;save(record,r);print('[보드 최종본]',message,flush=True)
    def screen(m):return m['relative_l2']<=.02 and m['cosine']>=.999
    try:
        stage('검증 패키지·새 RKNN·기존 k4 모델/입력·HM 무결성 확인')
        local=verify();built=json.loads((folder/'build_report.json').read_text())
        model=folder/built['rknn_file']
        if built['state']!='completed' or built['source_onnx_sha256']!=sha(MODEL) or built['rknn_sha256']!=sha(model):raise RuntimeError('독립 빌드 해시 불일치')
        prefix=Path.home()/'yolox_project/experiments/eva01_board_k4_layout_v2'
        prefix_model=prefix/'models/eva01_k4_352_fp.rknn'
        if sha(prefix_model)!=PREFIX_SHA:raise RuntimeError('기존 prefix 모델 해시 불일치')
        contract=json.loads((prefix/'configs/contract.json').read_text())
        input_path=prefix/'inputs/input_nchw.npy'
        if sha(input_path)!=contract['input_sha256']:raise RuntimeError('기존 고정 입력 해시 불일치')
        ximage=np.load(input_path,allow_pickle=False)
        reference_path=prefix/'inputs/reference_nchw.npy'
        if sha(reference_path)!=contract['reference_sha256']:raise RuntimeError('기존 CPU 기준 특징 해시 불일치')
        feature_ref=np.load(reference_path,allow_pickle=False)
        if ximage.shape!=(1,3,352,352) or feature_ref.shape!=(1,1408,22,22):raise RuntimeError('기존 prefix 입력/기준 출력 형상 오류')
        if ximage.dtype!=np.float32 or feature_ref.dtype!=np.float32 or not np.isfinite(ximage).all() or not np.isfinite(feature_ref).all():raise RuntimeError('기존 prefix 배열 dtype/유한값 오류')
        hm=Path.home()/'yolox_project/fcm_l37/fcm_bundle/hm'
        for name,digest in HM_HASHES.items():
            if sha(hm/name)!=digest:raise RuntimeError('검증했던 HM과 파일이 다름: '+name)
        stage('CPU 샘플·체인 기준 계산 (RKNNLite import 전)')
        opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        cpu=ort.InferenceSession(str(MODEL),sess_options=opts,providers=['CPUExecutionProvider'])
        cases=[]
        for i in range(3):
            x=np.load(BUNDLE/f'samples/input_{i}.npy',allow_pickle=False)
            ref=np.load(BUNDLE/f'samples/output_torch_{i}.npy',allow_pickle=False)
            if x.shape!=(1,1408,22,22) or x.dtype!=np.float32 or ref.shape!=(1,256,12,12) or ref.dtype!=np.float32:raise RuntimeError('샘플 규격 오류')
            yc=cpu.run(['y'],{'features':x})[0];m=metrics(yc,ref)
            if m['relative_l2']>1e-5:raise RuntimeError('보드 CPU vs 새 PyTorch 기준 실패')
            cases.append((i,x,ref,yc))
        chain_cpu=cpu.run(['y'],{'features':feature_ref})[0]
        # Keep torch before RKNNLite; never import the builder in this process.
        import torch
        torch.set_num_threads(4)
        from fcm_common import quantize_feature,dequantize_frame
        from rknnlite.api import RKNNLite
        def load(path):
            e=RKNNLite();engines.append(e)
            if e.load_rknn(str(path))!=0 or e.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('RKNN 초기화 실패')
            return e
        fenet=load(model)
        first=np.ascontiguousarray(cases[0][1].transpose(0,2,3,1))
        for _ in range(3):normalized(fenet.inference(inputs=[first],data_format='nhwc'),(1,256,12,12))
        stage('새 FENet 샘플3개 NPU 수치/시간 비교')
        r.update(candidate_rknn_sha256=sha(model),candidate_rknn_file=built['rknn_file'],source_onnx_sha256=sha(MODEL),prefix_rknn_sha256=PREFIX_SHA,samples=[])
        for i,x,ref,yc in cases:
            inp=np.ascontiguousarray(x.transpose(0,2,3,1));times=[]
            for _ in range(5):
                tick=perf_counter();output=fenet.inference(inputs=[inp],data_format='nhwc');times.append((perf_counter()-tick)*1000)
                y=normalized(output,(1,256,12,12))
            m=metrics(y,ref)
            row={'sample':i,'vs_torch':m,'vs_candidate_cpu':metrics(y,yc),'numeric_screen_pass':screen(m),
                'npu_api_ms':{'samples':times,'median':float(np.median(times)),'p95':float(np.percentile(times,95))}}
            np.save(folder/f'npu_sample_{i}.npy',y,allow_pickle=False)
            r['samples'].append(row);save(record,r);print('sample',i,'relativeL2',m['relative_l2'],'median_ms',row['npu_api_ms']['median'],flush=True)
            if not screen(m):raise RuntimeError('새 FENet NPU 수치 검사 실패. 운영 교체하지 마세요.')
        stage('기존 k4 → 새 FENet 실제 연속 호출')
        prefix_engine=load(prefix_model);inp=np.ascontiguousarray(ximage.transpose(0,2,3,1));times=[]
        for call in range(8):
            start=perf_counter();outputs=prefix_engine.inference(inputs=[inp],data_format='nhwc');t1=perf_counter()
            feature=normalized(outputs,(1,1408,22,22));fenet_in=np.ascontiguousarray(feature.transpose(0,2,3,1));t2=perf_counter()
            output=fenet.inference(inputs=[fenet_in],data_format='nhwc');t3=perf_counter()
            y=normalized(output,(1,256,12,12))
            if call>=3:times.append({'prefix_api_ms':(t1-start)*1000,'bridge_ms':(t2-t1)*1000,'fenet_api_ms':(t3-t2)*1000,'chain_api_and_bridge_ms':(t3-start)*1000})
            print('chain',call+1,'/8',round((t3-start)*1000,2),'ms',flush=True)
        same_feature_cpu=cpu.run(['y'],{'features':feature})[0]
        chain_error=metrics(y,chain_cpu);same_error=metrics(y,same_feature_cpu)
        r['chain']={'vs_cpu_prefix_and_fenet':chain_error,'fenet_vs_cpu_same_board_feature':same_error,
            'prefix_vs_cpu':metrics(feature,feature_ref),'numeric_screen_pass':screen(chain_error) and screen(same_error),
            'measured':{k:{'median':float(np.median([v[k] for v in times])),'p95':float(np.percentile([v[k] for v in times],95))} for k in times[0]},'per_call':times,
            'timing_boundary':'Already normalized/padded input → prefix API → validation/NHWC pack → FENet API return; final output validation, preprocessing and initialization excluded.'}
        if not r['chain']['numeric_screen_pass']:raise RuntimeError('새 가중치 연속 경로 수치 검사 실패')
        np.save(folder/'last_prefix_feature.npy',feature,allow_pickle=False);np.save(folder/'last_fenet_y.npy',y,allow_pickle=False)
        del cpu
        for e in reversed(engines):e.release()
        engines.clear()
        stage('최종 golden3개×QP20/25: 양자화·HM 부호화/복호화·통계 복원 확인')
        r['golden']=[]
        for i in range(3):
            latent=np.load(BUNDLE/f'golden/y_{i}.npy',allow_pickle=False)
            tensor=torch.from_numpy(latent);std,mean=float(tensor.std()),float(tensor.mean())
            frame=quantize_feature(tensor);row={'sample':i,'frame_equal':bool(np.array_equal(frame,np.load(BUNDLE/f'golden/frame_{i}.npy',allow_pickle=False))),'qp':{}}
            r['golden'].append(row);save(record,r)
            raw=folder/f'golden_{i}.yuv';frame.astype('<u2').tofile(raw)
            if not row['frame_equal'] or raw.read_bytes()!=(BUNDLE/f'golden/frame_{i}.yuv').read_bytes():raise RuntimeError('최종 golden 양자화/YUV 불일치')
            for qp in (20,25):
                stream=folder/f'golden_{i}_qp{qp}.bin';decoded=folder/f'golden_{i}_qp{qp}_decoded.yuv'
                cmd=[str(hm/'bin/TAppEncoderStatic'),'-c',str(hm/'cfg/encoder_intra_main_rext.cfg'),'--Level=6.2','--InputBitDepth=10','--InternalBitDepth=10','--InputChromaFormat=400','--ConformanceWindowMode=1','--IntraPeriod=1','--GOPSize=1','-i',str(raw),'-f','1','-fr','1','-wdt','192','-hgt','192','-q',str(qp),'-b',str(stream),'--ReconFile='+str(folder/f'golden_{i}_qp{qp}_enc_recon.yuv')]
                enc=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
                (folder/f'hm_{i}_qp{qp}_encode.log').write_text(enc.stdout+'\n'+enc.stderr)
                if enc.returncode:raise RuntimeError('HM encode 실패')
                dec=subprocess.run([str(hm/'bin/TAppDecoderStatic'),'-b',str(stream),'-o',str(decoded)],capture_output=True,text=True,timeout=120)
                (folder/f'hm_{i}_qp{qp}_decode.log').write_text(dec.stdout+'\n'+dec.stderr)
                if dec.returncode or decoded.stat().st_size!=73728:raise RuntimeError('HM decode 실패/출력 크기 오류')
                qhat=np.fromfile(decoded,dtype='<u2').reshape(192,192)
                recon=dequantize_frame(qhat.astype(np.int32),256,12,12,std,mean).numpy()
                item={'bytes':stream.stat().st_size,'bitstream_equal':stream.read_bytes()==(BUNDLE/f'golden/frame_{i}_qp{qp}.bin').read_bytes(),
                    'decoded_equal':bool(np.array_equal(qhat,np.load(BUNDLE/f'golden/frame_{i}_qp{qp}_decoded.npy',allow_pickle=False))),
                    'reconstructed_equal':bool(np.array_equal(recon,np.load(BUNDLE/f'golden/recon_{i}_qp{qp}.npy',allow_pickle=False)))}
                row['qp'][str(qp)]=item;save(record,r)
                if not all(item[k] for k in ('bitstream_equal','decoded_equal','reconstructed_equal')):raise RuntimeError('최종 golden HM/복원 불일치')
                print('golden',i,'QP',qp,item['bytes'],'B, exact match',flush=True)
            save(record,r)
        r.update(state='completed',numeric_screen_pass=True,golden_hm_exact_match=True,production_replaced=False,
            next_step='Confirm matching full87k DRNet and server version; then explicit application configuration migration and fixed-frame network test. This script does not switch either endpoint.')
    except BaseException as e:r.update(state='failed',error=repr(e));raise
    finally:
        for e in reversed(engines):e.release()
        save(record,r);print('결과:',record,flush=True)


if __name__=='__main__':main()
