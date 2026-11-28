"""검증된 입력 버퍼 → k4 → FENet → 양자화 → HM의 실제 보드 연속 실행 시험."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import hashlib,json,sys,os,subprocess,argparse
import numpy as np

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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qp',type=int,default=20)
    parser.add_argument('--bundle',type=Path,default=Path.home()/'yolox_project/fcm_l37/fcm_bundle')
    args=parser.parse_args()
    if not 0<=args.qp<=51:parser.error('QP는0~51이어야 합니다.')
    folder=ROOT/'runs'/('board_encode_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True)
    report={'state':'running','scope':'고정 사진의 정규화 입력 버퍼 → 실제 k4 → FENet → 특징 검사/통계/양자화/192x192 타일 → 파일 I/O/HM 프로세스 → 비트스트림과 복원 통계 준비까지 실제 연속 시간. 파일읽기/이미지 전처리/초기화/워밍업/로그·결과저장/추가 복호화 제외. 카메라/네트워크/서버/DRNet/탐지/mAP/정식 성능 비교 아님.','qp':args.qp,'warmup':3,'measured_calls':5,'compatibility_with_teammate_eva_path':'not_yet_confirmed','source_script_sha256_from_mac':os.environ.get('EVA_DIAGNOSTIC_SCRIPT_SHA256')}
    engines=[]
    def stage(message):
        report['stage']=message;write_json(folder/'report.json',report);print('[보드 부호화]',message,flush=True)
    try:
        stage('검증된 두 모델과 고정 입력/기존 코덱 규격 확인')
        contract=json.loads((PREFIX/'configs/contract.json').read_text())
        prefix_model=PREFIX/'models/eva01_k4_352_fp.rknn'
        validated=json.loads((ROOT/'runs'/VALIDATED/'report.json').read_text())
        if validated.get('state')!='completed' or validated.get('provisional_numeric_screen_pass') is not True:raise RuntimeError('FENet 수치 검증 완료 기록이 없습니다.')
        fenet_model=ROOT/validated['candidate_rknn_file']
        if sha(prefix_model)!=PREFIX_SHA or sha(fenet_model)!=FENET_SHA:raise RuntimeError('검증된 모델 해시와 다릅니다.')
        source=PREFIX/'inputs/input_nchw.npy'
        if sha(source)!=contract['input_sha256']:raise RuntimeError('입력 버퍼 해시 불일치')
        x=np.load(source,allow_pickle=False)
        if x.shape!=(1,3,352,352) or x.dtype!=np.float32 or not np.isfinite(x).all():raise RuntimeError('입력 버퍼 규격 오류')
        inputs=np.ascontiguousarray(x.transpose(0,2,3,1))
        bundle=args.bundle.expanduser().resolve()
        common=bundle/'fcm_common.py'
        if sha(common)!='9460670f9c476b12bf082751c1e743f2eea997a3eaf45af67b2db8ed9704083c':raise RuntimeError('기존 양자화 소스 해시 불일치')
        hm=Path(os.environ.get('FCM_HM_DIR',str(bundle/'hm'))).expanduser().resolve()
        encoder=hm/'bin/TAppEncoderStatic';decoder=hm/'bin/TAppDecoderStatic';config=hm/'cfg/encoder_intra_main_rext.cfg'
        expected={encoder:'e66c479a4fdeae2c5bf82b177cdd6d2781107e8d550ce2805edb96a61caf714f',decoder:'81f009e655573f7f17cf58cdb1996060789078c7b9e5cc208ab9871a0fb35549',config:'47fd69a48c0c3b69d5ea9ab28ddb755e384e17311b63512ca3ce844af5195e98'}
        for path,digest in expected.items():
            if sha(path)!=digest:raise RuntimeError('앞선 HM 시험과 파일 해시가 다릅니다: '+str(path))
        # Torch/양자화 함수는 RKNNLite보다 먼저 불러온다. 변환기는 사용하지 않는다.
        stage('Torch/양자화 준비 후 두 RKNN 초기화')
        import torch
        torch.set_num_threads(4)
        sys.path.insert(0,str(bundle))
        from fcm_common import quantize_feature,dequantize_frame
        from rknnlite.api import RKNNLite
        for model in (prefix_model,fenet_model):
            engine=RKNNLite();engines.append(engine)
            if engine.load_rknn(str(model))!=0 or engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('RKNN 초기화 실패')
        report.update(prefix_rknn_sha256=PREFIX_SHA,fenet_rknn_sha256=FENET_SHA,input_sha256=contract['input_sha256'],preprocessing_record=contract['preprocessing'],quantizer_source_sha256=sha(common),hm_config_sha256=sha(config),hm_encoder_sha256=sha(encoder))
        raw=folder/'input10.yuv';stream=folder/'stream.bin';enc_recon=folder/'encoder_recon10.yuv'
        command=[str(encoder),'-c',str(config),'--Level=6.2','--InputBitDepth=10','--InternalBitDepth=10','--InputChromaFormat=400','--ConformanceWindowMode=1','--IntraPeriod=1','--GOPSize=1','-i',str(raw),'-f','1','-fr','1','-wdt','192','-hgt','192','-q',str(args.qp),'-b',str(stream),'--ReconFile='+str(enc_recon)]
        report['encoder_command']=command
        rows=[];warmups=[]
        stage('실제 연속 호출: 워밍업3회 후5회 측정')
        for i in range(8):
            start=perf_counter()
            feature_outputs=engines[0].inference(inputs=[inputs],data_format=['nhwc']);t1=perf_counter()
            feature=output_nchw(feature_outputs,(1,1408,22,22))
            fenet_input=np.ascontiguousarray(feature.transpose(0,2,3,1));t2=perf_counter()
            y_outputs=engines[1].inference(inputs=[fenet_input],data_format='nhwc');t3=perf_counter()
            y=output_nchw(y_outputs,(1,256,12,12))
            if y.max()<=y.min():raise RuntimeError('FENet이 상수를 출력했습니다.')
            latent=torch.from_numpy(y[0]);std=float(latent.std());mean=float(latent.mean())
            q=quantize_feature(latent,n_bit=10)
            if q.shape!=(192,192) or not np.isfinite(q).all() or q.min()<0 or q.max()>1023:raise RuntimeError('양자화 프레임 규격 오류')
            q.astype('<u2').tofile(raw);t4=perf_counter()
            coded=subprocess.run(command,cwd=folder,capture_output=True,text=True,timeout=120);t5=perf_counter()
            if coded.returncode!=0:raise RuntimeError('HM 부호화 실패: '+coded.stdout[-1000:]+coded.stderr[-1000:])
            bits=stream.read_bytes()
            if not bits:raise RuntimeError('빈 비트스트림')
            metadata={'C':256,'H':12,'W':12,'frame_height':192,'frame_width':192,'bitdepth':10,'qp':args.qp,'std':std,'mean':mean,'bitstream_bytes':len(bits)}
            end=perf_counter()
            row={'prefix_api_ms':(t1-start)*1000,'feature_check_pack_ms':(t2-t1)*1000,'fenet_api_ms':(t3-t2)*1000,'latent_check_stats_quant_tile_write_ms':(t4-t3)*1000,'hm_encode_process_ms':(t5-t4)*1000,'bitstream_read_metadata_prepare_ms':(end-t5)*1000,'board_encode_ms':(end-start)*1000,'bitstream_bytes':len(bits)}
            (warmups if i<3 else rows).append(row)
            # 로그와 결과 저장은 계측 구간 밖에서 수행한다.
            (folder/f'hm_encode_{i+1:02d}.log').write_text(coded.stdout+'\n'+coded.stderr)
            print(f'{i+1}/8 '+('워밍업' if i<3 else '측정')+f': 보드={row["board_encode_ms"]:.2f}ms, k4={row["prefix_api_ms"]:.2f}ms, FENet={row["fenet_api_ms"]:.2f}ms, 양자화등={row["latent_check_stats_quant_tile_write_ms"]:.2f}ms, HM={row["hm_encode_process_ms"]:.2f}ms, 비트스트림={len(bits)}B',flush=True)
        stage('마지막 비트스트림만 복호화하여 검증 (위 시간에 포함하지 않음)')
        decoded=folder/'decoded10.yuv'
        dec_command=[str(decoder),'-b',str(stream),'-o',str(decoded)]
        report['decoder_command']=dec_command
        dec=subprocess.run(dec_command,cwd=folder,capture_output=True,text=True,timeout=120)
        (folder/'hm_decode.log').write_text(dec.stdout+'\n'+dec.stderr)
        if dec.returncode!=0 or not decoded.is_file() or decoded.stat().st_size!=73728:raise RuntimeError('마지막 비트스트림 HM 복호화 실패/크기 오류')
        qhat=np.fromfile(decoded,dtype='<u2').reshape(192,192)
        if qhat.max()>1023 or np.std(qhat.astype(np.float64))==0:raise RuntimeError('복호화 프레임 범위/상수 오류')
        if not enc_recon.is_file() or not np.array_equal(np.fromfile(enc_recon,dtype='<u2'),qhat.ravel()):raise RuntimeError('인코더 재구성과 디코더 출력 불일치')
        restored=dequantize_frame(qhat.astype(int),256,12,12,std,mean,n_bit=10).detach().cpu().numpy()
        error=metrics(restored,y)
        np.save(folder/'last_prefix_feature.npy',feature,allow_pickle=False)
        np.save(folder/'last_fenet_y.npy',y,allow_pickle=False)
        np.save(folder/'last_latent_after_hm.npy',restored,allow_pickle=False)
        write_json(folder/'metadata.json',dict(metadata,status='diagnostic metadata, not a negotiated server wire format'))
        measured={key:{'mean':float(np.mean([r[key] for r in rows])),'median':float(np.median([r[key] for r in rows])),'p95':float(np.percentile([r[key] for r in rows],95))} for key in rows[0]}
        report.update(state='completed',board_encode_execution_completed=True,codec_roundtrip_completed=True,measured=measured,per_call=rows,warmups=warmups,last_output_shape=list(y.shape),last_hm_restored_shape=list(restored.shape),last_quantization_hm_latent_error=error,latent_float32_bytes=int(y.nbytes),bitstream_sha256=sha(stream),encoder_decoder_reconstruction_matches=True,bytes_note='HM 비트스트림만 포함. 통계/JSON/전송 헤더/네트워크는 제외.',quality_note='동작과 형상·유한값 점검 완료. DRNet 이후 특징 품질/최종 탐지/mAP 합격을 뜻하지 않음.',timing_note='실제 연속 구간을 측정한 값이며 앞선 개별 중앙값의 합이 아님. 고정 입력1개 반복/서버 없는 보드 부호화 서비스시간이고 센서 E2E가 아님.',codec_profile='기존 HM config + 명시적10bit400/intra/QP. combined4 추가 옵션 없음.')
        return 0
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        for engine in reversed(engines):engine.release()
        write_json(folder/'report.json',report)
        print('보드 연속 부호화 결과:',folder,flush=True);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':sys.exit(main())
