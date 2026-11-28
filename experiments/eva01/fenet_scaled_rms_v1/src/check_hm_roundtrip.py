"""저장된 EVA FENet 출력 → 기존 YOLOX 양자화/타일링 → HM 왕복 → 잠재 특징 손실 점검.

팀원 EVA 구현과의 일치/서버 프로토콜 합의는 별도. DRNet/최종 탐지/mAP는 실행하지 않는다.
"""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import argparse,hashlib,json,os,subprocess,sys
import numpy as np

ROOT=Path.home()/'yolox_project/experiments/eva01_fenet_scaled_rms_v1'
COMMON_SHA='9460670f9c476b12bf082751c1e743f2eea997a3eaf45af67b2db8ed9704083c'
CHAIN='prefix_fenet_chain_20261129_013926_302237'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def write_json(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def metrics(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('비교 텐서의 형상/유한값 오류')
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel();delta=a-b
    return {'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(b),1e-30)),'cosine':float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)),'max_abs':float(np.abs(delta).max()),'mean_abs':float(np.abs(delta).mean()),'rmse':float(np.sqrt(np.mean(delta**2)))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,help='별도 잠재 특징 파일. 생략하면 검증된 연속 실행 출력을 사용')
    parser.add_argument('--bundle',type=Path,default=Path.home()/'yolox_project/fcm_l37/fcm_bundle')
    parser.add_argument('--hm-dir',type=Path)
    parser.add_argument('--output-root',type=Path,default=ROOT/'runs')
    parser.add_argument('--qp',type=int,default=20)
    args=parser.parse_args()
    if not 0<=args.qp<=51:parser.error('QP는0~51이어야 합니다.')
    folder=args.output_root.expanduser().resolve()/('hm_roundtrip_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True)
    report={'state':'running','scope':'이미 저장된 FENet 출력의 기존 YOLOX 양자화/타일링 및 HM 인코딩/디코딩/통계 복원 시험. k4/FENet은 다시 실행하지 않음. DRNet/서버/네트워크/탐지/mAP/정식 지연 비교 아님.','compatibility_with_teammate_eva_path':'not_yet_confirmed','qp':args.qp,'warmup':0,'calls':1,'source_script_sha256_from_mac':os.environ.get('EVA_DIAGNOSTIC_SCRIPT_SHA256')}
    def stage(message):
        report['stage']=message;write_json(folder/'report.json',report);print('[HM 왕복]',message,flush=True)
    try:
        stage('입력 및 기존 양자화 코드/HM 파일 확인')
        if args.input is None:
            chain=json.loads((ROOT/'runs'/CHAIN/'report.json').read_text())
            if chain.get('state')!='completed' or chain.get('provisional_component_numeric_screen_pass') is not True:raise RuntimeError('연속 실행 통과 기록이 없습니다.')
            if chain['fenet_rknn_sha256']!='942670e34c2ff78fa64c62d9f8c06d9a1a4250efcbb9caf3343ccb0544f54dac':raise RuntimeError('원하는20k FENet 결과가 아닙니다.')
            source=ROOT/'runs'/CHAIN/'fenet_y_nchw.npy'
            report['source_chain_report']=str(ROOT/'runs'/CHAIN/'report.json')
        else:source=args.input.expanduser().resolve()
        y=np.load(source,allow_pickle=False)
        if y.shape!=(1,256,12,12) or y.dtype!=np.float32 or not np.isfinite(y).all() or y.max()<=y.min():raise RuntimeError('입력은 유한한 비상수 float32 (1,256,12,12)이어야 합니다.')
        bundle=args.bundle.expanduser().resolve();common=bundle/'fcm_common.py'
        report['quantizer_source_file']=str(common);report['quantizer_source_sha256']=sha(common)
        if report['quantizer_source_sha256']!=COMMON_SHA:raise RuntimeError('기존 양자화 코드가 준비한 기준과 다릅니다. 소스를 확인한 뒤 진행해야 합니다.')
        hm=(args.hm_dir or Path(os.environ.get('FCM_HM_DIR',str(bundle/'hm')))).expanduser().resolve()
        encoder=hm/'bin/TAppEncoderStatic';decoder=hm/'bin/TAppDecoderStatic';config=hm/'cfg/encoder_intra_main_rext.cfg'
        for path in (encoder,decoder,config):
            if not path.is_file():raise RuntimeError('기존 HM 파일이 없습니다: '+str(path))
        if not all(os.access(p,os.X_OK) for p in (encoder,decoder)):raise RuntimeError('HM 바이너리 실행 권한 확인 필요')
        report.update(source_file=str(source),source_sha256=sha(source),latent_shape=list(y.shape),latent_float32_bytes=int(y.nbytes),hm_encoder_sha256=sha(encoder),hm_decoder_sha256=sha(decoder),hm_config_sha256=sha(config))
        stage('기존 PyTorch 양자화/복원 함수 import (NPU 라이브러리는 불러오지 않음)')
        import torch
        torch.set_num_threads(4)
        sys.path.insert(0,str(bundle))
        from fcm_common import quantize_feature,dequantize_frame
        latent=torch.from_numpy(np.ascontiguousarray(y[0]))
        std=float(latent.std());mean=float(latent.mean())
        report['restoration_statistics']={'std':std,'mean':mean,'std_convention':'torch.std default sample standard deviation (correction=1)'}
        stage('10비트 양자화 및192×192 타일 배치')
        tick=perf_counter();q=quantize_feature(latent,n_bit=10);quant_ms=(perf_counter()-tick)*1000
        if q.shape!=(192,192) or not np.isfinite(q).all() or q.min()<0 or q.max()>1023:raise RuntimeError('양자화 프레임 규격/범위 오류')
        quant_only=dequantize_frame(q,256,12,12,std,mean,n_bit=10).detach().cpu().numpy()
        q.astype('<u2').tofile(folder/'input10.yuv')
        np.save(folder/'quantized_frame.npy',q.astype(np.uint16),allow_pickle=False)
        np.save(folder/'latent_before_codec.npy',y,allow_pickle=False)
        bitstream=folder/'stream.bin';enc_recon=folder/'encoder_recon10.yuv';decoded=folder/'decoded10.yuv'
        enc_cmd=[str(encoder),'-c',str(config),'--Level=6.2','--InputBitDepth=10','--InternalBitDepth=10','--InputChromaFormat=400','--ConformanceWindowMode=1','--IntraPeriod=1','--GOPSize=1','-i',str(folder/'input10.yuv'),'-f','1','-fr','1','-wdt','192','-hgt','192','-q',str(args.qp),'-b',str(bitstream),'--ReconFile='+str(enc_recon)]
        dec_cmd=[str(decoder),'-b',str(bitstream),'-o',str(decoded)]
        report['encoder_command']=enc_cmd;report['decoder_command']=dec_cmd
        def run(command,label):
            stage(label+' 시작')
            tick=perf_counter()
            completed=subprocess.run(command,cwd=folder,capture_output=True,text=True,timeout=120)
            elapsed=(perf_counter()-tick)*1000
            (folder/(label+'.log')).write_text(completed.stdout+'\n'+completed.stderr)
            if completed.returncode!=0:raise RuntimeError(label+' 실패: '+completed.stdout[-1000:]+completed.stderr[-1000:])
            return elapsed
        enc_ms=run(enc_cmd,'HM_encode')
        if not bitstream.is_file() or bitstream.stat().st_size==0:raise RuntimeError('HM 비트스트림이 비어 있습니다.')
        dec_ms=run(dec_cmd,'HM_decode')
        if decoded.stat().st_size!=192*192*2:raise RuntimeError('복호화 파일 크기가10비트 단색192×192의16비트 저장 크기와 다릅니다.')
        reconstructed=np.fromfile(decoded,dtype='<u2').reshape(192,192)
        if reconstructed.max()>1023:raise RuntimeError('복호화 샘플이10비트 범위를 벗어납니다.')
        encoder_decoder_match=None
        if enc_recon.is_file():
            if enc_recon.stat().st_size!=decoded.stat().st_size:raise RuntimeError('인코더 재구성과 디코더 파일 크기 불일치')
            encoder_decoder_match=bool(np.array_equal(np.fromfile(enc_recon,dtype='<u2'),reconstructed.ravel()))
            if not encoder_decoder_match:raise RuntimeError('HM 인코더 재구성과 디코더 출력이 다릅니다.')
        if np.std(reconstructed.astype(np.float64))==0:raise RuntimeError('복호화 프레임이 상수여서 기존 통계 복원 함수를 적용할 수 없습니다.')
        stage('역타일링·통계 복원 및 잠재 특징 손실 계산')
        restored=dequantize_frame(reconstructed.astype(int),256,12,12,std,mean,n_bit=10).detach().cpu().numpy()
        quant_error=metrics(quant_only,y);combined_error=metrics(restored,y)
        np.save(folder/'latent_after_quantization_only.npy',quant_only,allow_pickle=False)
        np.save(folder/'latent_after_hm.npy',restored,allow_pickle=False)
        bits=bitstream.stat().st_size
        report.update(state='completed',codec_roundtrip_completed=True,shape_after_restore=list(restored.shape),dtype_after_restore=str(restored.dtype),quant10_frame_shape=[192,192],quant10_raw_storage_bytes=192*192*2,bitstream_bytes=bits,bitstream_sha256=sha(bitstream),bytes_note='bitstream_bytes는 HM 비트스트림만 포함. JSON 메타데이터/전송 헤더/네트워크 바이트 제외.',quantization_and_statistics_restore_error=quant_error,quantization_hm_and_statistics_restore_error=combined_error,hm_frame_rmse=float(np.sqrt(np.mean((reconstructed.astype(np.float64)-q)**2))),encoder_decoder_reconstruction_matches=encoder_decoder_match,timing_ms={'quantize_tile':quant_ms,'hm_encode_process':enc_ms,'hm_decode_process':dec_ms},timing_note='워밍업 없는 한 번의 보드 코덱 시험. 실제 k4/FENet 연속 구간이나 E2E 측정이 아니며 이전 측정 중앙값에 더해 E2E로 표현하지 않음.',quality_note='completed는 부호화/복호화/형상·유한값 검사 완료를 뜻함. 손실이 작은지/탐지 정확도가 유지되는지의 합격 판정이 아님.',codec_profile='existing HM config + explicit 10bit 400 intra QP; combined4 추가 옵션은 적용하지 않음',wire_format_note='이 파일 묶음은 오프라인 시험 산출물이며 서버 전송 프로토콜을 정의하지 않음.')
        write_json(folder/'metadata.json',{'C':256,'H':12,'W':12,'frame_height':192,'frame_width':192,'bitdepth':10,'std':std,'mean':mean,'qp':args.qp,'bitstream_file':'stream.bin','bitstream_bytes':bits,'status':'diagnostic metadata only; EVA server compatibility not confirmed'})
        return 0
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        write_json(folder/'report.json',report)
        print('HM 왕복 결과:',folder,flush=True);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':sys.exit(main())
