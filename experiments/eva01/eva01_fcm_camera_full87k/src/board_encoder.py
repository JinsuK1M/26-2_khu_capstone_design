"""Reuse the actually validated full87k RKNN pair; never build or swap live models."""
from pathlib import Path
import hashlib,importlib.util,json,subprocess,time
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def output_nchw(outputs,shape):
    if outputs is None or len(outputs)!=1:raise RuntimeError('RKNN 출력 개수 오류')
    y=np.asarray(outputs[0])
    if y.shape==(shape[0],shape[2],shape[3],shape[1]):y=y.transpose(0,3,1,2)
    if y.shape!=shape or y.dtype.kind!='f' or not np.isfinite(y).all():raise RuntimeError('RKNN 출력 규격/유한값 오류')
    return np.ascontiguousarray(y,dtype=np.float32)


class BoardEncoder:
    def __init__(self,folder,provenance):
        self.folder=folder;self.engines=[];self.np=np
        experiments=Path.home()/'yolox_project/experiments'
        validation=experiments/'eva01_fenet_L100_full_validation'
        run=validation/'runs'/provenance['validation_run']
        report_path=run/'report.json';build_path=run/'build_report.json'
        if sha(report_path)!=provenance['validation_report_sha256'] or sha(build_path)!=provenance['build_report_sha256']:raise RuntimeError('실제 최종87k 보드 검증 기록 해시 불일치')
        checked=json.loads(report_path.read_text());built=json.loads(build_path.read_text())
        if checked.get('state')!='completed' or not checked.get('numeric_screen_pass') or not checked.get('golden_hm_exact_match'):raise RuntimeError('최종87k 보드 검증 미통과')
        if built.get('state')!='completed' or built['source_onnx_sha256']!=provenance['fenet_onnx_sha256']:raise RuntimeError('최종 빌드 기록 불일치')
        prefix=experiments/'eva01_board_k4_layout_v2'
        models=[prefix/'models/eva01_k4_352_fp.rknn',run/'fenet_full_stable_rms32_fp.rknn']
        digests=['b6d833638fe9e99e54b1fa8dd5fa13cb611c8216ae50965c8e27b302e531ebb6',provenance['fenet_rknn_sha256']]
        for path,digest in zip(models,digests):
            if sha(path)!=digest:raise RuntimeError('검증 모델 해시 불일치: '+str(path))
        if checked['candidate_rknn_sha256']!=digests[1] or built['rknn_sha256']!=digests[1]:raise RuntimeError('최종 검증/RKNN 연결 불일치')
        contract=json.loads((prefix/'configs/contract.json').read_text());source=prefix/'inputs/input_nchw.npy'
        if sha(source)!=contract['input_sha256']:raise RuntimeError('고정 입력 버퍼 해시 불일치')
        x=np.load(source,allow_pickle=False)
        if x.shape!=(1,3,352,352) or x.dtype!=np.float32 or not np.isfinite(x).all():raise RuntimeError('고정 입력 규격 오류')
        self.inputs=np.ascontiguousarray(x.transpose(0,2,3,1))
        common=validation/'src/fcm_common.py'
        hm=Path.home()/'yolox_project/fcm_l37/fcm_bundle/hm'
        self.encoder=hm/'bin/TAppEncoderStatic';self.config=hm/'cfg/encoder_intra_main_rext.cfg'
        for path,digest in [(common,'9460670f9c476b12bf082751c1e743f2eea997a3eaf45af67b2db8ed9704083c'),
            (self.encoder,'e66c479a4fdeae2c5bf82b177cdd6d2781107e8d550ce2805edb96a61caf714f'),
            (self.config,'47fd69a48c0c3b69d5ea9ab28ddb755e384e17311b63512ca3ce844af5195e98')]:
            if sha(path)!=digest:raise RuntimeError('검증했던 양자화/HM 파일 불일치: '+str(path))
        import torch
        torch.set_num_threads(4);self.torch=torch
        spec=importlib.util.spec_from_file_location('full87k_quantizer',common)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);self.quantize=module.quantize_feature
        from rknnlite.api import RKNNLite
        try:
            for path in models:
                e=RKNNLite();self.engines.append(e)
                if e.load_rknn(str(path))!=0 or e.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('RKNN 초기화 실패')
        except BaseException:self.close();raise
        self.last_feature=self.last_y=None
        self.record={'training_pair':'L100_full87k','prefix_rknn_sha256':digests[0],'fenet_rknn_sha256':digests[1],
            'validated_fenet_path':str(models[1]),'validation_report_sha256':sha(report_path),
            'input_sha256':sha(source),'preprocessing':contract['preprocessing'],'npu_core':'NPU_CORE_0'}

    def encode(self,frame_id):
        start=time.perf_counter()
        feature=output_nchw(self.engines[0].inference(inputs=[self.inputs],data_format='nhwc'),(1,1408,22,22))
        bridge=np.ascontiguousarray(feature.transpose(0,2,3,1))
        y=output_nchw(self.engines[1].inference(inputs=[bridge],data_format='nhwc'),(1,256,12,12))
        if y.max()<=y.min():raise RuntimeError('상수 FENet 출력')
        latent=self.torch.from_numpy(y[0]);std,mean=float(latent.std()),float(latent.mean())
        frame=self.quantize(latent,n_bit=10)
        if frame.shape!=(192,192) or not np.isfinite(frame).all() or frame.min()<0 or frame.max()>1023:raise RuntimeError('양자화 프레임 오류')
        raw=self.folder/'input10.yuv';stream=self.folder/'stream.bin';frame.astype('<u2').tofile(raw)
        cmd=[str(self.encoder),'-c',str(self.config),'--Level=6.2','--InputBitDepth=10','--InternalBitDepth=10','--InputChromaFormat=400','--ConformanceWindowMode=1','--IntraPeriod=1','--GOPSize=1',
            '-i',str(raw),'-f','1','-fr','1','-wdt','192','-hgt','192','-q','20','-b',str(stream)]
        result=subprocess.run(cmd,cwd=self.folder,capture_output=True,text=True,timeout=120)
        if result.returncode:raise RuntimeError('HM 실패: '+result.stdout[-1000:]+result.stderr[-1000:])
        bits=stream.read_bytes()
        if not bits:raise RuntimeError('빈 비트스트림')
        meta={'C':256,'H':12,'W':12,'frame_height':192,'frame_width':192,'bitdepth':10,'qp':20,'std':std,'mean':mean,'bitstream_bytes':len(bits)}
        elapsed=(time.perf_counter()-start)*1000
        self.last_feature,self.last_y=feature,y
        return bits,meta,elapsed,result.stdout+'\n'+result.stderr

    def save_last_outputs(self):
        if self.last_feature is not None:
            np.save(self.folder/'last_prefix_feature.npy',self.last_feature,allow_pickle=False)
            np.save(self.folder/'last_fenet_y.npy',self.last_y,allow_pickle=False)

    def close(self):
        for e in reversed(self.engines):e.release()
        self.engines=[]
