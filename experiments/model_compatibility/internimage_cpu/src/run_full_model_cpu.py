"""공식 CB-DINO H 전체 가중치·CPU FP32·고정640 입력 실행 검사."""
import argparse
import contextlib
from datetime import datetime
import gc
import hashlib
import importlib
import json
from pathlib import Path
import platform
import resource
import sys
import time
import types
import numpy as np
import torch
from test_cpu_ops import ROOT
from test_detector_cpu import cpu_dcn_adapter

CHECKPOINT_SHA='b2f51e42590254cd765b195b8a58c7f0621c36433a5a1e101c288fda977ffaa1'


@contextlib.contextmanager
def meta_construction():
    original=torch.linspace
    def constants(*args,**kwargs):
        kwargs['device']='cpu'
        return original(*args,**kwargs)
    torch.linspace=constants
    try:
        with torch.device('meta'):
            yield
    finally:
        torch.linspace=original


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args()
    weight=args.checkpoint.expanduser().resolve()
    out=ROOT/'reports'/('full_cpu_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    report=dict(state='running',stage='체크포인트 확인',device='cpu',dtype='float32',
                input_shape=[1,3,640,640],checkpoint=str(weight),
                scope='공식 CB-DINO H 전체 구성·사전학습 가중치·CPU FP32 1회 실행. 합성 입력으로 전체 계산 성공 여부만 검사, mAP·NPU·FP16 불가 검증 아님.')
    def save():
        tmp=out/'report.json.tmp'
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2));tmp.replace(out/'report.json')
    def stage(text):
        report['stage']=text;save();print(text,flush=True)
    save();print('결과 폴더:',out,flush=True)
    try:
        if weight.stat().st_size!=4362821890:raise RuntimeError('공식 체크포인트 크기 불일치')
        digest=hashlib.sha256()
        with weight.open('rb') as file:
            for chunk in iter(lambda:file.read(8*1024**2),b''):digest.update(chunk)
        if digest.hexdigest()!=CHECKPOINT_SHA:raise RuntimeError('공식 체크포인트 SHA256 불일치')
        report['checkpoint_sha256']=CHECKPOINT_SHA
        torch.set_num_threads(4);torch.manual_seed(20261123)
        stage('CPU 실행 프레임워크 import')
        from cpu_imports import prepare_cpu_imports, CALLED_UNAVAILABLE
        prepare_cpu_imports()
        import mmcv
        import mmdet
        from mmdet.models import build_detector
        report.update(mmcv=mmcv.__version__,mmdet=mmdet.__version__,torch=torch.__version__,machine=platform.machine())
        cpu_dcn_adapter()
        repo=ROOT/'vendor/InternImage/detection'
        package=types.ModuleType('mmdet_custom');package.__path__=[str(repo/'mmdet_custom')]
        sys.modules['mmdet_custom']=package
        importlib.import_module('mmdet_custom.models')
        cfg=mmcv.Config.fromfile(str(repo/'configs/coco/dino_4scale_cbinternimage_h_objects365_coco_ss.py'))
        stage('공식 전체 H 구성 생성 (meta, 대형 임의 가중치 할당 제외)')
        with meta_construction():model=build_detector(cfg.model)
        report['parameters']=sum(p.numel() for p in model.parameters())
        stage('공식 체크포인트 mmap 로딩')
        loaded=torch.load(str(weight),map_location='cpu',weights_only=True,mmap=True)
        state=loaded['state_dict']
        stage('실제 모델 가중치를 CPU FP32로 준비')
        # mmap된 FP16 파일을 유지하며 실제 모델에 필요한 FP32 텐서만 만듭니다.
        # 모델과 별도 state_dict의 FP32 사본 두 개를 만들지 않습니다.
        for index,key in enumerate(list(state)):
            value=state[key]
            if value.is_floating_point():state[key]=value.float()
            if index%100==0:
                report['prepared_tensors']=index+1;save()
                print(f'FP32 준비 {index+1}/{len(state)}',flush=True)
        stage('실제 전체 모델에 가중치 strict 로딩')
        model.load_state_dict(state,strict=True,assign=True)
        if any(p.device.type=='meta' for p in model.parameters()) or any(b.device.type=='meta' for b in model.buffers()):
            raise RuntimeError('모델에 meta 텐서가 남아 있습니다.')
        del loaded,state,value;gc.collect()
        model.cpu();model.eval()
        stage('공식 전체 모델 CPU 추론 시작')
        image=torch.randn(1,3,640,640)
        metadata=dict(img_shape=(640,640,3),ori_shape=(640,640,3),pad_shape=(640,640,3),
                      batch_input_shape=(640,640),scale_factor=np.ones(4,dtype=np.float32),flip=False)
        tick=time.perf_counter()
        with torch.inference_mode():results=model.simple_test(image,[metadata],rescale=True)
        elapsed=time.perf_counter()-tick
        if len(results)!=1 or len(results[0])!=80:raise RuntimeError('전체 탐지 출력 형식 오류')
        if not all(b.ndim==2 and b.shape[1]==5 and np.isfinite(b).all() for b in results[0]):
            raise RuntimeError('전체 탐지 박스·점수 오류')
        if CALLED_UNAVAILABLE:raise RuntimeError('미지원 연산 호출이 있었습니다.')
        report.update(state='completed',stage='공식 전체 모델 CPU 실행 완료',inference_s=elapsed,
                      output_classes=80,output_boxes=sum(len(b) for b in results[0]),
                      interpretation='이 장치의 고정640·batch1·CPU FP32 조건에서 전체 모델 실행 성공. 다른 조건은 별도 판단.')
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['process_peak_rss_mib']=peak/(1024**2 if platform.system()=='Darwin' else 1024)
        save();print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
