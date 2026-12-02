"""공식 CBDINO 전체 탐지 경로의 축소 구성 CPU 점검. 대형 가중치 미사용."""
import ast
from datetime import datetime
import importlib
import json
from pathlib import Path
import sys
import types
import time
import numpy as np
import torch
from torch import nn
from test_cpu_ops import ROOT, extract


def cpu_dcn_adapter():
    ns=dict(torch=torch,nn=nn,F=torch.nn.functional,math=__import__('math'),warnings=__import__('warnings'),
            constant_=nn.init.constant_,xavier_uniform_=nn.init.xavier_uniform_)
    extract('dcnv3_func.py',['_get_reference_points','_generate_dilation_grids','dcnv3_core_pytorch'],ns)
    extract('dcnv3.py',['to_channels_first','to_channels_last','build_norm_layer','build_act_layer',
                       '_is_power_of_2','CenterFeatureScaleModule','DCNv3_pytorch'],ns)
    parent=ns['DCNv3_pytorch']
    class DCNv3CPU(parent):
        def __init__(self,*args,use_dcn_v4_op=False,**kwargs):
            if use_dcn_v4_op:raise RuntimeError('DCNv4는 이번 테스트 범위 밖입니다.')
            super().__init__(*args,**kwargs)
    package=types.ModuleType('ops_dcnv3');package.__path__=[]
    modules=types.ModuleType('ops_dcnv3.modules');modules.DCNv3=DCNv3CPU
    package.modules=modules
    sys.modules.update({'ops_dcnv3':package,'ops_dcnv3.modules':modules})


def main():
    out=ROOT/'reports'/('detector_cpu_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    report=dict(state='running',stage='패키지 import',scope='실제 MMDetection·공식 CBDINO 클래스를 CPU 어댑터와 축소 구성·임의 가중치로 실행. H 모델·사전학습 탐지·메모리 한계 검증 아님.')
    def save():
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    save();print('결과:',out,flush=True)
    try:
        torch.set_num_threads(4);torch.manual_seed(20261123)
        from cpu_imports import prepare_cpu_imports, CALLED_UNAVAILABLE
        prepare_cpu_imports()
        import mmcv
        import mmdet
        from mmdet.models import build_detector
        cpu_dcn_adapter()
        # 원본의 데이터셋 학습 플러그인은 건너뛰고 탐지 모델 플러그인만 불러옵니다.
        repo=ROOT/'vendor/InternImage/detection'
        package=types.ModuleType('mmdet_custom');package.__path__=[str(repo/'mmdet_custom')]
        sys.modules['mmdet_custom']=package
        importlib.import_module('mmdet_custom.models')
        report.update(stage='축소 모델 생성',mmcv=mmcv.__version__,mmdet=mmdet.__version__);save()
        cfg=mmcv.Config.fromfile(str(repo/'configs/coco/dino_4scale_cbinternimage_h_objects365_coco_ss.py'))
        model_cfg=cfg.model
        model_cfg.backbone.channels=32
        model_cfg.backbone.depths=[1,1,2,1]
        model_cfg.backbone.groups=[1,2,4,8]
        model_cfg.backbone.drop_path_rate=0.
        model_cfg.backbone.with_cp=False
        model_cfg.backbone.level2_post_norm_block_ids=[0,1]
        model_cfg.neck[0].in_channels=[64,128,256]
        model_cfg.bbox_head.num_query=20
        model_cfg.bbox_head.transformer.two_stage_num_proposals=20
        model_cfg.test_cfg.max_per_img=20
        model=build_detector(model_cfg)
        model.init_weights()
        model.cpu();model.eval()
        report.update(stage='전체 탐지 경로 CPU 추론',parameters=sum(p.numel() for p in model.parameters()));save()
        image=torch.randn(1,3,64,64)
        metadata=dict(img_shape=(64,64,3),ori_shape=(64,64,3),pad_shape=(64,64,3),
                      batch_input_shape=(64,64),scale_factor=np.ones(4,dtype=np.float32),flip=False)
        start=time.perf_counter()
        with torch.inference_mode():
            result=model.simple_test(image,[metadata],rescale=True)
        elapsed=time.perf_counter()-start
        assert len(result)==1 and len(result[0])==80
        for boxes in result[0]:
            assert boxes.ndim==2 and boxes.shape[1]==5 and np.isfinite(boxes).all()
        if CALLED_UNAVAILABLE:raise RuntimeError('미지원 연산 호출이 있었습니다.')
        report.update(state='completed',stage='공식 CBDINO 축소 구성 전체 탐지 경로 CPU 실행 완료',
                      first_inference_s=elapsed,output_classes=len(result[0]),
                      output_boxes=sum(len(x) for x in result[0]),
                      note='임의 가중치이므로 탐지 내용에 정확도 의미 없음. 이 결과는 H 가중치 로딩 성공을 보장하지 않음.')
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        save();print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
