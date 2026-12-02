"""CB-InternImage-H의 실제 Stem 구성만 RK3588에서 검증. 임의 가중치·고정640 입력."""
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
SOURCE_SHA='fecc0905f9dcb568d1276b16c8735e4ebff21d3e5e25dd1ba4ae16ca4f5ec10f'


def main():
    source=ROOT/'vendor/intern_image.py'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise RuntimeError('확인한 공식 소스와 해시가 다릅니다.')
    selected={'to_channels_first','to_channels_last','build_norm_layer','build_act_layer','StemLayer'}
    tree=ast.parse(source.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in selected]
    if {n.name for n in nodes}!=selected:raise RuntimeError('공식 Stem 정의 확인 필요')
    ns=dict(torch=torch,nn=nn,F=F)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
    out=ROOT/'runs'/('stem_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    models=ROOT/'models';models.mkdir(exist_ok=True)
    report=dict(state='running',stage='CPU 기준 출력',
        scope='공식 CB-InternImage-H 입력 Stem: 3→160→320채널, LN/GELU, 고정640, batch1. 임의 가중치이며 전체 백본·전체 탐지·FCM·학습된 모델 정확도·메모리 한계 검증이 아님.')
    runtime=builder=None
    try:
        torch.set_num_threads(4);torch.manual_seed(20261123)
        model=ns['StemLayer'](in_chans=3,out_chans=320,act_layer='GELU',norm_layer='LN').eval()
        x=torch.randn(1,3,640,640)
        with torch.inference_mode():reference=model(x).numpy()
        assert reference.shape==(1,160,160,320)
        report['parameters']=sum(p.numel() for p in model.parameters())
        onnx_path=models/'internimage_h_stem_test.onnx'
        torch.onnx.export(model,x,str(onnx_path),opset_version=12,input_names=['images'],output_names=['stem_nhwc'])
        del model
        # torch를 먼저 불러온 뒤 RKNN을 import하여 기존 logging 충돌을 피합니다.
        from rknn.api import RKNN
        builder=RKNN(verbose=False)
        report['stage']='RKNN 변환'
        builder.config(target_platform='rk3588',mean_values=[[0,0,0]],std_values=[[1,1,1]])
        for name,fn in [('load',lambda:builder.load_onnx(model=str(onnx_path))),
                        ('build',lambda:builder.build(do_quantization=False)),
                        ('export',lambda:builder.export_rknn(str(models/'internimage_h_stem_test_fp.rknn')))]:
            print('Stem RKNN '+name,flush=True)
            code=fn()
            if code!=0:raise RuntimeError(f'RKNN {name} 실패: {code}')
        builder.release();builder=None
        from rknnlite.api import RKNNLite
        runtime=RKNNLite()
        report['stage']='NPU 초기화'
        if runtime.load_rknn(str(models/'internimage_h_stem_test_fp.rknn'))!=0 or runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:
            raise RuntimeError('Stem NPU 초기화 실패')
        report['stage']='NPU 추론'
        inp=np.ascontiguousarray(x.numpy().transpose(0,2,3,1))
        tick=perf_counter();values=runtime.inference(inputs=[inp],data_format=['nhwc']);ms=(perf_counter()-tick)*1000
        if values is None or len(values)!=1:raise RuntimeError('Stem 출력 개수 오류')
        actual=values[0]
        report['runtime_output_shape']=list(actual.shape)
        # RKNN이 출력 형식을 바꿨다면 레이아웃만 명시적으로 되돌립니다.
        if actual.shape==(1,320,160,160):actual=actual.transpose(0,2,3,1)
        if actual.shape!=reference.shape or not np.isfinite(actual).all():raise RuntimeError('Stem 출력 형상·값 오류')
        delta=actual.astype(np.float64)-reference
        sample = ROOT/'transfer_stem'
        sample.mkdir(exist_ok=True)
        np.save(sample/'stem_cpu.npy',reference)
        np.save(sample/'stem_npu.npy',np.ascontiguousarray(actual))
        (sample/'metadata.json').write_text(json.dumps(dict(source_sha256=SOURCE_SHA, layout='NHWC', shape=list(actual.shape), dtype=str(actual.dtype), weights='임의 가중치', run=str(out)),ensure_ascii=False,indent=2))
        report['transfer_sample']=str(sample)
        report.update(state='completed',stage='Stem NPU 실행 완료',first_api_ms=ms,
                      compared_layout='NHWC',relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(reference),1e-12)),
                      max_abs=float(np.abs(delta).max()))
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        if builder is not None:builder.release()
        if runtime is not None:runtime.release()
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
        print('저장:',out,flush=True)


if __name__=='__main__':main()
