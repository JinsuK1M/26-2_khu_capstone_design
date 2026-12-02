"""공식 소스의 CPU 참조 연산을 격리해서 실행. 전체 모델 호환성 검증 아님."""
import ast
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import warnings
from time import perf_counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'dcnv3_func.py': 'https://raw.githubusercontent.com/OpenGVLab/InternImage/master/detection/ops_dcnv3/functions/dcnv3_func.py',
    'dcnv3.py': 'https://raw.githubusercontent.com/OpenGVLab/InternImage/master/detection/ops_dcnv3/modules/dcnv3.py',
    'ms_deform_attn_func.py': 'https://raw.githubusercontent.com/IDEA-Research/DINO/main/models/dino/ops/functions/ms_deform_attn_func.py',
}


def extract(filename, selected, namespace):
    path = ROOT/'vendor'/filename
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in selected]
    if {n.name for n in nodes} != set(selected):
        raise RuntimeError('공식 소스의 정의가 예상과 다릅니다: '+filename)
    # CUDA 확장 import는 실행하지 않고 선택한 공식 함수·클래스 정의만 그대로 컴파일.
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261123)
    ns = dict(torch=torch, nn=nn, F=F, math=math, warnings=warnings, constant_=constant_, xavier_uniform_=xavier_uniform_)
    extract('dcnv3_func.py', ['_get_reference_points','_generate_dilation_grids','dcnv3_core_pytorch'],ns)
    extract('dcnv3.py', ['to_channels_first','to_channels_last','build_norm_layer','build_act_layer',
                         '_is_power_of_2','CenterFeatureScaleModule','DCNv3_pytorch'],ns)
    extract('ms_deform_attn_func.py', ['ms_deform_attn_core_pytorch'],ns)
    report = dict(state='running', machine=platform.machine(), python=platform.python_version(), torch=torch.__version__,
                  device='cpu', cuda_available=torch.cuda.is_available(), tests=[],
                  sources=[dict(file=n,url=u,sha256=hashlib.sha256((ROOT/'vendor'/n).read_bytes()).hexdigest()) for n,u in SOURCES.items()],
                  scope='공식 함수 정의를 AST로 추출해 CPU에서 작은 합성 텐서로 실행. 원본 패키지 import/전체 DINO·CB-InternImage-H/사전학습 탐지/보드 NPU/대형 메모리/원본 CUDA 출력과의 동등성은 검증하지 않음.')
    out=ROOT/'reports'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    try:
        with torch.inference_mode():
            x=torch.randn(1,8,8,32,device='cpu')
            offset=torch.zeros(1,8,8,4*9*2)
            mask=torch.full((1,8,8,4*9),1/9)
            y=ns['dcnv3_core_pytorch'](x,offset,mask,3,3,1,1,1,1,1,1,4,8,1.0)
            reference=F.avg_pool2d(x.permute(0,3,1,2),3,stride=1,padding=1,count_include_pad=True).permute(0,2,3,1)
            torch.testing.assert_close(y,reference,rtol=1e-5,atol=1e-6)
            report['tests'].append(dict(name='DCNv3 CPU 코어: offset0·균일 mask와 평균 풀링 비교',passed=True,max_abs=float((y-reference).abs().max())))
            for center in (False,True):
                layer=ns['DCNv3_pytorch'](channels=32,group=4,center_feature_scale=center).cpu().eval()
                tick=perf_counter()
                value=layer(x)
                elapsed=(perf_counter()-tick)*1000
                assert value.shape==x.shape and torch.isfinite(value).all() and value.device.type=='cpu'
                report['tests'].append(dict(name='DCNv3 CPU 모듈',center_feature_scale=center,passed=True,
                                            output_shape=list(value.shape),first_call_ms=elapsed))
            # 상수 특징의 중심점 샘플링은 가중 평균 후에도 1이어야 함.
            val=torch.ones(1,5,2,4)
            shapes=torch.tensor([[2,2],[1,1]],dtype=torch.long)
            locations=torch.full((1,3,2,2,4,2),.5)
            weights=torch.full((1,3,2,2,4),1/8)
            tick=perf_counter()
            result=ns['ms_deform_attn_core_pytorch'](val,shapes,locations,weights)
            elapsed=(perf_counter()-tick)*1000
            torch.testing.assert_close(result,torch.ones(1,3,8))
            assert result.device.type=='cpu'
            report['tests'].append(dict(name='DINO Multi-Scale Deformable Attention CPU 참조 코어',passed=True,
                                        output_shape=list(result.shape),first_call_ms=elapsed))
        report['state']='completed'
    except BaseException as error:
        report.update(state='failed',error=repr(error))
        raise
    finally:
        # macOS ru_maxrss 단위는 bytes.
        report['process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2)
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False,indent=2))
        print('저장:',out)


if __name__=='__main__':
    main()
