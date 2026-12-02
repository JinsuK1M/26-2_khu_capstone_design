"""공식 CB 백본·MMCV Attention의 CPU 어댑터 연결 점검. 축소 구성·임의 가중치."""
import ast
from collections import OrderedDict
from datetime import datetime
import hashlib
import json
import logging
import math
from pathlib import Path
import resource
from types import SimpleNamespace
import warnings
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from test_cpu_ops import extract, ROOT


class EvalDropPath(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, x):
        if self.training:
            raise RuntimeError('추론 전용 어댑터입니다.')
        return x


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg=init_cfg


def constant_init(module, val=0., bias=0.):
    if getattr(module, 'weight', None) is not None:
        nn.init.constant_(module.weight, val)
    if getattr(module, 'bias', None) is not None:
        nn.init.constant_(module.bias, bias)


def xavier_init(module, gain=1., bias=0., distribution='normal'):
    initializer=nn.init.xavier_uniform_ if distribution=='uniform' else nn.init.xavier_normal_
    initializer(module.weight,gain=gain)
    if getattr(module,'bias',None) is not None:
        nn.init.constant_(module.bias,bias)


def load_definitions(filename, ns):
    path=ROOT/'vendor'/filename
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
    # 레지스트리·deprecated 인자 장식자만 생략. 메서드 계산 본문은 변경하지 않음.
    for node in ast.walk(ast.Module(body=nodes,type_ignores=[])):
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)):
            node.decorator_list=[d for d in node.decorator_list
                                 if not isinstance(d,ast.Call) or not (
                                     isinstance(d.func,ast.Attribute) and d.func.attr=='register_module' or
                                     isinstance(d.func,ast.Name) and d.func.id=='deprecated_api_warning')]
    ast.fix_missing_locations(tree)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)


def main():
    torch.manual_seed(20261123)
    torch.set_num_threads(4)
    ns=dict(torch=torch,nn=nn,F=F,math=math,warnings=warnings,
            constant_=nn.init.constant_,xavier_uniform_=nn.init.xavier_uniform_)
    extract('dcnv3_func.py',['_get_reference_points','_generate_dilation_grids','dcnv3_core_pytorch'],ns)
    extract('dcnv3.py',['to_channels_first','to_channels_last','build_norm_layer','build_act_layer',
                       '_is_power_of_2','CenterFeatureScaleModule','DCNv3_pytorch'],ns)
    original_cpu=ns['DCNv3_pytorch']
    class DCNv3CPU(original_cpu):
        def __init__(self,*args,use_dcn_v4_op=False,**kwargs):
            if use_dcn_v4_op:
                raise RuntimeError('DCNv4 경로는 이번 테스트 대상이 아닙니다.')
            super().__init__(*args,**kwargs)
    ns.update(OrderedDict=OrderedDict,constant_init=constant_init,
              trunc_normal_=nn.init.trunc_normal_,DropPath=EvalDropPath,
              get_root_logger=lambda:logging.getLogger('compatibility'),
              dcnv3=SimpleNamespace(DCNv3=DCNv3CPU),BaseModule=BaseModule,_BatchNorm=_BatchNorm)
    load_definitions('intern_image.py',ns)
    load_definitions('cbnet.py',ns)
    out=ROOT/'reports'/('backbone_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    report=dict(state='running',device='cpu',tests=[],
                scope='공식 클래스 계산 본문 + 명시적 CPU 어댑터. 축소 CB 구성과 임의 가중치 사용. 대형 모델·전체 탐지·NPU·정확도 검증 아님.',
                adaptations=['DCNv3를 공식 DCNv3_pytorch로 대체','MMCV 등록·외부 import를 격리하고 초기화 헬퍼 제공',
                             'DropPath는 eval에서만 Identity','축소: channels32, depths[1,1,2,1], groups[1,2,4,8]',
                             'use_dcn_v4_op=False 인자만 CPU 구현 어댑터에서 제거'])
    try:
        with torch.inference_mode():
            model=ns['CBInternImage'](channels=32,depths=[1,1,2,1],groups=[1,2,4,8],
                                     out_indices=[(0,1,2,3),(1,2,3)],core_op='DCNv3',
                                     drop_path_rate=0.,norm_layer='LN',dw_kernel_size=5,
                                     res_post_norm=True,level2_post_norm=True,
                                     level2_post_norm_block_ids=[0,1],center_feature_scale=True,with_cp=False)
            model.eval()
            tick=perf_counter()
            features=model(torch.randn(1,3,64,64))
            elapsed=(perf_counter()-tick)*1000
            shapes=[[list(t.shape) for t in branch] for branch in features]
            expected=[[[1,64,8,8],[1,128,4,4],[1,256,2,2]]]*2
            assert shapes==expected,shapes
            assert all(torch.isfinite(t).all() and t.device.type=='cpu' for branch in features for t in branch)
            report['tests'].append(dict(name='축소 CBInternImage 이중 백본 CPU 실행',passed=True,
                                        shapes=shapes,parameters=sum(p.numel() for p in model.parameters()),first_call_ms=elapsed))
            # 실제 설정의 Attention 구현인 MMCV 1.5.0 클래스를 격리해 CPU 분기 실행.
            attention_ns=dict(torch=torch,nn=nn,F=F,math=math,warnings=warnings,BaseModule=BaseModule,
                              constant_init=constant_init,xavier_init=xavier_init,
                              Function=torch.autograd.Function,once_differentiable=torch.autograd.function.once_differentiable)
            load_definitions('mmcv_ms_deform_attn.py',attention_ns)
            attention=attention_ns['MultiScaleDeformableAttention'](embed_dims=256,num_heads=8,num_levels=4,batch_first=True,dropout=0.).eval()
            spatial=torch.tensor([[8,8],[4,4],[2,2],[1,1]],dtype=torch.long)
            starts=torch.tensor([0,64,80,84],dtype=torch.long)
            result=attention(torch.randn(1,7,256),value=torch.randn(1,85,256),
                             reference_points=torch.rand(1,7,4,2),spatial_shapes=spatial,level_start_index=starts)
            assert result.shape==(1,7,256) and torch.isfinite(result).all() and result.device.type=='cpu'
            report['tests'].append(dict(name='MMCV 1.5.0 MultiScaleDeformableAttention 전체 모듈 CPU 분기',passed=True,shape=list(result.shape)))
        report['state']='completed'
    except BaseException as error:
        report.update(state='failed',error=repr(error))
        raise
    finally:
        report['process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        report['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'vendor').glob('*.py')}
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False,indent=2))
        print('저장:',out)


if __name__=='__main__':
    main()
