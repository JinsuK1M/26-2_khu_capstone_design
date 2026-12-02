"""공식 CBInternImage-H 백본을 meta device에 구성해 파라미터 크기만 계산합니다."""
import ast
from datetime import datetime
import json
from pathlib import Path
import torch
from test_cpu_ops import ROOT
import test_backbone_cpu as helper


def main():
    # 작은 구성 CPU 테스트와 동일한 공식 정의·어댑터 로딩 부분만 재사용합니다.
    tree=ast.parse(Path(helper.__file__).read_text())
    main_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    setup=[]
    for node in main_node.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='out' for t in node.targets):
            break
        setup.append(node)
    ns=dict(helper.__dict__)
    exec(compile(ast.Module(body=setup,type_ignores=[]),helper.__file__,'exec'),ns)
    definitions=ns['ns']
    # drop-path 비율 생성은 Python 상수 계산이므로 CPU에서 수행합니다.
    class TorchProxy:
        def __getattr__(self,name):
            return getattr(torch,name)
        def linspace(self,*args,**kwargs):
            kwargs['device']='cpu'
            return torch.linspace(*args,**kwargs)
    definitions['torch']=TorchProxy()
    cfg_tree=ast.parse((ROOT/'vendor/cb_h_config.py').read_text())
    model_expr=next(n.value for n in cfg_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='model' for t in n.targets))
    configuration=eval(compile(ast.Expression(model_expr),'official_configuration','eval'),{'dict':dict})
    backbone_config=dict(configuration['backbone'])
    backbone_config.pop('type')
    with torch.device('meta'):
        backbone=definitions['CBInternImage'](**backbone_config)
    assert all(p.device.type=='meta' for p in backbone.parameters())
    parameters=sum(p.numel() for p in backbone.parameters())
    stem=sum(p.numel() for p in backbone.cb_modules[0].patch_embed.parameters())
    gib=1024**3
    report=dict(state='completed',scope='공식 H 백본 설정의 파라미터 수만 계산. 가중치·활성값을 실제 할당하지 않음. DINO 탐지부 제외. 전체 모델 실행·OOM·서버 추론 검증 아님.',
                backbone_parameters=parameters,fp32_weight_gib=parameters*4/gib,fp16_weight_gib=parameters*2/gib,
                edge_stem_parameters=stem,remaining_backbone_parameters=parameters-stem,
                remaining_backbone_fp32_gib=(parameters-stem)*4/gib,
                stem_fraction_percent=100*stem/parameters,
                board_physical_gib=8114716*1024/gib,
                note='Stem만 Edge로 옮겨도 서버는 거의 전체 백본을 보유합니다. FP16·스왑·다른 로딩 방식에 따라 실행 가능성은 달라집니다.')
    out=ROOT/'reports'/('h_meta_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2));print('저장:',out)


if __name__=='__main__':main()
