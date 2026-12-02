"""CPU 추론에서 사용하지 않는 확장 import를 격리. 호출되면 즉시 실패합니다."""
import ast
from importlib import metadata
from pathlib import Path
import sys
import types
import torch
from torch import nn

CALLED_UNAVAILABLE=[]


def prepare_cpu_imports():
    class UnavailableExtension(types.ModuleType):
        def __getattr__(self,name):
            if name.startswith('__'):raise AttributeError(name)
            def unavailable(*args,**kwargs):
                CALLED_UNAVAILABLE.append(name)
                raise RuntimeError('CPU 구현이 연결되지 않은 MMCV 확장이 호출됐습니다: '+name)
            return unavailable
    ext=UnavailableExtension('mmcv._ext')
    ext.__file__=str(Path(__file__).resolve())
    sys.modules['mmcv._ext']=ext
    # InternImage에서 필요한 timm 계층 두 개만 불러옵니다.
    # timm 0.6 전체 import의 Python3.12 dataclass 문제와 무관한 코드 실행을 피합니다.
    dist=metadata.distribution('timm')
    path=Path(dist.locate_file('timm/models/layers/drop.py'))
    tree=ast.parse(path.read_text())
    selected=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('drop_path','DropPath')]
    if {n.name for n in selected}!={'drop_path','DropPath'}:raise RuntimeError('timm DropPath 정의 확인 필요')
    ns=dict(torch=torch,nn=nn)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),ns)
    layers=types.ModuleType('timm.models.layers');layers.DropPath=ns['DropPath'];layers.trunc_normal_=nn.init.trunc_normal_
    timm=types.ModuleType('timm');timm.__path__=[]
    models=types.ModuleType('timm.models');models.__path__=[]
    timm.models=models;models.layers=layers
    sys.modules.update({'timm':timm,'timm.models':models,'timm.models.layers':layers})
