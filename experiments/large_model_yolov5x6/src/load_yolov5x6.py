"""공식 v7.0 소스의 필요한 클래스만 읽는 추론 전용 로더."""
import ast
import hashlib
import importlib
import pickle
from pathlib import Path
import subprocess
import sys
import types
import warnings
import torch
import torch.nn as nn

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'yolov5'
CHECKPOINT=ROOT/'models/yolov5x6_v6.2.pt'
EXPECTED='257c991b216d625427dc4d9c7c76d6c6d93cf3732797538da34bdc02f97bfef0'
REVISION='915bbf294bb74c859f0b41f1c23bc395014ea679'

def load_model():
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()!=EXPECTED:
        raise RuntimeError('공식 체크포인트 해시 불일치')
    if subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()!=REVISION:
        raise RuntimeError('공식 소스 버전 불일치')
    package=types.ModuleType('models');package.__path__=[str(REPO/'models')];sys.modules['models']=package
    modules={}
    selections={'common':{'autopad','Conv','Bottleneck','C3','SPPF','Concat'},
                'yolo':{'Detect','Segment','BaseModel','DetectionModel'}}
    for name,selected in selections.items():
        path=REPO/'models'/(name+'.py')
        tree=ast.parse(path.read_text(),filename=str(path))
        nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in selected]
        if {n.name for n in nodes}!=selected:raise RuntimeError('예상한 공식 클래스 목록과 다름')
        mod=types.ModuleType('models.'+name);mod.__file__=str(path);mod.__package__='models'
        mod.__dict__.update(torch=torch,nn=nn,warnings=warnings,
            check_version=lambda current,minimum:torch.torch_version.TorchVersion(current)>=minimum)
        if name=='yolo':mod.__dict__.update({n:getattr(modules['common'],n) for n in selections['common']})
        sys.modules[mod.__name__]=mod;setattr(package,name,mod)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),mod.__dict__)
        if name=='yolo':mod.Model=mod.DetectionModel
        modules[name]=mod
    # 체크포인트가 참조하는 확인된 클래스와 텐서 복원 함수만 허용한다.
    allowed={('__builtin__','set'):set,('builtins','set'):set}
    for name in ('Bottleneck','C3','Concat','Conv','SPPF'):allowed[('models.common',name)]=getattr(modules['common'],name)
    allowed[('models.yolo','Detect')]=modules['yolo'].Detect
    allowed[('models.yolo','Model')]=modules['yolo'].Model
    names={'collections':['OrderedDict'],'torch':['DoubleStorage','FloatStorage','HalfStorage','LongStorage'],
           'torch._utils':['_rebuild_parameter','_rebuild_tensor_v2'],
           'torch.nn.modules.activation':['SiLU'],'torch.nn.modules.batchnorm':['BatchNorm2d'],
           'torch.nn.modules.container':['ModuleList','Sequential'],'torch.nn.modules.conv':['Conv2d'],
           'torch.nn.modules.pooling':['MaxPool2d'],'torch.nn.modules.upsampling':['Upsample']}
    for module,attrs in names.items():
        for attr in attrs:allowed[(module,attr)]=getattr(importlib.import_module(module),attr)
    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self,module,name):
            if (module,name) not in allowed:raise pickle.UnpicklingError(f'허용하지 않은 클래스: {module}.{name}')
            return allowed[(module,name)]
    restricted=types.ModuleType('verified_checkpoint_pickle');restricted.Unpickler=RestrictedUnpickler
    # 표준 weights_only 로더 대신 제한된 클래스 허용 목록을 사용한다.
    checkpoint=torch.load(CHECKPOINT,map_location='cpu',pickle_module=restricted,weights_only=False)
    model=checkpoint['model'].float().eval()
    head=model.model[-1]
    if not isinstance(head,modules['yolo'].Detect) or head.nc!=80 or head.nl!=4:raise RuntimeError('YOLOv5x6 탐지 헤드 확인 실패')
    head.export=False;head.dynamic=False
    return model
