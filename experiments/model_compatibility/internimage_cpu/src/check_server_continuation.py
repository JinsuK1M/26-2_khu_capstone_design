"""실제 보드 Stem 출력을 H 구성 첫 DCNv3 블록에 입력. 사전학습 탐지 검증 아님."""
import argparse
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import test_backbone_cpu as helper
from test_cpu_ops import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample',type=Path,required=True)
    args=parser.parse_args()
    sample=args.sample.expanduser().resolve()
    metadata=json.loads((sample/'metadata.json').read_text())
    if metadata['source_sha256']!='fecc0905f9dcb568d1276b16c8735e4ebff21d3e5e25dd1ba4ae16ca4f5ec10f':
        raise RuntimeError('보드 소스 해시 불일치')
    inputs={name:np.load(sample/f'stem_{name}.npy',allow_pickle=False) for name in ('cpu','npu')}
    for value in inputs.values():
        if value.shape!=(1,160,160,320) or value.dtype!=np.float32 or not np.isfinite(value).all():
            raise RuntimeError('Stem 전송 특징 크기·값 오류')
    tree=ast.parse(Path(helper.__file__).read_text())
    main_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    setup=[]
    for node in main_node.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='out' for t in node.targets):break
        setup.append(node)
    namespace=dict(helper.__dict__)
    exec(compile(ast.Module(body=setup,type_ignores=[]),helper.__file__,'exec'),namespace)
    ns=namespace['ns']
    torch.manual_seed(20261123)
    block=ns['InternImageLayer'](core_op=ns['dcnv3'].DCNv3,channels=320,groups=10,
                                mlp_ratio=4.,drop=0.,drop_path=0.,act_layer='GELU',norm_layer='LN',
                                post_norm=False,layer_scale=None,offset_scale=1.,with_cp=False,
                                dw_kernel_size=5,res_post_norm=True,center_feature_scale=True,use_dcn_v4_op=False)
    block.eval()
    outputs={};times={}
    with torch.inference_mode():
        for name,value in inputs.items():
            print('맥북 CPU 첫 H 블록 실행:',name,flush=True)
            start=perf_counter();outputs[name]=block(torch.from_numpy(value)).numpy();times[name]=(perf_counter()-start)*1000
            if not np.isfinite(outputs[name]).all():raise RuntimeError('서버 출력 비유한 값')
    delta=outputs['npu'].astype(np.float64)-outputs['cpu']
    report=dict(state='completed',stage='보드 Stem → 맥북 첫 H 블록 연결',input_shape=list(inputs['npu'].shape),
                output_shape=list(outputs['npu'].shape),block_parameters=sum(p.numel() for p in block.parameters()),
                first_calls_ms=times,relative_l2_after_block=float(np.linalg.norm(delta)/max(np.linalg.norm(outputs['cpu']),1e-12)),
                scope='실제 보드에서 저장한 Stem 출력의 파일 전송·CPU 블록 입력 검증. 공식 H 구성 첫 블록만 실행. 임의 가중치, 전체 백본·탐지·FCM·메모리 한계·실시간 네트워크 검증 아님.',
                sample_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sample.glob('*.npy')})
    out=ROOT/'reports'/('continuation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2));print('저장:',out)


if __name__=='__main__':main()
