"""전체 모델의 원본 출력과 외부 sigmoid/좌표 복원, ONNX 일치를 확인한다."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import types
import numpy as np
import torch
import onnxruntime as ort
from load_yolov5x6 import load_model,ROOT,EXPECTED,REVISION

torch.set_num_threads(4)
model=load_model();head=model.model[-1]
folder=ROOT/'runs'/('export_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True)
x=torch.from_numpy(np.random.default_rng(20261112).random((1,3,640,640),dtype=np.float32))
with torch.inference_mode():reference=model(x)[0].numpy()
if reference.shape!=(1,25500,85):raise RuntimeError(f'원본 출력 크기 확인 필요: {reference.shape}')
anchors=(head.anchors*head.stride.view(-1,1,1)).detach().cpu().numpy()
strides=head.stride.detach().cpu().numpy()
# 마지막 Detect의 4개 conv 결과를 그대로 출력하고, sigmoid와 좌표 해석은 CPU로 분리한다.
def raw_forward(self,features):return tuple(conv(f) for conv,f in zip(self.m,features))
head.forward=types.MethodType(raw_forward,head)
with torch.inference_mode():raw=tuple(v.numpy() for v in model(x))
if len(raw)!=4 or [tuple(v.shape) for v in raw]!=[(1,255,80,80),(1,255,40,40),(1,255,20,20),(1,255,10,10)]:
    raise RuntimeError('4개 탐지 출력 형상 불일치')
def decode(raw):
    decoded=[]
    for i,z in enumerate(raw):
        b,_,h,w=z.shape;z=z.reshape(b,3,85,h,w).transpose(0,1,3,4,2).astype(np.float64)
        prob=np.empty_like(z);positive=z>=0;prob[positive]=1/(1+np.exp(-z[positive]));e=np.exp(z[~positive]);prob[~positive]=e/(1+e)
        y,xx=np.meshgrid(np.arange(h),np.arange(w),indexing='ij')
        grid=np.stack((xx,y),-1)[None,None]-.5
        prob[...,:2]=(prob[...,:2]*2+grid)*strides[i]
        prob[...,2:4]=(prob[...,2:4]*2)**2*anchors[i].reshape(1,3,1,1,2)
        decoded.append(prob.reshape(b,-1,85))
    return np.concatenate(decoded,axis=1)
reconstructed=decode(raw)
np.testing.assert_allclose(reconstructed,reference,rtol=1e-5,atol=1e-3)
print('공식 원본 출력과 CPU sigmoid·좌표 복원 비교 통과',flush=True)
path=ROOT/'models/yolov5x6_logits.onnx'
print('ONNX 파일 내보내기 중...',flush=True)
torch.onnx.export(model,x,str(path),opset_version=12,input_names=['images'],output_names=['p3_logits','p4_logits','p5_logits','p6_logits'],do_constant_folding=True)
options=ort.SessionOptions();options.intra_op_num_threads=4
print('ONNX Runtime CPU 출력 비교 중...',flush=True)
session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
outputs=session.run(None,{'images':x.numpy()});checks=[]
if len(outputs)!=4:raise RuntimeError('ONNX 출력 개수 불일치')
for actual,expected in zip(outputs,raw):
    np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=1e-3)
    checks.append(dict(shape=list(actual.shape),max_abs=float(np.abs(actual-expected).max())))
report=dict(checkpoint_sha256=EXPECTED,source_revision=REVISION,onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            outputs=checks,decode_max_abs=float(np.abs(reconstructed-reference).max()),
            note='전체 모델 ONNX 비교. NPU 실행·실제 사진·mAP는 아직 미검증. 합성 RGB 입력 0..1.')
(ROOT/'configs/detect_head.json').write_text(json.dumps(dict(anchors_pixels=anchors.tolist(),strides=strides.tolist(),nc=80),indent=2))
np.save(folder/'input_rgb_nchw.npy',x.numpy());np.save(folder/'reference_decoded.npy',reference)
np.savez(folder/'reference_logits.npz',**{f'p{i+3}':v for i,v in enumerate(raw)})
(folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
print('전체 YOLOv5x6 ONNX 내보내기 검증 완료',flush=True);print('저장:',folder,flush=True)
