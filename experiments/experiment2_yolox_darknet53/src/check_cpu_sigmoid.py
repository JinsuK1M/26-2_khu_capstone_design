"""Separate RKNN logits candidate; preserve old artifacts; CPU sigmoid check."""
from pathlib import Path
from time import perf_counter
from datetime import datetime
import hashlib
import json
import cv2
import numpy as np
import torch
import onnxruntime as ort
from load_full_yolox import model as original
from load_full_yolox_logits import model as logits_model, root
from rknn.api import RKNN
from rknnlite.api import RKNNLite

image_path=Path.home()/'yolox_project/rknn_model_zoo/examples/yolox/model/bus.jpg'
image=cv2.imread(str(image_path))
if image is None:raise FileNotFoundError(image_path)
h,w=image.shape[:2];ratio=min(640/h,640/w)
r=cv2.resize(image,(int(w*ratio),int(h*ratio)),interpolation=cv2.INTER_LINEAR)
canvas=np.full((640,640,3),114,np.uint8);canvas[:r.shape[0],:r.shape[1]]=r
x=torch.from_numpy(canvas.transpose(2,0,1)[None].copy()).float()
folder=root/'runs'/('cpu_sigmoid_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
folder.mkdir(parents=True,exist_ok=False)
onnx_path=root/'models/yolox_darknet53_logits.onnx'
rknn_path=root/'models/yolox_darknet53_logits_fp.rknn'

def sigmoid_output(a):
    a=a.astype(np.float32).copy()
    z=a[...,4:];prob=np.empty_like(z);pos=z>=0
    prob[pos]=1/(1+np.exp(-z[pos]))
    e=np.exp(z[~pos]);prob[~pos]=e/(1+e)
    a[...,4:]=prob
    return a

def metrics(a,b):
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel()
    return dict(max_abs=float(np.abs(a-b).max()),mean_abs=float(np.abs(a-b).mean()),
                relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12)))
with torch.inference_mode():
    ref=original(x).numpy();logits=logits_model(x).numpy()
np.testing.assert_allclose(sigmoid_output(logits),ref,rtol=1e-6,atol=1e-7)
print('Original PyTorch vs logits + CPU sigmoid PASSED',flush=True)
torch.onnx.export(logits_model,x,str(onnx_path),input_names=['images'],output_names=['logits'],opset_version=12,do_constant_folding=True)
opt=ort.SessionOptions();opt.intra_op_num_threads=4
sess=ort.InferenceSession(str(onnx_path),opt,providers=['CPUExecutionProvider'])
ort_logits=sess.run(None,{'images':x.numpy()})[0]
np.testing.assert_allclose(ort_logits,logits,rtol=1e-3,atol=1e-3)
del sess
compiler=RKNN(verbose=False)
try:
    compiler.config(target_platform='rk3588',mean_values=[[0,0,0]],std_values=[[1,1,1]])
    for name,op in [('load',lambda:compiler.load_onnx(model=str(onnx_path))),('build',lambda:compiler.build(do_quantization=False)),('export',lambda:compiler.export_rknn(str(rknn_path)))]:
        code=op()
        if code!=0:raise RuntimeError(f'{name}: {code}')
        print(name,'OK',flush=True)
finally:compiler.release()
npu=RKNNLite()
try:
    if npu.load_rknn(str(rknn_path))!=0:raise RuntimeError('NPU load failed')
    if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('NPU init failed')
    outputs=npu.inference(inputs=[canvas[None]],data_format=['nhwc'])
    if outputs is None or len(outputs)!=1:raise RuntimeError('NPU inference failed')
    raw=outputs[0]
finally:npu.release()
if raw.shape!=(1,8400,85) or not np.isfinite(raw).all():raise RuntimeError('invalid output')
a=sigmoid_output(raw)
np.save(folder/'pytorch_raw.npy',ref);np.save(folder/'npu_logits.npy',raw);np.save(folder/'npu_cpu_sigmoid.npy',a)
report={'image_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest(),
        'rknn_sha256':hashlib.sha256(rknn_path.read_bytes()).hexdigest(),
        'original_vs_cpu_sigmoid':metrics(sigmoid_output(logits),ref),
        'npu_objectness_error':metrics(a[...,4],ref[...,4]),
        'npu_class_error':metrics(a[...,5:],ref[...,5:]),
        'note':'One real image, no mAP or timing validation. Box decode/NMS not included.'}
for name,p in [('pytorch',ref),('npu_cpu_sigmoid',a)]:
    obj=p[...,4];score=obj*p[...,5:].max(-1)
    report[name]={'obj_min':float(obj.min()),'obj_median':float(np.median(obj)),'obj_max':float(obj.max()),
                  'candidates_0001':int((score>=.001).sum()),'candidates_025':int((score>=.25).sum())}
(folder/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True);print('Saved:',folder,flush=True)
