"""실제 사진에서 YOLOv5n 보드 단독 탐지 검증."""
import argparse
from datetime import datetime
import hashlib
import json
from time import perf_counter
import cv2
import numpy as np
import torch
from rknnlite.api import RKNNLite
from load_yolov5n import load_model,ROOT
from yolov5_postprocess import decode_logits,postprocess

parser=argparse.ArgumentParser(description='실제 사진의 PyTorch/NPU 탐지 비교')
parser.add_argument('--image',default=str(ROOT.parent.parent/'rknn_model_zoo/examples/yolox/model/bus.jpg'))
a=parser.parse_args()
image=cv2.imread(a.image)
if image is None:raise FileNotFoundError(a.image)
model_path=ROOT/'models/yolov5n_logits_fp.rknn'
sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
if sha!='8fab35f36085a054303cc8c1a1a6a7067426fbe4c52ccd377a622ac128970fab':raise ValueError('RKNN 해시 불일치')
meta=json.loads((ROOT/'configs/detect_head.json').read_text())
anchors=meta['anchors_pixels'];strides=meta['strides']
h,w=image.shape[:2];ratio=min(640/h,640/w)
# 고정 640 입력: 중앙 패딩, RGB 변환. /255는 RKNN에서 수행.
rw,rh=round(w*ratio),round(h*ratio);dw=(640-rw)/2;dh=(640-rh)/2
left,right=round(dw-.1),round(dw+.1);top,bottom=round(dh-.1),round(dh+.1)
canvas=cv2.copyMakeBorder(cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR),top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
rgb=np.ascontiguousarray(canvas[:,:,::-1]);inputs=rgb[None]
model=load_model();torch.set_num_threads(4)
with torch.inference_mode():
    reference=model(torch.from_numpy(rgb.transpose(2,0,1)[None].copy()).float()/255)[0].numpy()
reference_dets=postprocess(reference,ratio,(dw,dh))
npu=RKNNLite()
try:
    if npu.load_rknn(str(model_path))!=0:raise RuntimeError('모델 로딩 실패')
    if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('NPU 초기화 실패')
    outputs=npu.inference(inputs=[inputs],data_format=['nhwc'])
    if outputs is None:raise RuntimeError('NPU 추론 실패')
finally:npu.release()
actual=decode_logits(outputs,anchors,strides);dets=postprocess(actual,ratio,(dw,dh))
report={'image':a.image,'image_sha256':hashlib.sha256(open(a.image,'rb').read()).hexdigest(),
    'rknn_sha256':sha,'conf':.25,'nms':.45,'outputs':[list(x.shape) for x in outputs],
    'pytorch_detections':reference_dets,'npu_detections':dets,
    'decoded_max_abs':float(np.abs(actual-reference).max()),
    'objectness_mean_abs':float(np.abs(actual[...,4]-reference[...,4]).mean()),
    'note':'실제 사진 한 장 검증. NPU 전체 모델 + CPU sigmoid/좌표/NMS. mAP·속도 측정 아님.'}
out=ROOT/'runs'/('real_image_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
for name,ds in [('pytorch',reference_dets),('npu',dets)]:
    view=image.copy()
    for d in ds:
        b=np.rint(d['box']).astype(int);cv2.rectangle(view,tuple(b[:2]),tuple(b[2:]),(0,255,0),2)
        label={0:'person',5:'bus'}.get(d['class_id'],f"class{d['class_id']}")
        cv2.putText(view,f"{label} {d['score']:.3f}",(int(b[0]),max(15,int(b[1])-5)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
    if not cv2.imwrite(str(out/(name+'_boxes.jpg')),view):raise RuntimeError('그림 저장 실패')
np.save(out/'pytorch_decoded.npy',reference);np.save(out/'npu_decoded.npy',actual)
(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True);print('저장:',out,flush=True)
