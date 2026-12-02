"""Real-image CPU/NPU smoke comparison; class-aware NumPy NMS; not mAP."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import torch
from rknnlite.api import RKNNLite
from load_full_yolox import model, root

parser=argparse.ArgumentParser()
parser.add_argument('--image',type=Path)
args=parser.parse_args()
image_path=args.image or Path.home()/'yolox_project/rknn_model_zoo/examples/yolox/model/bus.jpg'
image=cv2.imread(str(image_path))
if image is None:raise FileNotFoundError(image_path)
h,w=image.shape[:2];ratio=min(640/h,640/w)
canvas=np.full((640,640,3),114,np.uint8)
r=cv2.resize(image,(int(w*ratio),int(h*ratio)),interpolation=cv2.INTER_LINEAR)
canvas[:r.shape[0],:r.shape[1]]=r
out=root/'runs'/('real_image_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
out.mkdir(parents=True,exist_ok=False)
with torch.inference_mode():
    ref=model(torch.from_numpy(canvas.transpose(2,0,1)[None].copy()).float()).numpy()
npu=RKNNLite()
try:
    if npu.load_rknn(str(root/'models/yolox_darknet53_full_fp.rknn'))!=0:raise RuntimeError('load failed')
    if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('init failed')
    outputs=npu.inference(inputs=[canvas[None]],data_format=['nhwc'])
    if outputs is None or len(outputs)!=1:raise RuntimeError('inference failed')
    actual=outputs[0]
finally:npu.release()
if actual.shape!=ref.shape or not np.isfinite(actual).all():raise RuntimeError('invalid NPU output')

def decode(raw):
    p=raw[0].astype(np.float64).copy();grids=[];strides=[]
    for stride in (8,16,32):
        y,x=np.meshgrid(np.arange(640//stride),np.arange(640//stride),indexing='ij')
        grids.append(np.stack([x,y],-1).reshape(-1,2));strides.append(np.full((x.size,1),stride))
    p[:,:2]=(p[:,:2]+np.concatenate(grids))*np.concatenate(strides)
    p[:,2:4]=np.exp(p[:,2:4])*np.concatenate(strides)
    cls=p[:,5:].argmax(1);score=p[:,4]*p[:,5:].max(1);keep=score>=.25
    p=p[keep];cls=cls[keep];score=score[keep]
    boxes=np.concatenate([p[:,:2]-p[:,2:4]/2,p[:,:2]+p[:,2:4]/2],1)/ratio
    result=[]
    for c in np.unique(cls):
        ids=np.flatnonzero(cls==c);ids=ids[np.argsort(-score[ids],kind='stable')]
        while len(ids):
            i=ids[0];result.append(dict(class_id=int(c),score=float(score[i]),box=boxes[i].tolist()))
            ids=ids[1:]
            if not len(ids):break
            lo=np.maximum(boxes[i,:2],boxes[ids,:2]);hi=np.minimum(boxes[i,2:],boxes[ids,2:])
            inter=np.maximum(hi-lo,0).prod(1)
            area=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1)
            iou=inter/np.maximum(area[i]+area[ids]-inter,1e-12);ids=ids[iou<=.45]
    return sorted(result,key=lambda x:-x['score'])
report={'image':str(image_path),'image_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest(),
        'conf':.25,'nms':.45,'note':'One real image, not mAP or speed benchmark.'}
for name,p in [('pytorch',ref),('npu',actual)]:
    dets=decode(p);np.save(out/(name+'_raw.npy'),p)
    report[name]={'objectness_min':float(p[...,4].min()),'objectness_median':float(np.median(p[...,4])),
                  'objectness_max':float(p[...,4].max()),'detections':dets,'count':len(dets)}
    view=image.copy()
    for det in dets:
        b=np.rint(det['box']).astype(int);cv2.rectangle(view,tuple(b[:2]),tuple(b[2:]),(0,255,0),2)
        cv2.putText(view,f"class{det['class_id']} {det['score']:.3f}",(b[0],max(b[1]-5,15)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
    cv2.imwrite(str(out/(name+'_boxes.jpg')),view)
report['objectness_mae']=float(np.abs(actual[...,4]-ref[...,4]).mean())
(out/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True);print('Saved:',out,flush=True)
