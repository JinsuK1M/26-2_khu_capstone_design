"""Single-image board-only detector validation and repeated-buffer latency."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch
from rknnlite.api import RKNNLite
from load_full_yolox import model as reference_model,root
from yolox_postprocess import sigmoid_predictions,postprocess,match_detections

p=argparse.ArgumentParser()
p.add_argument('--image',type=Path,default=Path.home()/'yolox_project/rknn_model_zoo/examples/yolox/model/bus.jpg')
p.add_argument('--repeat',type=int,default=30)
p.add_argument('--warmup',type=int,default=5)
a=p.parse_args()
if a.repeat<2 or a.warmup<0:raise ValueError('Invalid repeat/warmup')
image=cv2.imread(str(a.image))
if image is None:raise FileNotFoundError(a.image)
folder=root/'runs'/('full_detector_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
folder.mkdir(parents=True,exist_ok=False)
model_path=root/'models/yolox_darknet53_logits_fp.rknn'
expected='7d52901298cd9a0f52e6d8abdf9de74fec2214701129ea7c530e8007d979a7c8'
sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
if sha!=expected:raise RuntimeError(f'Unexpected RKNN hash: {sha}')
h,w=image.shape[:2];ratio=min(640/h,640/w)
def preprocess():
    resized=cv2.resize(image,(int(w*ratio),int(h*ratio)),interpolation=cv2.INTER_LINEAR)
    canvas=np.full((640,640,3),114,np.uint8)
    canvas[:resized.shape[0],:resized.shape[1]]=resized
    return np.ascontiguousarray(canvas[None])
# Reference computation and model loading are outside the timed board path.
canvas=preprocess()
with torch.inference_mode():
    ref=reference_model(torch.from_numpy(canvas.transpose(0,3,1,2).copy()).float()).numpy()
reference_dets=postprocess(ref,ratio)
npu=RKNNLite()
try:
    if npu.load_rknn(str(model_path))!=0:raise RuntimeError('RKNN load failed')
    if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('RKNN init failed')
    def frame():
        t0=perf_counter();inputs=preprocess();t1=perf_counter()
        outputs=npu.inference(inputs=[inputs],data_format=['nhwc']);t2=perf_counter()
        if outputs is None or len(outputs)!=1:raise RuntimeError('NPU inference failed')
        probabilities=sigmoid_predictions(outputs[0]);t3=perf_counter()
        dets=postprocess(probabilities,ratio);t4=perf_counter()
        return dets,probabilities,dict(preprocess_ms=(t1-t0)*1000,npu_api_ms=(t2-t1)*1000,
            cpu_sigmoid_and_validation_ms=(t3-t2)*1000,decode_nms_ms=(t4-t3)*1000,
            total_ms=(t4-t0)*1000)
    for _ in range(a.warmup):frame()
    timings=[]
    for i in range(a.repeat):
        dets,probabilities,t=frame();timings.append(t)
        if i==0 or (i+1)%10==0:print(f'{i+1}/{a.repeat}: {t["total_ms"]:.1f} ms, {len(dets)} detections',flush=True)
finally:npu.release()
summary={k:{'mean':float(np.mean([t[k] for t in timings])),
            'median':float(np.median([t[k] for t in timings])),
            'p95':float(np.percentile([t[k] for t in timings],95))} for k in timings[0]}
report={'image':str(a.image),'image_sha256':hashlib.sha256(a.image.read_bytes()).hexdigest(),
        'rknn_sha256':sha,'npu_core':'NPU_CORE_0','warmup':a.warmup,'repeat':a.repeat,
        'conf':.25,'nms':.45,'timing_ms':summary,
        'serial_processing_fps':1000/summary['total_ms']['mean'],
        'pytorch_detections':reference_dets,'npu_detections':dets,
        'matching':match_detections(dets,reference_dets),
        'boundary':'Loaded BGR image -> preprocess -> NPU -> CPU sigmoid -> grid decode / NMS -> result list. Excludes file read, camera capture, init, drawing, logging and saving.',
        'note':'One repeated image. Not camera FPS or COCO mAP. Matching compares PyTorch predictions, not ground truth.'}
for name,ds in [('pytorch',reference_dets),('npu',dets)]:
    view=image.copy()
    for det in ds:
        b=np.rint(det['box']).astype(int);cv2.rectangle(view,tuple(b[:2]),tuple(b[2:]),(0,255,0),2)
        label={0:'person',5:'bus'}.get(det['class_id'],f'class{det["class_id"]}')
        cv2.putText(view,f'{label} {det["score"]:.3f}',(int(b[0]),max(int(b[1])-5,15)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
    if not cv2.imwrite(str(folder/(name+'_boxes.jpg')),view):raise RuntimeError('Image save failed')
np.save(folder/'npu_predictions.npy',probabilities)
(folder/'timings.json').write_text(json.dumps(timings,indent=2))
(folder/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True);print('Saved:',folder,flush=True)
