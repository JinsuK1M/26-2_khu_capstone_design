"""Same 60-frame replay as experiment 1, whole detector on board, no server."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter
import cv2
import numpy as np
from rknnlite.api import RKNNLite
from yolox_postprocess import sigmoid_predictions,postprocess

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_MANIFEST='ce628414b3f35a35dfaf193a98d07cc207353d67a6b7e28a45aca49568b889a9'
EXPECTED_MODEL='7d52901298cd9a0f52e6d8abdf9de74fec2214701129ea7c530e8007d979a7c8'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(p)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--warmup',type=int,default=5)
    args=parser.parse_args()
    if args.warmup<0:parser.error('warmup must be nonnegative')
    inputs=args.inputs.expanduser().resolve();manifest=inputs/'manifest.json'
    if sha(manifest)!=EXPECTED_MANIFEST:raise ValueError('Not the experiment-1 60-image manifest')
    meta=json.loads(manifest.read_text());frames=meta['frames']
    if meta['state']!='completed' or len(frames)!=60 or len({f['frame_id'] for f in frames})!=60:
        raise ValueError('Expected completed 60 unique frames')
    # Verify every source before measurement; preserve manifest order.
    for f in frames:
        path=(inputs/f['file']).resolve()
        if not path.is_relative_to(inputs) or sha(path)!=f['sha256']:raise ValueError(f'Input hash/path mismatch: {path}')
    model=ROOT/'models/yolox_darknet53_logits_fp.rknn'
    if sha(model)!=EXPECTED_MODEL:raise ValueError('Model hash mismatch')
    out=ROOT/'runs'/('replay60_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(manifest,out/'input_manifest.json')
    report=dict(state='running',mode='yolox_darknet53_board_cpu_sigmoid',expected_frames=60,completed_frames=0,
        manifest_sha256=EXPECTED_MANIFEST,rknn_sha256=EXPECTED_MODEL,conf=.25,nms=.45,warmup=args.warmup,
        npu_core='NPU_CORE_0',preprocessing='BGR uint8 0..255, top-left pad114, INTER_LINEAR ratio resize to640',
        boundary='Loaded BGR buffer -> preprocess -> whole-model NPU -> CPU sigmoid/validation -> grid decode/class-aware NMS -> result list.',
        note='Excludes file read, camera capture, model init, warmup, drawing, logging and result saving from per-frame timing. Replay-wall FPS includes loop I/O. No network, FCM, sensor E2E or mAP. One pass of 60 frames.')
    write(out/'report.json',report);print('Output:',out,flush=True)
    rows=[];warmups=[];npu=RKNNLite();wall_seconds=None
    def load(f):
        image=cv2.imread(str(inputs/f['file']))
        if image is None or image.shape[:2]!=(960,1280):raise ValueError('Expected 1280x960 source frame')
        return image
    def process(image):
        t0=perf_counter();h,w=image.shape[:2];ratio=min(640/h,640/w)
        resized=cv2.resize(image,(int(w*ratio),int(h*ratio)),interpolation=cv2.INTER_LINEAR)
        canvas=np.full((640,640,3),114,np.uint8);canvas[:resized.shape[0],:resized.shape[1]]=resized
        tensor=canvas[None];t1=perf_counter()
        raw=npu.inference(inputs=[tensor],data_format=['nhwc']);t2=perf_counter()
        if raw is None or len(raw)!=1:raise RuntimeError('NPU inference failed')
        probs=sigmoid_predictions(raw[0]);t3=perf_counter()
        dets=postprocess(probs,ratio,conf=.25,nms=.45);t4=perf_counter()
        return dets,dict(preprocess_ms=(t1-t0)*1000,npu_api_ms=(t2-t1)*1000,
            cpu_sigmoid_and_validation_ms=(t3-t2)*1000,decode_nms_ms=(t4-t3)*1000,total_ms=(t4-t0)*1000)
    try:
        if npu.load_rknn(str(model))!=0:raise RuntimeError('RKNN load failed')
        if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('RKNN init failed')
        first=load(frames[0])
        for _ in range(args.warmup):
            _,t=process(first);warmups.append(t)
        wall_start=perf_counter()
        with (out/'frames.csv').open('w',newline='') as cf,(out/'detections.jsonl').open('w') as df:
            writer=None
            for i,f in enumerate(frames):
                tick=perf_counter();image=load(f);file_ms=(perf_counter()-tick)*1000
                dets,t=process(image)
                row=dict(frame_id=f['frame_id'],file=f['file'],sha256=f['sha256'],file_load_ms=file_ms,**t,detection_count=len(dets))
                if writer is None:writer=csv.DictWriter(cf,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);cf.flush()
                df.write(json.dumps(dict(frame_id=f['frame_id'],file=f['file'],sha256=f['sha256'],detections=dets))+'\n');df.flush()
                rows.append(row)
                if i in (0,29,59):
                    view=image.copy()
                    for det in dets:
                        b=np.rint(det['box']).astype(int);cv2.rectangle(view,tuple(b[:2]),tuple(b[2:]),(0,255,0),2)
                        cv2.putText(view,f"class{det['class_id']} {det['score']:.3f}",(int(b[0]),max(int(b[1])-5,15)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
                    if not cv2.imwrite(str(out/f"frame_{i+1:04d}_boxes.jpg"),view):raise RuntimeError('Save failed')
                if i==0 or (i+1)%10==0:print(f'{i+1}/60: total={t["total_ms"]:.1f}ms, detections={len(dets)}',flush=True)
        wall_seconds=perf_counter()-wall_start
        report['state']='completed'
    except BaseException as e:
        report['state']='failed';report['error']=repr(e);raise
    finally:
        npu.release();report['completed_frames']=len(rows);report['frame_ids']=[r['frame_id'] for r in rows]
        if rows:
            keys=('file_load_ms','preprocess_ms','npu_api_ms','cpu_sigmoid_and_validation_ms','decode_nms_ms','total_ms','detection_count')
            report['measured']={k:{'mean':float(np.mean([r[k] for r in rows])),
                'median':float(np.median([r[k] for r in rows])),
                'p95':float(np.percentile([r[k] for r in rows],95))} for k in keys}
            report['processing_fps']=len(rows)*1000/sum(r['total_ms'] for r in rows)
        if wall_seconds is not None:report['replay_wall_fps']=len(rows)/wall_seconds
        write(out/'report.json',report);write(out/'warmups.json',warmups)
        print('=== BOARD ONLY 60 FRAME SUMMARY ===',flush=True)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True);print('Saved:',out,flush=True)
if __name__=='__main__':main()
