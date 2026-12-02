"""YOLOv5n 전체 보드 경로의 COCO 평가. 서버·FCM 사용 없음."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
from time import perf_counter
import cv2
import numpy as np
from rknnlite.api import RKNNLite
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from yolov5_postprocess_fast import detect_fast

ROOT=Path(__file__).resolve().parents[1]
MANIFEST='fbdbcee32112fbd530a68ed3158427dfa426d4d1e5c153b588300cef9c5b4d1a'
MODEL='8fab35f36085a054303cc8c1a1a6a7067426fbe4c52ccd377a622ac128970fab'
# Official COCO contiguous model class index -> dataset category id.
CAT_IDS=[1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(p)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--limit',type=int,default=20,help='0 = all 500; smoke subsets are not final 500-image results')
    a=p.parse_args()
    if a.limit<0 or a.limit>500:p.error('limit must be 0..500')
    data=a.dataset.expanduser().resolve();manifest=data/'manifest.json'
    if sha(manifest)!=MANIFEST:raise ValueError('Dataset manifest hash mismatch')
    meta=json.loads(manifest.read_text())
    if meta['state']!='completed' or len(meta['frames'])!=500:raise ValueError('Expected completed 500-image set')
    frames=meta['frames'][:a.limit or None]
    ids=[f['image_id'] for f in frames]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate image ids')
    gtpath=(data/meta['annotations_file']).resolve()
    if sha(gtpath)!=meta['annotations_sha256']:raise ValueError('Annotation hash mismatch')
    gt=COCO(str(gtpath))
    if sorted(gt.getCatIds())!=CAT_IDS:raise ValueError('COCO 80 category mapping mismatch')
    if any(i not in gt.imgs for i in ids):raise ValueError('Image missing in annotations')
    model=ROOT/'models/yolov5n_logits_fp.rknn'
    if sha(model)!=MODEL:raise ValueError('RKNN 모델 해시 불일치')
    headfile=ROOT/'configs/detect_head.json'
    head=json.loads(headfile.read_text())
    if head['nc']!=80 or head['strides']!=[8,16,32]:raise ValueError('탐지 헤드 설정 확인 필요')
    out=ROOT/'runs'/('coco_fast_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(manifest,out/'input_manifest.json');shutil.copyfile(gtpath,out/'ground_truth.json')
    report=dict(state='running',mode='yolov5n_board_cpu_sigmoid_fast',expected_images=len(frames),
        image_ids=ids,completed_images=[],manifest_sha256=MANIFEST,rknn_sha256=MODEL,
        conf=.001,nms=.45,class_agnostic=False,input_size=[640,640],npu_core='NPU_CORE_0',
        preprocessing='RGB uint8 0..255, 중앙 pad114, INTER_LINEAR 비율 유지, /255는 RKNN에서 수행',
        prediction_policy='후보당 최고 점수 클래스 1개, 클래스별 NMS; YOLOX와 동일한 정책',
        category_ids=CAT_IDS,head_config_sha256=sha(headfile),head_config=head,versions={k:importlib.metadata.version(k) for k in ['numpy','opencv-python','rknn-toolkit-lite2','pycocotools']},
        note='실제 보드 전체 NPU 모델 + CPU sigmoid/좌표 복원/클래스별 NMS. 서버·FCM 없음. 정확도 평가이며 지연 측정은 아님; 워밍업 없음.')
    report['postprocess_sha256']=sha(Path(__file__).with_name('yolov5_postprocess_fast.py'))
    predictions=[];diagnostics=[];npu=RKNNLite()
    print('저장 폴더:',out,flush=True)
    save(out/'report.json',report)
    try:
        if npu.load_rknn(str(model))!=0:raise RuntimeError('NPU model load failed')
        if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('NPU init failed')
        for index,f in enumerate(frames):
            path=(data/f['file']).resolve()
            if not path.is_relative_to(data.parent) or sha(path)!=f['sha256']:raise ValueError('Image path/hash mismatch')
            image=cv2.imread(str(path))
            if image is None or image.shape[:2]!=(f['height'],f['width']):raise ValueError('Image size mismatch')
            h,w=image.shape[:2];ratio=min(640/h,640/w)
            rw,rh=round(w*ratio),round(h*ratio)
            dw,dh=(640-rw)/2,(640-rh)/2
            left,right=round(dw-.1),round(dw+.1)
            top,bottom=round(dh-.1),round(dh+.1)
            canvas=cv2.copyMakeBorder(cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR),
                top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
            rgb=np.ascontiguousarray(canvas[:,:,::-1])
            tick=perf_counter()
            raw=npu.inference(inputs=[rgb[None]],data_format=['nhwc'])
            if raw is None or len(raw)!=3:raise RuntimeError('NPU 추론 출력 오류')
            dets=detect_fast(raw,head['anchors_pixels'],head['strides'],ratio,(dw,dh),conf=.001,nms=.45)
            for d in dets:
                x1,y1,x2,y2=d['box'];score=d['score']
                if not np.isfinite([x1,y1,x2,y2,score]).all():raise ValueError('Non-finite detection')
                predictions.append(dict(image_id=f['image_id'],category_id=CAT_IDS[d['class_id']],
                    bbox=[x1,y1,max(0.,x2-x1),max(0.,y2-y1)],score=score))
            diagnostics.append(dict(image_id=f['image_id'],detections=len(dets),infer_post_ms=(perf_counter()-tick)*1000))
            report['completed_images'].append(f['image_id'])
            if (index+1)%10==0 or index==0 or index+1==len(frames):
                save(out/'predictions.json',predictions);save(out/'report.json',report);save(out/'diagnostics.json',diagnostics)
                print(f'{index+1}/{len(frames)} image_id={f["image_id"]}, detections={len(dets)}',flush=True)
        save(out/'predictions.json',predictions)
        if predictions:dt=gt.loadRes(predictions)
        else:
            dt=COCO();dt.dataset={'images':list(gt.imgs.values()),'categories':list(gt.cats.values()),'annotations':[]};dt.createIndex()
        ev=COCOeval(gt,dt,'bbox');ev.params.imgIds=ids;ev.evaluate();ev.accumulate();ev.summarize()
        result={k:float(ev.stats[i]) for i,k in enumerate(['AP','AP50','AP75','AP_small','AP_medium','AP_large'])}
        result.update(mode=report['mode'],images=len(ids),manifest_sha256=MANIFEST)
        save(out/'map_results.json',result)
        report['state']='completed'
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as e:
        report['state']='failed';report['error']=repr(e);raise
    finally:
        npu.release();save(out/'predictions.json',predictions);save(out/'diagnostics.json',diagnostics);save(out/'report.json',report)
        print('저장:',out,flush=True)

if __name__=='__main__':main()
