"""실험 1과 동일한 60장으로 YOLOv5n 보드 단독 지연 측정."""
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
from yolov5_postprocess import decode_logits,postprocess

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_MANIFEST='ce628414b3f35a35dfaf193a98d07cc207353d67a6b7e28a45aca49568b889a9'
EXPECTED_MODEL='8fab35f36085a054303cc8c1a1a6a7067426fbe4c52ccd377a622ac128970fab'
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
    model=ROOT/'models/yolov5n_logits_fp.rknn'
    if sha(model)!=EXPECTED_MODEL:raise ValueError('모델 해시 불일치')
    headfile=ROOT/'configs/detect_head.json'
    head=json.loads(headfile.read_text())
    if head['nc']!=80 or head['strides']!=[8,16,32]:raise ValueError('탐지 헤드 설정 확인 필요')
    out=ROOT/'runs'/('replay60_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(manifest,out/'input_manifest.json')
    report=dict(state='running',mode='yolov5n_board_cpu_sigmoid',expected_frames=60,completed_frames=0,
        manifest_sha256=EXPECTED_MANIFEST,rknn_sha256=EXPECTED_MODEL,head_config_sha256=sha(headfile),head_config=head,conf=.25,nms=.45,warmup=args.warmup,
        npu_core='NPU_CORE_0',preprocessing='BGR에서 RGB 변환, 중앙 pad114, INTER_LINEAR 비율 유지 640, /255는 RKNN에서 수행',
        boundary='읽힌 BGR 버퍼 -> RGB/리사이즈/중앙 패딩 -> 전체 NPU -> CPU sigmoid/좌표 복원/검사 -> 클래스별 NMS -> 탐지 목록',
        note='프레임 시간에서 파일 읽기·촬영·초기화·워밍업·그림·로그·저장을 제외. 재생 처리율은 루프 I/O 포함. 서버·FCM·네트워크 없음. 센서 E2E·mAP 아님. 60장 1회 순회.')
    write(out/'report.json',report);print('저장 폴더:',out,flush=True)
    rows=[];warmups=[];npu=RKNNLite();wall_seconds=None
    def load(f):
        image=cv2.imread(str(inputs/f['file']))
        if image is None or image.shape[:2]!=(960,1280):raise ValueError('Expected 1280x960 source frame')
        return image
    def process(image):
        t0=perf_counter();h,w=image.shape[:2];ratio=min(640/h,640/w)
        rw,rh=round(w*ratio),round(h*ratio);dw,dh=(640-rw)/2,(640-rh)/2
        left,right=round(dw-.1),round(dw+.1);top,bottom=round(dh-.1),round(dh+.1)
        resized=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR)
        canvas=cv2.copyMakeBorder(resized,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
        tensor=np.ascontiguousarray(canvas[:,:,::-1])[None];t1=perf_counter()
        raw=npu.inference(inputs=[tensor],data_format=['nhwc']);t2=perf_counter()
        if raw is None or len(raw)!=3:raise RuntimeError('NPU 추론 출력 오류')
        decoded=decode_logits(raw,head['anchors_pixels'],head['strides']);t3=perf_counter()
        dets=postprocess(decoded,ratio,(dw,dh),conf=.25,nms=.45);t4=perf_counter()
        return dets,dict(preprocess_ms=(t1-t0)*1000,npu_api_ms=(t2-t1)*1000,
            cpu_sigmoid_decode_validation_ms=(t3-t2)*1000,nms_and_coordinate_restore_ms=(t4-t3)*1000,total_ms=(t4-t0)*1000)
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
            keys=('file_load_ms','preprocess_ms','npu_api_ms','cpu_sigmoid_decode_validation_ms','nms_and_coordinate_restore_ms','total_ms','detection_count')
            report['measured']={k:{'mean':float(np.mean([r[k] for r in rows])),
                'median':float(np.median([r[k] for r in rows])),
                'p95':float(np.percentile([r[k] for r in rows],95))} for k in keys}
            report['processing_fps']=len(rows)*1000/sum(r['total_ms'] for r in rows)
        if wall_seconds is not None:report['replay_wall_fps']=len(rows)/wall_seconds
        write(out/'report.json',report);write(out/'warmups.json',warmups)
        print('=== YOLOv5n 보드 단독 60장 요약 ===',flush=True)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True);print('저장:',out,flush=True)
if __name__=='__main__':main()
