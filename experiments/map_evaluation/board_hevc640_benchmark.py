"""HEVC 640x640 COCO 입력의 압축 포함 지연·전송량 측정. 원본 이미지를 640캔버스에 무리사이즈 패딩→서버 crop.
GOP30, 1Mbps, 1fps 메타데이터. manifest 순서 고정, 측정 세트 시작 시 스트림 재생성.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np


def make_canvas(image):
    if image is None or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('BGR uint8 입력 필요')
    h,w=image.shape[:2]
    if not (1<=h<=640 and 1<=w<=640):raise ValueError('원본 이미지가 640x640 초과')
    canvas=np.full((640,640,3),114,np.uint8);canvas[:h,:w]=image
    return canvas


class VideoEncoder:
    def __init__(self,Gst):
        self.Gst=Gst
        self.p=Gst.parse_launch('appsrc name=source is-live=true format=time block=true '
            'caps=video/x-raw,format=BGR,width=640,height=640,framerate=1/1 '
            '! videoconvert ! video/x-raw,format=NV12 '
            '! mpph265enc rc-mode=cbr bps=1000000 gop=30 header-mode=each-idr max-pending=1 '
            '! appsink name=sink sync=false async=false max-buffers=1 drop=false')
        self.source=self.p.get_by_name('source');self.sink=self.p.get_by_name('sink');self.index=0
        if self.p.set_state(Gst.State.PLAYING)==Gst.StateChangeReturn.FAILURE:
            self.close();raise RuntimeError('HEVC 파이프라인 시작 실패')
    def encode(self,image):
        Gst=self.Gst
        raw=make_canvas(image).tobytes()
        b=Gst.Buffer.new_allocate(None,len(raw),None);b.fill(0,raw)
        b.pts=self.index*Gst.SECOND;b.duration=Gst.SECOND
        if self.source.emit('push-buffer',b)!=Gst.FlowReturn.OK:raise RuntimeError('입력 실패')
        sample=self.sink.emit('try-pull-sample',10*Gst.SECOND)
        if sample is None:
            msg=self.p.get_bus().pop_filtered(Gst.MessageType.ERROR)
            raise RuntimeError(str(msg.parse_error()) if msg else 'HEVC 출력 시간 초과')
        caps=sample.get_caps().get_structure(0)
        if caps.get_string('alignment')!='au' or caps.get_string('stream-format')!='byte-stream':
            raise RuntimeError('byte-stream AU 출력이 아닙니다')
        o=sample.get_buffer()
        if o.pts!=b.pts:raise RuntimeError('HEVC PTS 불일치')
        bits=o.extract_dup(0,o.get_size());self.index+=1
        return bits
    def finish(self):
        Gst=self.Gst
        self.source.emit('end-of-stream')
        msg=self.p.get_bus().timed_pop_filtered(10*Gst.SECOND,Gst.MessageType.EOS|Gst.MessageType.ERROR)
        if msg is None or msg.type==Gst.MessageType.ERROR:raise RuntimeError('HEVC EOS 종료 실패')
    def close(self):self.p.set_state(self.Gst.State.NULL)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--host',required=True)
    p.add_argument('--port',type=int,default=9997)
    p.add_argument('--limit',type=int,default=20)
    p.add_argument('--warmup',type=int,default=5)
    args=p.parse_args()
    if min(args.limit,args.warmup)<0:p.error('limit/warmup은 0 이상')
    try:import gi
    except ModuleNotFoundError:
        sys.path.append('/usr/lib/python3/dist-packages');import gi
    gi.require_version('Gst','1.0');from gi.repository import Gst
    from hevc_send import HevcLink,split_access_units
    Gst.init(None)
    root=Path(__file__).resolve().parent;data=args.dataset.expanduser().resolve()
    manifest=data/'manifest.json';meta=json.loads(manifest.read_text())
    if meta['state']!='completed':raise ValueError('데이터 미완료')
    frames=meta['frames'][:args.limit or None]
    if not frames:raise ValueError('입력 없음')
    gtpath=data/meta['annotations_file']
    if hashlib.sha256(gtpath.read_bytes()).hexdigest()!=meta['annotations_sha256']:raise ValueError('정답 SHA256 오류')
    gt=json.loads(gtpath.read_text());categories={c['name']:c['id'] for c in gt['categories']}
    for f in frames:
        path=(data/f['file']).resolve()
        if not path.is_relative_to(data.parent) or hashlib.sha256(path.read_bytes()).hexdigest()!=f['sha256']:
            raise ValueError('입력 SHA256/경로 오류')
    out=root/'coco_hevc_benchmark_runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f');out.mkdir(parents=True)
    predictions=[];completed=[];diagnostics=[];warmups=[]
    report=dict(state='running',expected_images=len(frames),image_ids=[f['image_id'] for f in frames],
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),conf=.001,nms=.45,
        bitrate=1000000,gop=30,fps_metadata=1,pacing=False,canvas_hw=[640,640],padding=114,
        boundary='원본 좌상단 무리사이즈 패딩→보드 HW HEVC→서버 원본크기 crop→기존640 전처리',
        note='COCO 고정 이미지 시퀀스. 실제 연속 카메라 영상 압축률/지연 결과 아님. 앞선1280x960 지연실험과 코덱 해상도가 다름. 패딩도 부호화/비트배분에 영향. 다른5경로는 모델입력 원본크기 동일, 원래 mAP 재사용 가능.')
    try:
        for warm in ([True,False] if args.warmup else [False]):
            encoder=VideoEncoder(Gst);link=None
            try:
                link=HevcLink(args.host,args.port,timeout=60)
                selected=[frames[0]]*args.warmup if warm else frames
                for index,f in enumerate(selected):
                    image=cv2.imread(str(data/f['file']))
                    if image is None or image.shape[:2]!=(f['height'],f['width']):raise ValueError('원본 크기 불일치')
                    begin=time.perf_counter()
                    bits=encoder.encode(image)
                    encoded=time.perf_counter()
                    if len(split_access_units(bits))!=1:raise ValueError('AU 수 오류')
                    fid=-index-1 if warm else f['image_id']
                    result=link.send(bits,fid,dict(original_hw=[f['height'],f['width']],warmup=warm))
                    done=time.perf_counter()
                    for key in ('rtt_ms','server_ms'):
                        if not isinstance(result.get(key),(int,float)) or not np.isfinite(result[key]) or result[key]<0:
                            raise RuntimeError('서버 시간값 오류')
                    expected=dict(version='pad640_crop_original_v1',original_hw=[f['height'],f['width']],canvas_hw=[640,640])
                    if result.get('hevc_evaluation')!=expected:raise RuntimeError('HEVC 평가 서버 crop 설정 미확인')
                    if result.get('evaluation')!=dict(conf=.001,nms=.45,rounded=False,class_agnostic=False,version='coco_eval_v1'):
                        raise RuntimeError('평가 서버 conf/반올림 설정 미확인')
                    if result.get('decoded_index')!=index:raise RuntimeError('프레임 복원 순번 불일치')
                    if warm:
                        warmups.append(dict(frame_type=result.get('frame_type'),bytes=len(bits)));continue
                    for d in result['dets']:
                        x1,y1,x2,y2=d['box'];score=float(d['conf'])
                        if not np.isfinite([x1,y1,x2,y2,score]).all():raise ValueError('비유한 탐지')
                        predictions.append(dict(image_id=f['image_id'],category_id=categories[d['cls']],
                            bbox=[float(x1),float(y1),float(max(0,x2-x1)),float(max(0,y2-y1))],score=score))
                    completed.append(f['image_id'])
                    diagnostics.append(dict(image_id=f['image_id'],file=f['file'],sha256=f['sha256'],
                        original_hw=[f['height'],f['width']],payload_bytes=len(bits),frame_type=result.get('frame_type'),
                        detections=len(result['dets']),encode_ms=(encoded-begin)*1000,
                        e2e_ms=(done-begin)*1000,rtt_ms=result['rtt_ms'],server_ms=result['server_ms'],
                        network_residual_ms=result['rtt_ms']-result['server_ms']))
                    with (out/'frames.csv').open('w',newline='') as file:
                        writer=csv.DictWriter(file,fieldnames=list(diagnostics[0]));writer.writeheader();writer.writerows(diagnostics)
                    (out/'hevc.json').write_text(json.dumps(predictions))
                    print(f'{index+1}/{len(frames)} image_id={fid} E2E={(done-begin)*1000:.1f}ms bytes={len(bits)}',flush=True)
                encoder.finish()
            finally:
                if link is not None:link.close()
                encoder.close()
        report['state']='completed'
    except BaseException as error:
        report['state']='failed';report['error']=repr(error);raise
    finally:
        report['completed_images']=completed;report['warmups']=warmups
        report['measured']={key:dict(mean=float(np.mean(v)),median=float(np.median(v)),p95=float(np.percentile(v,95)))
            for key in ('encode_ms','e2e_ms','rtt_ms','server_ms','network_residual_ms','payload_bytes')
            for v in [[r[key] for r in diagnostics]] if v}
        report['completed_count']=len(completed)
        report['timing_boundary']='원본 JPEG읽기/디코딩 제외, 캔버스 구성·버퍼복사·색변환·HW인코딩 시작부터 서버 탐지 결과 수신까지. 초기화/워밍업 제외.'
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
        ids=set(completed);subset={k:v for k,v in gt.items() if k not in ('images','annotations')}
        subset['images']=[im for im in gt['images'] if im['id'] in ids]
        subset['annotations']=[a for a in gt['annotations'] if a['image_id'] in ids]
        (out/'ground_truth.json').write_text(json.dumps(subset))
        print('\n=== HEVC640 BENCHMARK SUMMARY ===',flush=True)
        compact={k:v for k,v in report.items() if k not in ('image_ids','completed_images','warmups')}
        print(json.dumps(compact,ensure_ascii=False,indent=2),flush=True)
        print('저장:',out,flush=True)


if __name__=='__main__':main()
