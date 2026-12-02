"""실제 보드 NPU/코덱 평가 결과를 COCO JSON으로 저장. HEVC는 별도 평가 예정."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import types
from datetime import datetime
import cv2
import numpy as np
import torch
from rknnlite.api import RKNNLite
from compare_fcm_hw import Hardware,Gst
from live_dark3_fcm_server import call_fenet_npu
from replay_fcm_server import OPTIONS


def prepare(image):
    h,w=image.shape[:2];ratio=min(640/h,640/w)
    canvas=np.full((640,640,3),114,np.uint8)
    rh,rw=int(h*ratio),int(w*ratio)
    canvas[:rh,:rw]=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR)
    return canvas[None],ratio


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--host',required=True)
    p.add_argument('--port',type=int,default=9997)
    p.add_argument('--limit',type=int,default=20)
    args=p.parse_args()
    if args.limit<0:p.error('limit는 0 이상')
    root=Path(__file__).resolve().parent;data=args.dataset.expanduser().resolve()
    manifest=data/'manifest.json';meta=json.loads(manifest.read_text())
    if meta['state']!='completed':raise ValueError('데이터 미완료')
    frames=meta['frames'][:args.limit or None]
    gtpath=data/meta['annotations_file']
    if hashlib.sha256(gtpath.read_bytes()).hexdigest()!=meta['annotations_sha256']:raise ValueError('정답 SHA256 불일치')
    gt=json.loads(gtpath.read_text());categories={c['name']:c['id'] for c in gt['categories']}
    sys.path.insert(0,str(root.parent/'network_test'));from board_send import ServerLink
    bundle=root.parent/'fcm_l37/fcm_bundle';sys.path.insert(0,str(bundle));import fcm_edge
    from fcm_common import quantize_feature
    torch.set_num_threads(4);Gst.init(None)
    backbone=RKNNLite();fenet=RKNNLite();hw=None;link=None
    original=fcm_edge.subprocess
    def run(command,**kw):return original.run(list(command)+OPTIONS,**kw)
    fcm_edge.subprocess=types.SimpleNamespace(run=run)
    out=root/'coco_eval_runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f');out.mkdir(parents=True)
    modes=['reference','npu_uncompressed','jpeg','fcm_sw','fcm_hw']
    predictions={m:[] for m in modes};completed=[];diagnostics=[]
    report=dict(state='running',expected_images=len(frames),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        image_ids=[f['image_id'] for f in frames],conf=.001,nms=.45,jpeg_quality=90,fcm_qp=20,
        note='실제 보드 NPU dark3/FENet 및 HW codec. 원본 크기 유지, 직접640 전처리. HEVC 미포함. 네트워크 속도/센서 지연 측정 아님.')
    try:
        for runtime,path in [(backbone,root/'dark3_only/dark3_fp.rknn'),(fenet,bundle/'fenet_npu_candidate/fenet_fp.rknn')]:
            if runtime.load_rknn(str(path))!=0 or runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('RKNN 초기화 오류')
        hw=Hardware();link=ServerLink(args.host,args.port,timeout=60)
        for index,f in enumerate(frames):
            path=(data/f['file']).resolve()
            if not path.is_relative_to(data.parent) or hashlib.sha256(path.read_bytes()).hexdigest()!=f['sha256']:raise ValueError('입력 SHA256/경로 오류')
            image=cv2.imread(str(path))
            if image is None or image.shape[:2]!=(f['height'],f['width']):raise ValueError('원본 이미지 크기 오류')
            inp,ratio=prepare(image)
            values=backbone.inference(inputs=[inp])
            if values is None or len(values)!=1 or values[0].shape!=(1,256,80,80):raise ValueError('dark3 오류')
            dark3=np.ascontiguousarray(values[0],dtype=np.float32)
            y=call_fenet_npu(fenet,torch.from_numpy(dark3))
            if not torch.isfinite(y).all() or float(y.max())<=float(y.min()):raise ValueError('FENet 오류')
            q=quantize_feature(y)
            def encoded(ext,params=None):
                ok,b=cv2.imencode(ext,image,params or [])
                if not ok:raise RuntimeError('이미지 인코딩 오류')
                return b.tobytes()
            bits_sw=fcm_edge._hm_encode(q,20);bits_hw=hw.encode(q)
            stats=(float(y.std()),float(y.mean()),320,640)
            payloads={'reference':encoded('.png'),'jpeg':encoded('.jpg',[cv2.IMWRITE_JPEG_QUALITY,90]),
                'npu_uncompressed':dark3.tobytes(),
                'fcm_sw':struct.pack('<ddHHI',*stats,len(bits_sw))+bits_sw,
                'fcm_hw':b'FHW1'+struct.pack('<ddHHI',*stats,len(bits_hw))+bits_hw}
            for mode in modes:
                kind={'reference':'jpeg','jpeg':'jpeg','npu_uncompressed':'tensor','fcm_sw':'fcm','fcm_hw':'fcm_hw_v1'}[mode]
                link.base=dict(mode=kind,ratio=ratio,qp=20)
                if kind=='tensor':link.base['tensors']=[dict(name='dark3',shape=[1,256,80,80],dtype='fp32',nbytes=dark3.nbytes)]
                result=link.send(payloads[mode],frame_id=f['image_id'])
                if result.get('error'):raise RuntimeError(result['error'])
                if result.get('evaluation')!=dict(conf=.001,nms=.45,rounded=False,class_agnostic=False,version='coco_eval_v1'):
                    raise RuntimeError('평가 전용 서버가 아닙니다. conf/반올림 설정 확인 필요')
                for d in result['dets']:
                    x1,y1,x2,y2=d['box'];score=float(d['conf'])
                    if not np.isfinite([x1,y1,x2,y2,score]).all():raise ValueError('비유한 탐지 값')
                    predictions[mode].append(dict(image_id=f['image_id'],category_id=categories[d['cls']],
                        bbox=[float(x1),float(y1),float(max(0,x2-x1)),float(max(0,y2-y1))],score=score))
                diagnostics.append(dict(image_id=f['image_id'],mode=mode,payload_bytes=len(payloads[mode]),detections=len(result['dets'])))
            completed.append(f['image_id'])
            for mode in modes:(out/(mode+'.json')).write_text(json.dumps(predictions[mode]))
            print(f'{index+1}/{len(frames)} image_id={f["image_id"]} 5경로 저장 완료',flush=True)
        report['state']='completed'
    except BaseException as error:
        report['state']='failed';report['error']=repr(error);raise
    finally:
        if link is not None:link.close()
        if hw is not None:hw.close()
        backbone.release();fenet.release();fcm_edge.subprocess=original
        report['completed_images']=completed
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
        selected=set(completed)
        subset={k:v for k,v in gt.items() if k not in ('images','annotations')}
        subset['images']=[im for im in gt['images'] if im['id'] in selected]
        subset['annotations']=[a for a in gt['annotations'] if a['image_id'] in selected]
        (out/'ground_truth.json').write_text(json.dumps(subset))
        print('평가 결과 JSON:',out,flush=True);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
