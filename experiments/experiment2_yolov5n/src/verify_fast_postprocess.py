"""동일 NPU 출력에서 기존/최적화 후처리의 결과와 시간만 비교한다."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from rknnlite.api import RKNNLite
from yolov5_postprocess import decode_logits,postprocess
from yolov5_postprocess_fast import detect_fast
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);a=p.parse_args()
    base=a.inputs.expanduser().resolve();manifest=base/'manifest.json'
    if sha(manifest)!='ce628414b3f35a35dfaf193a98d07cc207353d67a6b7e28a45aca49568b889a9':raise ValueError('입력 manifest 불일치')
    meta=json.loads(manifest.read_text());frames=meta['frames']
    if meta['state']!='completed' or len(frames)!=60:raise ValueError('완료된 60장 필요')
    model=ROOT/'models/yolov5n_logits_fp.rknn'
    if sha(model)!='8fab35f36085a054303cc8c1a1a6a7067426fbe4c52ccd377a622ac128970fab':raise ValueError('모델 해시 불일치')
    head=json.loads((ROOT/'configs/detect_head.json').read_text())
    out=ROOT/'runs'/('postprocess_compare_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    rows=[];npu=RKNNLite();state='running';error=None
    try:
        if npu.load_rknn(str(model))!=0 or npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:raise RuntimeError('NPU 초기화 오류')
        for index,f in enumerate(frames):
            path=(base/f['file']).resolve()
            if not path.is_relative_to(base) or sha(path)!=f['sha256']:raise ValueError('이미지 해시 오류')
            image=cv2.imread(str(path))
            if image is None or image.shape[:2]!=(960,1280):raise ValueError('원본 크기 오류')
            h,w=image.shape[:2];ratio=min(640/h,640/w);rw,rh=round(w*ratio),round(h*ratio);dw,dh=(640-rw)/2,(640-rh)/2
            canvas=cv2.copyMakeBorder(cv2.resize(image,(rw,rh)),round(dh-.1),round(dh+.1),round(dw-.1),round(dw+.1),cv2.BORDER_CONSTANT,value=(114,114,114))
            inp=np.ascontiguousarray(canvas[:,:,::-1])[None]
            if index==0:
                for _ in range(5):
                    raw=npu.inference(inputs=[inp],data_format=['nhwc'])
                    if raw is None:raise RuntimeError('워밍업 실패')
                    postprocess(decode_logits(raw,head['anchors_pixels'],head['strides']),ratio,(dw,dh))
                    detect_fast(raw,head['anchors_pixels'],head['strides'],ratio,(dw,dh))
            raw=npu.inference(inputs=[inp],data_format=['nhwc'])
            if raw is None:raise RuntimeError('추론 실패')
            values={};times={}
            # 순서를 번갈아 실행해 특정 경로에만 캐시 이점이 생기는 것을 완화한다.
            for name in (('original','fast') if index%2==0 else ('fast','original')):
                tick=perf_counter()
                values[name]=postprocess(decode_logits(raw,head['anchors_pixels'],head['strides']),ratio,(dw,dh)) if name=='original' else detect_fast(raw,head['anchors_pixels'],head['strides'],ratio,(dw,dh))
                times[name]=(perf_counter()-tick)*1000
            old,new=values['original'],values['fast'];same=len(old)==len(new);boxdiff=0.;scorediff=0.
            if same:
                for x,y in zip(old,new):
                    same=same and x['class_id']==y['class_id']
                    boxdiff=max(boxdiff,float(np.abs(np.asarray(x['box'])-y['box']).max()))
                    scorediff=max(scorediff,abs(x['score']-y['score']))
                same=same and boxdiff<=1e-8 and scorediff<=1e-12
            rows.append(dict(frame_id=f['frame_id'],same=bool(same),original_count=len(old),fast_count=len(new),
                box_max_abs=boxdiff if len(old)==len(new) else None,score_max_abs=scorediff if len(old)==len(new) else None,
                original_ms=times['original'],fast_ms=times['fast']))
            if index==0 or (index+1)%10==0:print(f'{index+1}/60 동일={same}, 기존={times["original"]:.2f}ms, 최적화={times["fast"]:.2f}ms',flush=True)
        state='completed'
    except BaseException as e:error=repr(e);state='failed';raise
    finally:
        npu.release()
        report=dict(state=state,error=error,completed_frames=len(rows),identical_frames=sum(r['same'] for r in rows),conf=.25,nms=.45,
            manifest_sha256=sha(manifest),rknn_sha256=sha(model),
            note='동일 NPU 출력에서 후처리만 비교. 원본/최적화 순서 교대, 워밍업5회. 전체 경로 지연·mAP 아님.')
        if rows:
            report['measured']={k:{'median':float(np.median([r[k] for r in rows])),'p95':float(np.percentile([r[k] for r in rows],95))} for k in ('original_ms','fast_ms')}
        (out/'frames.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False));(out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
        print(json.dumps(report,indent=2,ensure_ascii=False),flush=True);print('저장:',out,flush=True)
if __name__=='__main__':main()
