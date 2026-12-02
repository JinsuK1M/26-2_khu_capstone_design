"""HEVC 640캔버스 COCO500만 5/3/1/0.5Mbps 측정. 기존 세 경로 재실행 없음."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from compare_bandwidth import tc,qdiscs,shape,restore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--host',required=True)
    parser.add_argument('--port',type=int,default=9997)
    parser.add_argument('--rates',nargs='+',default=['5','3','1','0.5'],choices=['5','3','1','0.5'])
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if args.limit<0 or not 1<=args.port<=65535:parser.error('옵션 오류')
    root=Path(__file__).resolve().parent;data=args.dataset.expanduser().resolve()
    manifest=data/'manifest.json';meta=json.loads(manifest.read_text())
    frames=meta['frames'][:args.limit or None]
    if meta.get('state')!='completed' or not frames:raise ValueError('완료된 입력 필요')
    expected=[f['image_id'] for f in frames]
    script=root/'board_hevc640_benchmark.py'
    if not script.is_file():raise FileNotFoundError(script)
    subprocess.run(['sudo','-v'],check=True);original=qdiscs()
    if len(original)!=1 or original[0].get('kind')!='fq_codel':raise RuntimeError('기본 fq_codel 상태에서 실행하세요')
    route=subprocess.check_output(['ip','route','get',args.host],text=True)
    if 'dev tailscale0' not in route:raise RuntimeError('서버 경로가 tailscale0 아님')
    out=root/'hevc640_bandwidth_runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f');out.mkdir(parents=True)
    report=dict(state='running',runs=[],manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        expected_frames=len(frames),original_qdisc=original,route=route,
        conditions=dict(canvas_hw=[640,640],padding=114,resize_before_codec=False,server_crop_original=True,
            bitrate=1000000,gop=30,fps_metadata=1,pacing=False,conf=.001,nms=.45,warmup=5,
            shaping='server TCP upload only, TBF burst16KiB latency5s'),
        note='HEVC mAP의 동일 COCO 입력·640패딩/crop 조건. 과거 다른 경로 지연은1280x960카메라PNG60/conf.25이므로 직접 공정 비교나 개선율 계산 불가. 새 결과만 해당 HEVC mAP와 대응. 센서E2E아님.')
    def save():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    try:
        for rate in args.rates:
            subprocess.run(['sudo','-v'],check=True)
            folder=out/rate;folder.mkdir();shape(rate,args.host,args.port)
            (folder/'qdisc_before.txt').write_text(tc('-s','qdisc','show','dev','tailscale0',capture=True))
            (folder/'filters.txt').write_text(tc('filter','show','dev','tailscale0',capture=True))
            before=set((root/'coco_hevc_benchmark_runs').glob('*'))
            cmd=[sys.executable,'-u',str(script),'--dataset',str(data),'--host',args.host,'--port',str(args.port),
                 '--limit',str(args.limit),'--warmup','5']
            print(f'\n=== HEVC640 / 업로드 {rate}Mbps ===',flush=True)
            with (folder/'execution.log').open('w') as log:
                child=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                try:
                    for line in child.stdout:
                        print(line,end='',flush=True);log.write(line);log.flush()
                    if child.wait()!=0:raise RuntimeError(f'{rate}Mbps 실행 실패')
                finally:
                    if child.poll() is None:child.terminate();child.wait()
            added=set((root/'coco_hevc_benchmark_runs').glob('*'))-before
            if len(added)!=1:raise RuntimeError('결과 폴더 식별 실패')
            directory=added.pop();r=json.loads((directory/'report.json').read_text())
            if r['state']!='completed' or r['completed_images']!=expected:raise RuntimeError('완료 이미지·순서 불일치')
            report['runs'].append(dict(rate_mbps=rate,frames=len(expected),directory=str(directory),measured=r['measured']))
            (folder/'qdisc_after.txt').write_text(tc('-s','qdisc','show','dev','tailscale0',capture=True));save()
        report['state']='completed'
    except BaseException as error:
        report['state']='failed';report['error']=repr(error);raise
    finally:
        try:
            restore();report['restored']=True
            (out/'qdisc_restored.txt').write_text(tc('-s','qdisc','show','dev','tailscale0',capture=True))
        except BaseException as error:report['restored']=False;report['restore_error']=repr(error)
        save();print('\n=== HEVC640 BANDWIDTH SUMMARY ===',flush=True)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True);print('저장:',out,flush=True)


if __name__=='__main__':main()
