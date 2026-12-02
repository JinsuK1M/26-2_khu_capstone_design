"""두 보드 단독 모델의 60장 지연 측정을 순서를 바꾸어 각 3회 실행한다."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

MANIFEST='ce628414b3f35a35dfaf193a98d07cc207353d67a6b7e28a45aca49568b889a9'
MODELS={
 'yolox':dict(directory='experiment2_yolox_darknet53',mode='yolox_darknet53_board_cpu_sigmoid_fast',
    model='models/yolox_darknet53_logits_fp.rknn',model_sha='7d52901298cd9a0f52e6d8abdf9de74fec2214701129ea7c530e8007d979a7c8',
    post='yolox_postprocess_fast.py',post_sha='e8a22ed0a05d96499a71e090b57d1610cd1d8ac255a2658ad5901e9787a4e45c'),
 'yolov5n':dict(directory='experiment2_yolov5n',mode='yolov5n_board_cpu_sigmoid_fast',
    model='models/yolov5n_logits_fp.rknn',model_sha='8fab35f36085a054303cc8c1a1a6a7067426fbe4c52ccd377a622ac128970fab',
    post='yolov5_postprocess_fast.py',post_sha='408c035cade4be2d598759b8283479315507283a2f90630a7232e947d690f84d')}
ORDER=['yolox','yolov5n','yolov5n','yolox','yolox','yolov5n']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2));t.replace(p)
def read(p):
 try:return p.read_text().strip()
 except (OSError,UnicodeError):return None
def snapshot():
 thermal={}
 for p in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
  thermal[p.name]={'type':read(p/'type'),'temp_raw':read(p/'temp')}
 cpu={}
 for p in sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*')):
  cpu[p.name]={k:read(p/k) for k in ('related_cpus','scaling_governor','scaling_cur_freq')}
 npu={}
 for p in sorted(Path('/sys/class/devfreq').glob('*npu*')):
  npu[p.name]={k:read(p/k) for k in ('governor','cur_freq')}
 return dict(time=datetime.now().isoformat(),thermal=thermal,cpu=cpu,npu=npu)
def validate(report,config):
 for k,value in dict(state='completed',completed_frames=60,expected_frames=60,
     manifest_sha256=MANIFEST,rknn_sha256=config['model_sha'],postprocess_sha256=config['post_sha'],
     mode=config['mode'],warmup=5,conf=.25,nms=.45,npu_core='NPU_CORE_0').items():
  if report.get(k)!=value:raise ValueError(f'측정 조건 불일치: {k}={report.get(k)}')
 if report['frame_ids']!=list(range(1,61)):raise ValueError('프레임 순서 불일치')
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--inputs',type=Path,default=Path.home()/'yolox_project/darknet53/replay_inputs/20261105-213322-017934')
 args=p.parse_args();inputs=args.inputs.expanduser().resolve();root=Path(__file__).resolve().parent
 if sha(inputs/'manifest.json')!=MANIFEST:raise ValueError('기존 60장 manifest 불일치')
 for c in MODELS.values():
  base=root/c['directory'];worker=base/'src/replay_board_60_fast.py'
  if not worker.is_file():raise FileNotFoundError(worker)
  if sha(base/c['model'])!=c['model_sha'] or sha(base/'src'/c['post'])!=c['post_sha']:raise ValueError('모델/후처리 버전 불일치')
  c['worker_sha256']=sha(worker)
 out=root/'alternating_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
 report=dict(state='running',order=ORDER,warmup_each_run=5,frames_each_run=60,manifest_sha256=MANIFEST,
     runs=[],summary={},python=sys.executable,
     note='모델별 3회, 고정 60장 1회씩, 순차 실행. 보드 설정 변경·강제 냉각 대기 없음. 온도·클럭은 실행 전후 스냅샷이며 연속 기록 아님. 각 p95는 60프레임 표본 기준. mAP 재평가 없음.')
 write(out/'report.json',report);print('통합 결과 폴더:',out,flush=True)
 try:
  for index,name in enumerate(ORDER,1):
   c=MODELS[name];base=root/c['directory'];runs=base/'runs';before=set(runs.glob('replay60_fast_*'))
   entry=dict(sequence=index,model=name,worker_sha256=c['worker_sha256'],before=snapshot())
   log=out/f'{index:02d}_{name}.log';print(f'[{index}/6] {name} 측정 중',flush=True)
   start=time.perf_counter()
   with log.open('w') as stream:
    proc=subprocess.run([sys.executable,'-u',str(base/'src/replay_board_60_fast.py'),
          '--inputs',str(inputs),'--warmup','5'],cwd=base,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
   entry.update(after=snapshot(),subprocess_wall_s=time.perf_counter()-start,log=str(log),returncode=proc.returncode)
   report['runs'].append(entry)
   if proc.returncode:raise RuntimeError(f'{name} 실행 실패. 로그: {log}')
   created=set(runs.glob('replay60_fast_*'))-before
   if len(created)!=1:raise RuntimeError('새 결과 폴더를 유일하게 찾지 못했습니다. 동시 실행 여부 확인 필요')
   run=created.pop();result=json.loads((run/'report.json').read_text());validate(result,c)
   entry.update(run_directory=str(run),median_ms=result['measured']['total_ms']['median'],
      p95_ms=result['measured']['total_ms']['p95'],mean_ms=result['measured']['total_ms']['mean'],
      npu_median_ms=result['measured']['npu_api_ms']['median'],cpu_postprocess_median_ms=result['measured']['cpu_postprocess_ms']['median'],
      processing_fps=result['processing_fps'],replay_wall_fps=result['replay_wall_fps'])
   print(f'  중앙값 {entry["median_ms"]:.2f}ms | p95 {entry["p95_ms"]:.2f}ms | 처리율 {entry["processing_fps"]:.2f}fps',flush=True)
   write(out/'report.json',report)
  import statistics
  for name in MODELS:
   rows=[r for r in report['runs'] if r['model']==name];values=[r['median_ms'] for r in rows]
   report['summary'][name]=dict(runs=len(rows),median_of_run_medians_ms=statistics.median(values),
       min_run_median_ms=min(values),max_run_median_ms=max(values),
       range_pct_of_mean=100*(max(values)-min(values))/statistics.mean(values),
       median_processing_fps=statistics.median(r['processing_fps'] for r in rows),
       per_run_p95_ms=[r['p95_ms'] for r in rows])
  with (out/'runs.csv').open('w',newline='') as f:
   fields=['sequence','model','median_ms','p95_ms','mean_ms','processing_fps','replay_wall_fps','npu_median_ms','cpu_postprocess_median_ms','run_directory']
   writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(report['runs'])
  report['state']='completed'
 except BaseException as e:
  report['state']='failed';report['error']=repr(e);raise
 finally:
  write(out/'report.json',report)
  print('=== 모델 교대 반복 측정 요약 ===',flush=True)
  print(json.dumps(dict(state=report['state'],summary=report['summary'],
      runs=[{k:r[k] for k in ('sequence','model','median_ms','p95_ms','processing_fps') if k in r} for r in report['runs']]),ensure_ascii=False,indent=2),flush=True)
  print('저장:',out,flush=True)
if __name__=='__main__':main()
