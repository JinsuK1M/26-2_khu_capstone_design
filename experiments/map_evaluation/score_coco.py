"""보드가 저장한 COCO 예측 JSON을 공식 COCOeval로 채점. pip install pycocotools 필요."""
import argparse,json
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
p=argparse.ArgumentParser();p.add_argument('run',type=Path)
p.add_argument('--modes',nargs='+',default=['reference','npu_uncompressed','jpeg','fcm_sw','fcm_hw'])
args=p.parse_args()
report=json.loads((args.run/'report.json').read_text())
if report['state']!='completed':raise SystemExit('완료된 실행만 채점합니다')
gt=COCO(str(args.run/'ground_truth.json'));rows=[]
for mode in args.modes:
 path=args.run/(mode+'.json');pred=json.loads(path.read_text())
 if pred:dt=gt.loadRes(pred)
 else:
  dt=COCO();dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]};dt.createIndex()
 ev=COCOeval(gt,dt,'bbox');ev.params.imgIds=report['completed_images'];ev.evaluate();ev.accumulate();ev.summarize()
 rows.append(dict(mode=mode,AP=float(ev.stats[0]),AP50=float(ev.stats[1]),AP75=float(ev.stats[2]),
                  AP_small=float(ev.stats[3]),AP_medium=float(ev.stats[4]),AP_large=float(ev.stats[5])))
(args.run/'map_results.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
