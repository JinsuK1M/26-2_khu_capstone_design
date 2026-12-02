"""정답/FP32/NPU 사진 비교. 고정 5프레임 진단이며 전체 mAP가 아님."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from yolox_postprocess_fast import detect_fast
from visdrone_eval_utils import ground_truth, predictions, COCO_NAMES

MODEL_SHA = "7d52901298cd9a0f52e6d8abdf9de74fec2214701129ea7c530e8007d979a7c8"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def xyxy(box):
    x,y,w,h = box
    return [x,y,x+w,y+h]


def iou(a,b):
    x1,y1,x2,y2 = max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    return inter/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def panel(image,objects,title):
    result = image.copy()
    h,w = result.shape[:2]
    for item in objects:
        x1,y1,x2,y2 = np.rint(xyxy(item["bbox"])).astype(int)
        x1,x2 = np.clip([x1,x2],0,w-1)
        y1,y2 = np.clip([y1,y2],0,h-1)
        label = COCO_NAMES[item["category_id"]]
        if "score" in item:
            label += f" {item['score']:.2f}"
        cv2.rectangle(result,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)
        cv2.putText(result,label,(int(x1),max(12,int(y1)-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,0),1)
    cv2.rectangle(result,(0,0),(w,38),(0,0,0),-1)
    cv2.putText(result,title,(12,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--inputs",type=Path,default=root/"datasets/visdrone2019_pilot")
    p.add_argument("--view-conf",type=float,default=.1)
    args = p.parse_args()
    if not 0 < args.view_conf <= 1:
        p.error("view-conf는 0 초과 1 이하여야 합니다")
    source = args.inputs.expanduser().resolve()
    prior = args.run.expanduser().resolve()
    prior_report = json.loads((prior/"report.json").read_text())
    manifest_path = source/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if prior_report["state"]!="completed" or prior_report["model_sha256"]!=MODEL_SHA:
        raise ValueError("완료된 기존 NPU 평가 또는 모델 확인 필요")
    if prior_report["manifest_sha256"]!=digest(manifest_path) or prior_report["conf"]!=.001 or prior_report["nms"]!=.45:
        raise ValueError("기존 평가와 입력 또는 후처리 조건이 다릅니다")
    if prior_report["postprocess_sha256"]!=digest(Path(__file__).with_name("yolox_postprocess_fast.py")):
        raise ValueError("기존 후처리 코드와 다릅니다")
    if prior_report["annotation_sha256"]!=digest(source/"annotations"/(manifest["clip"]+".txt")):
        raise ValueError("기존 정답 파일과 다릅니다")
    all_frames = manifest["frames"]
    indexes = np.linspace(0,len(all_frames)-1,5).round().astype(int)
    frames = [all_frames[i] for i in indexes]
    expected = {f["frame_id"] for f in frames}
    stored = {}
    with (prior/"raw_detections.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["frame_id"] in expected:
                stored[item["frame_id"]] = item["detections"]
    if set(stored)!=expected:
        raise ValueError("선택한 프레임의 NPU 결과가 없습니다")
    gt,ignores,_ = ground_truth(source,manifest,frames)
    out = root/"runs"/("yolox_diagnosis_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    print("PyTorch 기준 모델 로딩 중...",flush=True)
    import torch
    import load_reference_logits as reference
    model = reference.model
    model.eval()
    result = dict(state="running",frame_ids=sorted(expected),view_conf=args.view_conf,
                  inference_conf=.001,nms=.45,prior_run=str(prior),manifest_sha256=digest(manifest_path),
                  checkpoint_sha256=reference.sha,frames=[],
                  note="영상 전체에서 균등 간격 5프레임을 사전 선택. 같은 입력/체크포인트/CPU sigmoid/NMS의 FP32와 저장된 NPU 결과 진단. 추가 학습·속도 측정·전체 mAP 아님. 그림은 view-conf 이상만 표시, 정답 대응 계산은 conf0.001 후보 사용.")
    print("진단 프레임:",sorted(expected),flush=True)
    try:
        for frame in frames:
            path = source/frame["file"]
            if digest(path)!=frame["sha256"]:
                raise ValueError("입력 해시 불일치")
            image = cv2.imread(str(path))
            if image is None or image.shape[:2]!=(frame["height"],frame["width"]):
                raise ValueError("입력 이미지 크기/읽기 오류")
            h,w = image.shape[:2]
            ratio = min(640/h,640/w)
            small = cv2.resize(image,(int(w*ratio),int(h*ratio)),interpolation=cv2.INTER_LINEAR)
            canvas = np.full((640,640,3),114,dtype=np.uint8)
            canvas[:small.shape[0],:small.shape[1]] = small
            tensor = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2,0,1)[None])).float()
            with torch.inference_mode():
                raw = model(tensor).cpu().numpy()
            cpu_raw = detect_fast(raw,ratio,conf=.001,nms=.45)
            cpu,_ = predictions(cpu_raw,frame,ignores[frame["frame_id"]])
            npu,_ = predictions(stored[frame["frame_id"]],frame,ignores[frame["frame_id"]])
            objects = [a for a in gt["annotations"] if a["image_id"]==frame["frame_id"]]
            comparisons = []
            for obj in objects:
                item = dict(category=COCO_NAMES[obj["category_id"]],bbox=obj["bbox"])
                for name,dets in [("pytorch",cpu),("npu",npu)]:
                    same = [d for d in dets if d["category_id"]==obj["category_id"]]
                    best = max(same,key=lambda d:iou(xyxy(obj["bbox"]),xyxy(d["bbox"])),default=None)
                    any_best = max(dets,key=lambda d:iou(xyxy(obj["bbox"]),xyxy(d["bbox"])),default=None)
                    item[name] = dict(best_same_class_iou=iou(xyxy(obj["bbox"]),xyxy(best["bbox"])) if best else 0,
                                      best_same_class_score=best["score"] if best else None,
                                      best_any_class=COCO_NAMES[any_best["category_id"]] if any_best else None,
                                      best_any_class_iou=iou(xyxy(obj["bbox"]),xyxy(any_best["bbox"])) if any_best else 0)
                comparisons.append(item)
            visible_cpu = [d for d in cpu if d["score"]>=args.view_conf]
            visible_npu = [d for d in npu if d["score"]>=args.view_conf]
            view = np.concatenate([panel(image,objects,"Ground truth (after ignore filter)"),
                                   panel(image,visible_cpu,f"PyTorch FP32 | conf >= {args.view_conf:g}"),
                                   panel(image,visible_npu,f"Board NPU | conf >= {args.view_conf:g}")],axis=1)
            if not cv2.imwrite(str(out/f"frame_{frame['frame_id']:06d}_comparison.jpg"),view):
                raise RuntimeError("비교 사진 저장 실패")
            record = dict(frame_id=frame["frame_id"],gt_count=len(objects),
                          gt_by_class=dict(Counter(COCO_NAMES[o["category_id"]] for o in objects)),
                          pytorch_candidates=len(cpu),npu_candidates=len(npu),
                          pytorch_visible=len(visible_cpu),npu_visible=len(visible_npu),
                          gt_diagnostics=comparisons,pytorch_predictions=cpu,npu_predictions=npu)
            result["frames"].append(record)
            print(f"frame={frame['frame_id']} 정답={len(objects)} | 표시 기준 PyTorch={len(visible_cpu)}, NPU={len(visible_npu)}",flush=True)
        result["state"] = "completed"
    except BaseException as error:
        result["state"] = "failed"
        result["error"] = repr(error)
        raise
    finally:
        (out/"diagnostics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print("상태:",result["state"],"저장:",out,flush=True)


if __name__=="__main__":
    main()
