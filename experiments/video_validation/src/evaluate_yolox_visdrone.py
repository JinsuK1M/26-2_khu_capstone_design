"""고정된 VisDrone 입력 전체를 처리하여 보드 YOLOX의 박스 mAP 평가."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import cv2
import numpy as np
from rknnlite.api import RKNNLite
from check_yolox_visdrone import digest, MODEL_SHA
from yolox_postprocess_fast import detect_fast
from visdrone_eval_utils import ground_truth, predictions, score, VIS_TO_COCO


def main():
    # Fail before running inference if the evaluator dependency is missing.
    import pycocotools.cocoeval
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=root/"datasets/visdrone2019_pilot")
    parser.add_argument("--limit",type=int,default=0,help="0이면 전체 프레임")
    parser.add_argument("--model",type=Path,default=Path.home()/"yolox_project/experiments/experiment2_yolox_darknet53/models/yolox_darknet53_logits_fp.rknn")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit은 0 이상이어야 합니다")
    source = args.inputs.expanduser().resolve()
    manifest_path = source/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    frames = manifest["frames"][:args.limit or None]
    if not frames or (args.limit and len(frames) != args.limit):
        raise ValueError("입력 장수 확인 필요")
    model = args.model.expanduser().resolve()
    if digest(model) != MODEL_SHA:
        raise ValueError("모델 SHA256 불일치")
    for frame in frames:
        path = (source/frame["file"]).resolve()
        if not path.is_relative_to(source) or digest(path) != frame["sha256"]:
            raise ValueError(f"입력 경로 또는 SHA256 불일치: {path}")
    gt, ignores, gt_counts = ground_truth(source,manifest,frames)
    out = root/"runs"/("yolox_map_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    (out/"ground_truth_coco.json").write_text(json.dumps(gt,ensure_ascii=False))
    report = dict(state="running",mode="yolox_board_visdrone_subset",clip=manifest["clip"],
                  expected_images=len(frames),completed_images=0,frame_ids=[],
                  manifest_sha256=digest(manifest_path),model_sha256=MODEL_SHA,
                  postprocess_sha256=digest(Path(__file__).with_name("yolox_postprocess_fast.py")),
                  eval_utils_sha256=digest(Path(__file__).with_name("visdrone_eval_utils.py")),
                  annotation_sha256=digest(source/"annotations"/(manifest["clip"]+".txt")),
                  conf=.001,nms=.45,max_detections=[1,10,100],warmup=5,
                  npu_core="NPU_CORE_0",class_mapping=VIS_TO_COCO,
                  evaluated_categories=gt["categories"],ground_truth_counts=gt_counts,
                  ignore_policy="정답 score!=1·범주0·대응 불가 범주의 박스를 제외 영역으로 합침. 박스 면적의 50% 이상이 제외 영역 합집합에 포함되면 정답/예측에서 제외. 연속 좌표계 사용.",
                  note="지정 영상의 COCO 대응 클래스 부분집합, COCO bbox 평가. person은 pedestrian+people을 합침. VisDrone 공식 10종 점수가 아님. 2019/2018 공식 Matlab의 픽셀 반올림 방식과 다른 연속 좌표 제외 정책. 모든 선택 프레임을 생략 없이 처리. FPS·지연·센서 E2E 평가 아님.")
    npu = RKNNLite()
    accepted = []
    removed_counts = dict(outside_class_subset=0,ignored_or_invalid_box=0)

    def infer(frame):
        image = cv2.imread(str(source/frame["file"]))
        if image is None or image.shape[:2] != (frame["height"],frame["width"]):
            raise ValueError("입력 이미지 오류")
        h,w = image.shape[:2]
        ratio = min(640/h,640/w)
        small = cv2.resize(image,(int(w*ratio),int(h*ratio)),interpolation=cv2.INTER_LINEAR)
        canvas = np.full((640,640,3),114,dtype=np.uint8)
        canvas[:small.shape[0],:small.shape[1]] = small
        raw = npu.inference(inputs=[canvas[None]],data_format=["nhwc"])
        if raw is None or len(raw)!=1:
            raise RuntimeError("NPU 출력 실패")
        return detect_fast(raw[0],ratio,conf=.001,nms=.45)

    print("결과 폴더:",out,flush=True)
    print("평가 클래스:",[c["name"] for c in gt["categories"]],flush=True)
    try:
        if npu.load_rknn(str(model))!=0 or npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0)!=0:
            raise RuntimeError("NPU 초기화 실패")
        for _ in range(5):
            infer(frames[0])
        with (out/"raw_detections.jsonl").open("w",encoding="utf-8") as stream:
            for index,frame in enumerate(frames):
                dets = infer(frame)
                items,removed = predictions(dets,frame,ignores[frame["frame_id"]])
                accepted.extend(items)
                for key,value in removed.items():
                    removed_counts[key] += value
                stream.write(json.dumps(dict(frame_id=frame["frame_id"],detections=dets),ensure_ascii=False)+"\n")
                stream.flush()
                report["frame_ids"].append(frame["frame_id"])
                report["completed_images"] += 1
                if index==0 or (index+1)%25==0 or index+1==len(frames):
                    print(f"{index+1}/{len(frames)}: frame={frame['frame_id']} 평가 후보={len(items)}",flush=True)
        (out/"predictions_coco.json").write_text(json.dumps(accepted),encoding="utf-8")
        report["prediction_filter_counts"] = removed_counts
        report["metrics"] = score(gt,out/"predictions_coco.json")
        report["state"] = "completed"
    except BaseException as error:
        report["state"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        npu.release()
        (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in report.items() if k!="frame_ids"},ensure_ascii=False,indent=2),flush=True)
        print("저장:",out,flush=True)


if __name__=="__main__":
    main()
