"""VisDrone 입력 연결 확인. 원래 실험의 모델을 읽고 별도 폴더에 결과 저장."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from rknnlite.api import RKNNLite
from yolox_postprocess_fast import detect_fast

MODEL_SHA = "7d52901298cd9a0f52e6d8abdf9de74fec2214701129ea7c530e8007d979a7c8"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=root / "datasets/visdrone2019_pilot")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", type=Path, default=Path.home() / "yolox_project/experiments/experiment2_yolox_darknet53/models/yolox_darknet53_logits_fp.rknn")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("limit은 양수여야 합니다")
    source = args.inputs.expanduser().resolve()
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    frames = manifest["frames"][:args.limit]
    if len(frames) != args.limit:
        raise ValueError("요청한 장수보다 입력 프레임이 적습니다")
    model = args.model.expanduser().resolve()
    if digest(model) != MODEL_SHA:
        raise ValueError("기존 YOLOX 모델과 SHA256이 다릅니다")
    for frame in frames:
        path = (source / frame["file"]).resolve()
        if not path.is_relative_to(source) or digest(path) != frame["sha256"]:
            raise ValueError(f"입력 파일 경로 또는 해시 불일치: {path}")
    out = root / "runs" / ("yolox_input_check_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(state="running", clip=manifest["clip"], expected_frames=len(frames),
                  manifest_sha256=digest(manifest_path), model_sha256=MODEL_SHA,
                  postprocess_sha256=digest(Path(__file__).with_name("yolox_postprocess_fast.py")),
                  conf=0.25, nms=0.45, npu_core="NPU_CORE_0", warmup=5,
                  note="입력 연결 확인만 수행. 입력 FPS 제어·프레임 생략·mAP·센서 E2E 측정이 아닙니다. 파일 읽기·그림 저장은 처리 시간에서 제외합니다.", frames=[])
    npu = RKNNLite()

    def load(frame):
        image = cv2.imread(str(source / frame["file"]))
        if image is None or image.shape[:2] != (frame["height"], frame["width"]):
            raise ValueError("이미지 크기 또는 읽기 오류")
        return image

    def process(image):
        t0 = perf_counter()
        h, w = image.shape[:2]
        ratio = min(640 / h, 640 / w)
        small = cv2.resize(image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        t1 = perf_counter()
        raw = npu.inference(inputs=[canvas[None]], data_format=["nhwc"])
        t2 = perf_counter()
        if raw is None or len(raw) != 1:
            raise RuntimeError("NPU 출력 오류")
        detections = detect_fast(raw[0], ratio, conf=0.25, nms=0.45)
        t3 = perf_counter()
        return detections, dict(preprocess_ms=(t1-t0)*1000, npu_ms=(t2-t1)*1000,
                                postprocess_ms=(t3-t2)*1000, total_ms=(t3-t0)*1000)

    print("결과 폴더:", out, flush=True)
    try:
        if npu.load_rknn(str(model)) != 0:
            raise RuntimeError("모델 로딩 실패")
        if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError("NPU 초기화 실패")
        first = load(frames[0])
        for _ in range(5):
            process(first)
        with (out / "detections.jsonl").open("w", encoding="utf-8") as stream:
            for index, frame in enumerate(frames):
                image = load(frame)
                detections, timing = process(image)
                row = dict(frame_id=frame["frame_id"], file=frame["file"], detection_count=len(detections), **timing)
                report["frames"].append(row)
                stream.write(json.dumps(dict(**row, detections=detections), ensure_ascii=False) + "\n")
                stream.flush()
                if index in {0, len(frames)//2, len(frames)-1}:
                    view = image.copy()
                    for det in detections:
                        x1, y1, x2, y2 = np.rint(det["box"]).astype(int)
                        cv2.rectangle(view, (x1,y1), (x2,y2), (0,255,0), 2)
                        label = f"COCO {det['class_id']} {det['score']:.2f}"
                        cv2.putText(view, label, (max(0,x1), max(16,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 1)
                    if not cv2.imwrite(str(out / f"frame_{frame['frame_id']:06d}_boxes.jpg"), view):
                        raise RuntimeError("미리보기 저장 실패")
                print(f"{index+1}/{len(frames)}: frame={frame['frame_id']} 탐지={len(detections)} 처리={timing['total_ms']:.1f}ms", flush=True)
        report["state"] = "completed"
    except BaseException as error:
        report["state"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        npu.release()
        report["completed_frames"] = len(report["frames"])
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("저장:", out, flush=True)
        print("상태:", report["state"], "완료:", report["completed_frames"], flush=True)


if __name__ == "__main__":
    main()
