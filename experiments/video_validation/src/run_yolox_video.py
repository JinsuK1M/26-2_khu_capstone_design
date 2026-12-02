"""고정 FPS 연속 입력과 최신 프레임 선택을 측정. 센서 실시간 입력이나 mAP가 아님."""
import argparse
from bisect import bisect_right
from datetime import datetime
import json
import math
from pathlib import Path
import threading
from time import perf_counter

import cv2
import numpy as np
from rknnlite.api import RKNNLite
from check_yolox_visdrone import digest, MODEL_SHA
from yolox_postprocess_fast import detect_fast


def stats(values):
    return {name: float(fn(values)) for name, fn in (
        ("mean", np.mean), ("median", np.median),
        ("p95", lambda x: np.percentile(x, 95)))} if values else None


def make_preview(images, frames, results, fps, destination):
    """측정 종료 후 결과 생성 시각에 맞춰 입력 영상과 탐지 결과를 합칩니다."""
    # Preview construction happens after the timed experiment.
    h, w = images[0].shape[:2]
    scale = min(1.0, 1280 / w)
    width = int(w * scale) // 2 * 2
    height = int(h * scale) // 2 * 2
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        return False
    ready_times = [row["result_ready_s"] for row in results]
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    try:
        # One extra second holds the final input image to display the drained result.
        for index in range(len(images) + math.ceil(fps)):
            source_index = min(index, len(images) - 1)
            timestamp = index / fps
            view = images[source_index].copy()
            selected = bisect_right(ready_times, timestamp) - 1
            label = "No detection result yet"
            if selected >= 0:
                row = results[selected]
                age = max(0.0, timestamp - row["input_scheduled_s"])
                label = f"Result frame {row['frame_id']} | age {age:.2f}s"
                for det in row["detections"]:
                    x1, y1, x2, y2 = np.rint(det["box"]).astype(int)
                    x1, x2 = np.clip([x1, x2], 0, w - 1)
                    y1, y2 = np.clip([y1, y2], 0, h - 1)
                    cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    text = f"{names.get(det['class_id'], 'class'+str(det['class_id']))} {det['score']:.2f}"
                    cv2.putText(view, text, (int(x1), max(20, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            cv2.rectangle(view, (0, 0), (w, 78), (0, 0, 0), -1)
            cv2.putText(view, f"Input frame {frames[source_index]['frame_id']} | configured {fps:g} FPS", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            cv2.putText(view, label, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
            writer.write(cv2.resize(view, (width, height), interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
    return destination.exists() and destination.stat().st_size > 0


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=root / "datasets/visdrone2019_pilot")
    parser.add_argument("--input-fps", type=float, default=10)
    parser.add_argument("--limit", type=int, default=0, help="0이면 전체 프레임")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--model", type=Path, default=Path.home() / "yolox_project/experiments/experiment2_yolox_darknet53/models/yolox_darknet53_logits_fp.rknn")
    args = parser.parse_args()
    if not math.isfinite(args.input_fps) or args.input_fps <= 0 or args.limit < 0 or args.warmup < 0:
        parser.error("FPS는 양수, limit과 warmup은 0 이상이어야 합니다")
    source = args.inputs.expanduser().resolve()
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    frames = manifest["frames"][:args.limit or None]
    if not frames:
        raise ValueError("입력 없음")
    model = args.model.expanduser().resolve()
    if digest(model) != MODEL_SHA:
        raise ValueError("모델 SHA256 불일치")
    print("입력 이미지 사전 로딩 중. 파일 읽기는 측정에서 제외합니다.", flush=True)
    images = []
    for frame in frames:
        path = (source / frame["file"]).resolve()
        if not path.is_relative_to(source) or digest(path) != frame["sha256"]:
            raise ValueError(f"입력 경로 또는 SHA256 불일치: {path}")
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (frame["height"], frame["width"]):
            raise ValueError("입력 이미지 읽기/크기 오류")
        images.append(image)
    print(f"로딩 완료: {len(images)}장, 약 {sum(im.nbytes for im in images)/1024**3:.2f}GiB", flush=True)
    if len({im.shape for im in images}) != 1:
        raise ValueError("첫 연결 실험은 고정 해상도 시퀀스만 지원합니다")
    out = root / "runs" / ("yolox_video_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(state="running", mode="yolox_board_paced_latest", clip=manifest["clip"],
                  expected_input_frames=len(frames), configured_input_fps=args.input_fps,
                  native_fps=None, manifest_sha256=digest(manifest_path), model_sha256=MODEL_SHA,
                  postprocess_sha256=digest(Path(__file__).with_name("yolox_postprocess_fast.py")),
                  conf=.25, nms=.45, warmup=args.warmup, npu_core="NPU_CORE_0",
                  policy="최신 입력 한 장만 대기. 처리 중 새 입력이 오면 대기 중인 이전 입력을 교체. 마지막 대기 입력은 처리 후 종료.",
                  note="메모리에 미리 읽은 연속 이미지의 지정 FPS 입력 실험. 원본 FPS·카메라 촬영·센서 E2E·네트워크·FCM·mAP 측정이 아님. 미리보기는 측정 종료 후 생성하며 그리기·동영상 인코딩은 측정에 포함하지 않음.")
    print("결과 폴더:", out, flush=True)
    cond = threading.Condition()
    stop = threading.Event()
    shared = dict(slot=None, done=False, offered=0, overwritten=0, scheduler_skipped=0, error=None)
    results = []
    producer = None
    npu = RKNNLite()
    started = None

    def infer(image):
        t0 = perf_counter()
        h, w = image.shape[:2]
        ratio = min(640 / h, 640 / w)
        small = cv2.resize(image, (int(w*ratio), int(h*ratio)), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((640,640,3), 114, dtype=np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        t1 = perf_counter()
        raw = npu.inference(inputs=[canvas[None]], data_format=["nhwc"])
        t2 = perf_counter()
        if raw is None or len(raw) != 1:
            raise RuntimeError("NPU 출력 실패")
        dets = detect_fast(raw[0], ratio, conf=.25, nms=.45)
        t3 = perf_counter()
        return dets, dict(preprocess_ms=(t1-t0)*1000, npu_ms=(t2-t1)*1000,
                          postprocess_ms=(t3-t2)*1000, process_ms=(t3-t0)*1000), t0, t3

    def feed():
        index = 0
        try:
            while index < len(frames) and not stop.is_set():
                deadline = started + index / args.input_fps
                if stop.wait(max(0.0, deadline - perf_counter())):
                    break
                now = perf_counter()
                due = min(len(frames)-1, max(index, int((now-started)*args.input_fps)))
                with cond:
                    shared["scheduler_skipped"] += due - index
                    if shared["slot"] is not None:
                        shared["overwritten"] += 1
                    shared["slot"] = (due, now, started + due/args.input_fps)
                    shared["offered"] += 1
                    cond.notify_all()
                index = due + 1
        except BaseException as error:
            with cond:
                shared["error"] = repr(error)
        finally:
            with cond:
                shared["done"] = True
                cond.notify_all()

    try:
        if npu.load_rknn(str(model)) != 0 or npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError("NPU 모델 초기화 실패")
        for _ in range(args.warmup):
            infer(images[0])
        started = perf_counter()
        producer = threading.Thread(target=feed, daemon=True)
        producer.start()
        while True:
            with cond:
                cond.wait_for(lambda: shared["slot"] is not None or shared["done"])
                if shared["slot"] is None:
                    break
                index, arrived, scheduled = shared["slot"]
                shared["slot"] = None
            selected = perf_counter()
            dets, times, process_started, finished = infer(images[index])
            row = dict(frame_id=frames[index]["frame_id"], file=frames[index]["file"],
                       input_scheduled_s=scheduled-started, input_offered_s=arrived-started,
                       selected_s=selected-started, result_ready_s=finished-started,
                       scheduler_lateness_ms=(arrived-scheduled)*1000,
                       pending_wait_ms=(selected-arrived)*1000,
                       offered_to_result_ms=(finished-arrived)*1000,
                       scheduled_to_result_ms=(finished-scheduled)*1000,
                       detection_count=len(dets), detections=dets, **times)
            results.append(row)
            if len(results)==1 or len(results)%10==0:
                print(f"처리 {len(results)}장 / 입력 frame={row['frame_id']} | 처리={times['process_ms']:.1f}ms | 입력 제공~결과={row['offered_to_result_ms']:.1f}ms", flush=True)
        if shared["error"]:
            raise RuntimeError(shared["error"])
        accounted = len(results) + shared["overwritten"] + shared["scheduler_skipped"]
        if accounted != len(frames):
            raise RuntimeError(f"입력 프레임 집계 불일치: {accounted}/{len(frames)}")
        report["state"] = "completed"
    except BaseException as error:
        report["state"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        stop.set()
        if producer is not None:
            producer.join()
        npu.release()
        report.update(processed_frames=len(results), offered_frames=shared["offered"],
                      replaced_pending_frames=shared["overwritten"], scheduler_skipped_frames=shared["scheduler_skipped"],
                      configured_source_span_s=(len(frames)-1)/args.input_fps)
        if results:
            elapsed = results[-1]["result_ready_s"]
            report["elapsed_input_start_to_last_result_s"] = elapsed
            report["completed_results_fps"] = len(results)/elapsed
            report["processing_only_fps"] = len(results)*1000/sum(r["process_ms"] for r in results)
            report["measured"] = {key: stats([r[key] for r in results]) for key in (
                "preprocess_ms", "npu_ms", "postprocess_ms", "process_ms", "scheduler_lateness_ms",
                "pending_wait_ms", "offered_to_result_ms", "scheduled_to_result_ms")}
        (out/"results.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results),encoding="utf-8")
        (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
        print("저장:",out,flush=True)
    if report["state"]=="completed" and not args.no_preview:
        print("측정 종료. 확인용 영상 생성 중...",flush=True)
        try:
            report["preview_saved"] = make_preview(images,frames,results,args.input_fps,out/"preview.mp4")
        except Exception as error:
            report["preview_saved"] = False
            report["preview_error"] = repr(error)
        (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        print("확인용 영상:",out/"preview.mp4" if report["preview_saved"] else "생성 실패, 측정 JSON은 저장됨",flush=True)


if __name__=="__main__":
    main()
