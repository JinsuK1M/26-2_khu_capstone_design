"""실제 NV12 카메라 → 전체 YOLOv5n NPU → CPU 후처리 → SSH 브라우저 미리보기."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite
from yolov5_postprocess_fast import detect_fast
from live_yolov5n_preview import Preview

MODEL_SHA = '8fab35f36085a054303cc8c1a1a6a7067426fbe4c52ccd377a622ac128970fab'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='/dev/video11')
    parser.add_argument('--seconds', type=float, default=60, help='0이면 Ctrl+C까지 실행')
    parser.add_argument('--preview-port', type=int, default=8080)
    args = parser.parse_args()
    if args.seconds < 0 or not 1 <= args.preview_port <= 65535:
        parser.error('실행 시간 또는 포트 범위 오류')
    project = Path.home() / 'yolox_project'
    model = project / 'experiments/experiment2_yolov5n/models/yolov5n_logits_fp.rknn'
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA:
        raise RuntimeError('검증된 YOLOv5n 모델과 해시가 다릅니다.')
    headfile = project / 'experiments/experiment2_yolov5n/configs/detect_head.json'
    if hashlib.sha256(headfile.read_bytes()).hexdigest() != 'f2dd0b3b81b3c3c14241333826424fc7eaeafcf995d4a753d88d60f3de86d6f7':
        raise RuntimeError('탐지 설정 해시 불일치')
    head = json.loads(headfile.read_text())
    subprocess.run(['v4l2-ctl', '-d', args.device,
                    '--set-fmt-video=width=1280,height=960,pixelformat=NV12'], check=True)
    fmt = subprocess.check_output(['v4l2-ctl', '-d', args.device, '--get-fmt-video'], text=True)
    print(fmt, flush=True)
    for pattern in (r'Width/Height\s*:\s*1280/960', r"Pixel Format\s*:\s*'NV12'",
                    r'Bytes per Line\s*:\s*1280\b', r'Size Image\s*:\s*1843200\b'):
        if not re.search(pattern, fmt):
            raise RuntimeError('카메라 해상도·형식·stride 확인 필요')
    out = project / 'experiments/video_validation/runs' / ('live_yolov5n_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('결과 폴더:', out, flush=True)
    lock = threading.Lock()
    latest = [None, 0, 0.0]
    ended = threading.Event()
    proc = preview = None
    npu = RKNNLite()
    rows = []
    process_seconds = 0.0
    report = dict(state='running', model_sha256=MODEL_SHA,
                  head_config_sha256=hashlib.sha256(headfile.read_bytes()).hexdigest(),
                  preprocessing='RGB uint8, 비율 유지 640, 중앙 패딩114, /255는 RKNN', conf=.25, nms=.45,
                  policy='대기 입력은 최신 한 장만 유지', warmup=5,
                  note='연속 동작 확인. host_receive_to_result는 전체 프레임을 사용자 공간에서 읽은 시점부터이며 센서 E2E 아님. 화면용 JPEG·그리기·브라우저 지연 제외. mAP 아님.')
    try:
        if npu.load_rknn(str(model)) != 0 or npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError('NPU 초기화 실패')
        preview = Preview(args.preview_port)
        blank = np.full((1, 640, 640, 3), 114, np.uint8)
        for _ in range(5):
            raw = npu.inference(inputs=[blank], data_format=['nhwc'])
            if raw is None or len(raw) != 3:
                raise RuntimeError('워밍업 추론 실패')
            detect_fast(raw, head['anchors_pixels'], head['strides'], .5, (0, 80), conf=.25, nms=.45)
        with (out / 'capture.log').open('wb') as log:
            proc = subprocess.Popen(['v4l2-ctl', '-d', args.device, '--stream-mmap=4',
                                     '--stream-skip=10', '--stream-count=0', '--stream-to=-'],
                                    stdout=subprocess.PIPE, stderr=log, bufsize=0)

            def capture():
                try:
                    while True:
                        data = bytearray()
                        while len(data) < 1843200:
                            chunk = proc.stdout.read(1843200 - len(data))
                            if not chunk:
                                return
                            data.extend(chunk)
                        with lock:
                            latest[:] = [bytes(data), latest[1] + 1, time.perf_counter()]
                finally:
                    ended.set()

            reader = threading.Thread(target=capture, daemon=True)
            reader.start()
            start = last_new = time.perf_counter()
            seen = 0
            print(f'실행 시작. 미리보기 http://127.0.0.1:{args.preview_port} / Ctrl+C 종료', flush=True)
            while not args.seconds or time.perf_counter() - start < args.seconds:
                with lock:
                    data, number, received = latest
                if number == seen:
                    if ended.is_set() or time.perf_counter() - last_new > 15:
                        raise RuntimeError('카메라 새 프레임 없음. capture.log 확인')
                    time.sleep(.003)
                    continue
                last_new = time.perf_counter()
                skipped = number - seen - 1
                seen = number
                t0 = time.perf_counter()
                image = cv2.cvtColor(np.frombuffer(data, np.uint8).reshape(1440, 1280), cv2.COLOR_YUV2BGR_NV12)
                small = cv2.resize(image, (640, 480), interpolation=cv2.INTER_LINEAR)
                canvas = np.full((640, 640, 3), 114, np.uint8)
                canvas[80:560] = small
                tensor = np.ascontiguousarray(canvas[:, :, ::-1])[None]
                t1 = time.perf_counter()
                raw = npu.inference(inputs=[tensor], data_format=['nhwc'])
                t2 = time.perf_counter()
                if raw is None or len(raw) != 3:
                    raise RuntimeError('추론 실패')
                dets = detect_fast(raw, head['anchors_pixels'], head['strides'], .5, (0, 80), conf=.25, nms=.45)
                t3 = time.perf_counter()
                row = dict(capture_id=number, skipped_since_last=skipped, detections=len(dets),
                           preprocess_ms=(t1-t0)*1000, npu_ms=(t2-t1)*1000,
                           postprocess_ms=(t3-t2)*1000, process_ms=(t3-t0)*1000,
                           host_receive_to_result_ms=(t3-received)*1000)
                rows.append(row)
                process_seconds += t3 - t0
                # 표시용 영상만 축소. 탐지 좌표는 원본에서 미리보기 크기로 환산.
                for det in dets:
                    b = np.rint(np.asarray(det['box']) * .5).astype(int)
                    cv2.rectangle(small, tuple(b[:2]), tuple(b[2:]), (0,255,0), 2)
                    label = f"class {det['class_id']} {det['score']:.2f}"
                    cv2.putText(small, label, (int(b[0]), max(15,int(b[1])-4)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,255,0), 1)
                ok, jpeg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    raise RuntimeError('미리보기 JPEG 변환 실패')
                status = dict(processed=len(rows), **row,
                              mode='YOLOv5n 보드 단독',
                              camera_shape='1280 × 960', camera_format='NV12 uint8',
                              camera_bytes=len(data), bgr_bytes=image.nbytes,
                              model_input_shape='1 × 640 × 640 × 3',
                              model_input_format=str(tensor.dtype) + ' RGB / NHWC (/255는 RKNN에서 수행)',
                              model_input_bytes=canvas.nbytes,
                              output_shape=' + '.join(' × '.join(map(str, v.shape)) for v in raw),
                              output_dtype=str(raw[0].dtype), output_bytes=sum(v.nbytes for v in raw),
                              preview_bytes=jpeg.nbytes,
                              processing_fps=len(rows) / process_seconds,
                              loop_fps=len(rows) / (time.perf_counter() - start))
                preview.publish(jpeg.tobytes(), status)
                if len(rows) == 1 or len(rows) % 10 == 0:
                    print(f"처리={len(rows)} 입력ID={number} 탐지={len(dets)} 처리시간={row['process_ms']:.1f}ms", flush=True)
            report['state'] = 'completed'
    except KeyboardInterrupt:
        report['state'] = 'stopped_by_user'
    except BaseException as error:
        report.update(state='failed', error=repr(error))
        raise
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            reader.join(timeout=3)
            proc.stdout.close()
        npu.release()
        if preview is not None:
            preview.close()
        report['processed_frames'] = len(rows)
        report['skipped_before_selected_frames'] = sum(r['skipped_since_last'] for r in rows)
        (out / 'frames.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print('종료:', report['state'], '/ 결과:', out, flush=True)


if __name__ == '__main__':
    main()
