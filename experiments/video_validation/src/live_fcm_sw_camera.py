"""실제 카메라 → dark3/FENet NPU → SW FCM → 서버 탐지 → 미리보기."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import os
import tempfile
import struct
import subprocess
import threading
import time

import cv2
import numpy as np
import torch
from rknnlite.api import RKNNLite
from live_fcm_sw_preview import Preview




HM_OPTIONS = ['--RDOQ=0', '--RDOQTS=0', '--TransformSkip=0',
              '--TransformSkipFast=0', '--QuadtreeTUMaxDepthIntra=1', '--SAO=0']


def encode_hm(frame, hm_dir):
    if frame.shape != (320, 640) or not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1023:
        raise ValueError('HM 입력은 320×640, 0..1023이어야 합니다.')
    h, w = frame.shape
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source, output = folder / 'in.yuv', folder / 'out.bin'
        frame.astype('<u2').tofile(source)
        cmd = [str(hm_dir / 'bin/TAppEncoderStatic'),
               '-c', str(hm_dir / 'cfg/encoder_intra_main_rext.cfg'),
               '--Level=6.2', '--InputBitDepth=10', '--InternalBitDepth=10',
               '--InputChromaFormat=400', '--ConformanceWindowMode=1',
               '-i', str(source), '-f', '1', '-fr', '1', '-wdt', str(w), '-hgt', str(h),
               '-q', '20', '-b', str(output), *HM_OPTIONS]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError('HM 인코더 실패: ' + result.stdout[-1000:] + result.stderr[-1000:])
        bits = output.read_bytes()
        if not bits:
            raise RuntimeError('HM 비트스트림이 비어 있습니다.')
        return bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='/dev/video11')
    parser.add_argument('--seconds', type=float, default=60, help='0이면 Ctrl+C까지 실행')
    parser.add_argument('--preview-port', type=int, default=8080)
    parser.add_argument('--host', default='100.90.83.29')
    parser.add_argument('--port', type=int, default=9997)
    args = parser.parse_args()
    if args.seconds < 0 or not 1 <= args.preview_port <= 65535:
        parser.error('실행 시간 또는 포트 범위 오류')
    project = Path.home() / 'yolox_project'
    legacy = project / 'darknet53'
    bundle = project / 'fcm_l37/fcm_bundle'
    sys.path[:0] = [str(legacy), str(bundle), str(project / 'network_test')]
    from live_dark3_fcm_server import call_fenet_npu, validate_server_result
    from fcm_common import quantize_feature
    from board_send import ServerLink
    model = legacy / 'dark3_only/dark3_fp.rknn'
    fenet_model = bundle / 'fenet_npu_candidate/fenet_fp.rknn'
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    build = json.loads((fenet_model.parent / 'build.json').read_text())
    if sha(fenet_model) != build['rknn_sha256']:
        raise RuntimeError('FENet 모델 해시 불일치')
    model_hash = sha(model)
    hm_dir = Path(os.environ.get('FCM_HM_DIR', str(bundle / 'hm'))).expanduser()
    for path in (hm_dir / 'bin/TAppEncoderStatic', hm_dir / 'cfg/encoder_intra_main_rext.cfg'):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(4)
    subprocess.run(['v4l2-ctl', '-d', args.device,
                    '--set-fmt-video=width=1280,height=960,pixelformat=NV12'], check=True)
    fmt = subprocess.check_output(['v4l2-ctl', '-d', args.device, '--get-fmt-video'], text=True)
    print(fmt, flush=True)
    for pattern in (r'Width/Height\s*:\s*1280/960', r"Pixel Format\s*:\s*'NV12'",
                    r'Bytes per Line\s*:\s*1280\b', r'Size Image\s*:\s*1843200\b'):
        if not re.search(pattern, fmt):
            raise RuntimeError('카메라 해상도·형식·stride 확인 필요')
    out = project / 'experiments/video_validation/runs' / ('live_fcm_sw_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('결과 폴더:', out, flush=True)
    lock = threading.Lock()
    latest = [None, 0, 0.0]
    ended = threading.Event()
    proc = preview = None
    npu = RKNNLite()
    fenet = RKNNLite()
    link = None
    last_sample = None
    rows = []
    process_seconds = 0.0
    report = dict(state='running', model_sha256=model_hash, fenet_sha256=sha(fenet_model),
                  mode='fcm', qp=20, codec='HM combined4 10bit mono', hm_options=HM_OPTIONS,
                  server_host=args.host, server_port=args.port,
                  policy='대기 입력은 최신 한 장만 유지', warmup=0,
                  note='연속 동작 확인. 서버 conf/NMS는 이 코드에서 설정하지 않음. 첫 호출 지연 포함. 처리시간은 서버 결과 반환까지 포함. host_receive_to_result는 전체 프레임을 사용자 공간에서 읽은 시점부터이며 센서 E2E 아님. 화면용 JPEG·그리기·브라우저 지연 제외. mAP 아님.')
    try:
        if npu.load_rknn(str(model)) != 0 or npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError('NPU 초기화 실패')
        preview = Preview(args.preview_port)
        if fenet.load_rknn(str(fenet_model)) != 0 or fenet.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError('FENet 초기화 실패')
        link = ServerLink(args.host, args.port, timeout=30)
        link.base = {'mode': 'fcm', 'fcm': True, 'ratio': .5, 'qp': 20, 'hm': 'combined4'}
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
                canvas[:480] = small
                t1 = time.perf_counter()
                raw = npu.inference(inputs=[canvas[None]], data_format=['nhwc'])
                t2 = time.perf_counter()
                if raw is None or len(raw) != 1:
                    raise RuntimeError('추론 실패')
                if raw[0].shape != (1, 256, 80, 80):
                    raise RuntimeError('dark3 출력 형상 오류')
                dark3 = np.ascontiguousarray(raw[0], dtype=np.float32)
                if not np.isfinite(dark3).all():
                    raise RuntimeError('dark3 비유한 값')
                y = call_fenet_npu(fenet, torch.from_numpy(dark3))
                tf = time.perf_counter()
                if not torch.isfinite(y).all() or float(y.max()) <= float(y.min()):
                    raise RuntimeError('FENet 출력 오류')
                q = quantize_feature(y)
                tq = time.perf_counter()
                bits = encode_hm(q, hm_dir)
                tc = time.perf_counter()
                blob = struct.pack('<ddHHI', float(y.std()), float(y.mean()), 320, 640, len(bits)) + bits
                edge = time.perf_counter()
                result = link.send(blob, frame_id=number)
                t3 = time.perf_counter()
                validate_server_result(result, number)
                if result.get('mode') not in (None, 'fcm'):
                    raise RuntimeError('서버 SW FCM 모드 불일치')
                if 'payload_bytes' in result and result['payload_bytes'] != len(blob):
                    raise RuntimeError('서버 수신 payload 크기 불일치')
                dets = result['dets']
                for det in dets:
                    box = np.asarray(det.get('box'), dtype=np.float64)
                    if box.shape != (4,) or not np.isfinite(box).all():
                        raise RuntimeError('서버 박스 좌표 오류')
                row = dict(capture_id=number, skipped_since_last=skipped, detections=len(dets),
                           preprocess_ms=(t1-t0)*1000, npu_ms=(t2-t1)*1000,
                           fenet_ms=(tf-t2)*1000, quantize_ms=(tq-tf)*1000,
                           codec_ms=(tc-tq)*1000, edge_ms=(edge-t0)*1000,
                           process_ms=(t3-t0)*1000, rtt_ms=result['rtt_ms'],
                           server_ms=result['server_ms'],
                           network_residual_ms=result['rtt_ms']-result['server_ms'],
                           payload_bytes=len(blob), bitstream_bytes=len(bits), header_bytes=len(blob)-len(bits),
                           dark3_bytes=dark3.nbytes, fenet_bytes=y.numel()*y.element_size(),
                           reduced_pct=100*(1-len(blob)/dark3.nbytes),
                           server_payload_bytes=result.get('payload_bytes'),
                           server_t=result.get('t', {}),
                           host_receive_to_result_ms=(t3-received)*1000)
                last_sample = (blob, result)
                rows.append(row)
                process_seconds += t3 - t0
                # 표시용 영상만 축소. 탐지 좌표는 원본에서 미리보기 크기로 환산.
                for det in dets:
                    b = np.rint(np.asarray(det['box']) * .5).astype(int)
                    cv2.rectangle(small, tuple(b[:2]), tuple(b[2:]), (0,255,0), 2)
                    label = f"{det.get('cls', det.get('class_id', 'object'))} {float(det.get('conf', det.get('score', 0))):.2f}"
                    cv2.putText(small, label, (int(b[0]), max(15,int(b[1])-4)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,255,0), 1)
                ok, jpeg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    raise RuntimeError('미리보기 JPEG 변환 실패')
                status = dict(processed=len(rows), **row,
                              mode='SW FCM 오프로딩', camera_bytes=len(data),
                              model_input_bytes=canvas.nbytes,
                              preview_bytes=jpeg.nbytes,
                              processing_fps=len(rows)/process_seconds,
                              loop_fps=len(rows)/(time.perf_counter()-start))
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
        if link is not None:
            link.close()
        fenet.release()
        npu.release()
        if preview is not None:
            preview.close()
        if last_sample is not None:
            (out / 'last_payload.bin').write_bytes(last_sample[0])
            (out / 'last_result.json').write_text(json.dumps(last_sample[1], ensure_ascii=False, indent=2))
        report['processed_frames'] = len(rows)
        report['skipped_before_selected_frames'] = sum(r['skipped_since_last'] for r in rows)
        (out / 'frames.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print('종료:', report['state'], '/ 결과:', out, flush=True)


if __name__ == '__main__':
    main()
