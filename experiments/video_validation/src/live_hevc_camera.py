"""실제 카메라 → 지속 HW HEVC → 서버 전체 YOLOX 탐지 → 미리보기."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import math
import subprocess
import threading
import time

import cv2
import numpy as np
from live_hevc_preview import Preview




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='/dev/video11')
    parser.add_argument('--seconds', type=float, default=60, help='0이면 Ctrl+C까지 실행')
    parser.add_argument('--preview-port', type=int, default=8080)
    parser.add_argument('--host', default='100.90.83.29')
    parser.add_argument('--port', type=int, default=9997)
    parser.add_argument('--bitrate', type=int, default=1000000)
    parser.add_argument('--gop', type=int, default=30)
    args = parser.parse_args()
    if args.seconds < 0 or not 1 <= args.preview_port <= 65535 or args.bitrate <= 0 or args.gop <= 0 or not 1 <= args.port <= 65535:
        parser.error('실행 시간 또는 포트 범위 오류')
    project = Path.home() / 'yolox_project'
    sys.path.insert(0, str(project / 'darknet53'))
    from replay_hevc_live_encode import Encoder, Gst
    from hevc_send import HevcLink
    Gst.init(None)
    subprocess.run(['v4l2-ctl', '-d', args.device,
                    '--set-fmt-video=width=1280,height=960,pixelformat=NV12'], check=True)
    fmt = subprocess.check_output(['v4l2-ctl', '-d', args.device, '--get-fmt-video'], text=True)
    print(fmt, flush=True)
    for pattern in (r'Width/Height\s*:\s*1280/960', r"Pixel Format\s*:\s*'NV12'",
                    r'Bytes per Line\s*:\s*1280\b', r'Size Image\s*:\s*1843200\b'):
        if not re.search(pattern, fmt):
            raise RuntimeError('카메라 해상도·형식·stride 확인 필요')
    out = project / 'experiments/video_validation/runs' / ('live_hevc_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('결과 폴더:', out, flush=True)
    lock = threading.Lock()
    latest = [None, 0, 0.0]
    ended = threading.Event()
    proc = preview = None
    link = encoder = None
    last_sample = None
    rows = []
    process_seconds = 0.0
    report = dict(state='running', mode='hevc', bitrate=args.bitrate, gop=args.gop, fps_metadata=1,
                  encoded_stream_policy='단일 인코더·단일 연결. 인코딩 전 최신 입력 선택, 생성된 AU는 생략 없이 순서대로 전송',
                  server_host=args.host, server_port=args.port,
                  policy='대기 입력은 최신 한 장만 유지', warmup=0,
                  note='카메라 연속 동작 확인. 보드 추론·FCM 없음. 첫 호출 지연 포함. NV12 변환부터 서버 결과 수신까지, 미리보기 제외. 센서 E2E/mAP 아님. HEVC는 원본 1280×960 BGR에서 인코딩. 코덱 FPS 메타데이터 1은 기존 설정이며 실제 카메라·전송 FPS가 아님. 스트림 파일 쓰기는 처리시간에서 제외, 실행 FPS에는 포함.')
    try:
        preview = Preview(args.preview_port)
        encoder = Encoder(args.bitrate, args.gop)
        link = HevcLink(args.host, args.port, timeout=30)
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
                converted = time.perf_counter()
                blob, pts = encoder.encode(image)
                edge = time.perf_counter()
                result = link.send(blob, frame_id=number)
                t3 = time.perf_counter()
                if result.get('frame_id') != number or result.get('error') or not isinstance(result.get('dets'), list):
                    raise RuntimeError('서버 응답 오류: ' + str(result))
                if result.get('mode') not in (None, 'hevc'):
                    raise RuntimeError('서버 HEVC 모드 불일치')
                for key in ('rtt_ms', 'server_ms'):
                    value = result.get(key)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        raise RuntimeError('서버 시간 값 오류: ' + key)
                if 'payload_bytes' in result and result['payload_bytes'] != len(blob):
                    raise RuntimeError('서버 수신 payload 크기 불일치')
                if result.get('decoded_index') != len(rows):
                    raise RuntimeError('서버 HEVC 디코딩 순번 불일치')
                dets = result['dets']
                for det in dets:
                    box = np.asarray(det.get('box'), dtype=np.float64)
                    if box.shape != (4,) or not np.isfinite(box).all():
                        raise RuntimeError('서버 박스 좌표 오류')
                row = dict(capture_id=number, pts=pts, decoded_index=result['decoded_index'],
                           frame_type=result.get('frame_type'), skipped_since_last=skipped, detections=len(dets),
                           convert_ms=(converted-t0)*1000, encode_ms=(edge-converted)*1000,
                           edge_ms=(edge-t0)*1000, process_ms=(t3-t0)*1000,
                           encode_to_result_ms=(t3-converted)*1000,
                           rtt_ms=result['rtt_ms'], server_ms=result['server_ms'],
                           network_residual_ms=result['rtt_ms']-result['server_ms'],
                           payload_bytes=len(blob), camera_bytes=len(data), bgr_bytes=image.nbytes,
                           reduced_nv12_pct=100*(1-len(blob)/len(data)),
                           reduced_bgr_pct=100*(1-len(blob)/image.nbytes),
                           server_payload_bytes=result.get('payload_bytes'), server_t=result.get('t', {}),
                           host_receive_to_result_ms=(t3-received)*1000)
                last_sample = (None, result)
                with (out / 'stream.hevc').open('ab') as stream:
                    stream.write(blob)
                rows.append(row)
                process_seconds += t3 - t0
                small = cv2.resize(image, (640, 480), interpolation=cv2.INTER_LINEAR)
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
                              mode='HW HEVC 전송 · 서버 전체 YOLOX', bitrate=args.bitrate, gop=args.gop,
                              preview_bytes=jpeg.nbytes,
                              processing_fps=len(rows)/process_seconds,
                              loop_fps=len(rows)/(time.perf_counter()-start))
                preview.publish(jpeg.tobytes(), status)
                if len(rows) == 1 or len(rows) % 10 == 0:
                    print(f"처리={len(rows)} 입력ID={number} 탐지={len(dets)} 처리시간={row['process_ms']:.1f}ms", flush=True)
            encoder.finish()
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
        if encoder is not None:
            encoder.close()
        if preview is not None:
            preview.close()
        if last_sample is not None:
            (out / 'last_result.json').write_text(json.dumps(last_sample[1], ensure_ascii=False, indent=2))
        report['processed_frames'] = len(rows)
        report['skipped_before_selected_frames'] = sum(r['skipped_since_last'] for r in rows)
        (out / 'frames.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print('종료:', report['state'], '/ 결과:', out, flush=True)


if __name__ == '__main__':
    main()
