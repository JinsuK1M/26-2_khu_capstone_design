"""Loopback-only browser preview, accessed through SSH port forwarding."""
import json
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

HTML = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<title>Orange Pi YOLOv5n</title>
<style>body{background:#14181f;color:#eef;font:16px system-ui;max-width:1000px;margin:24px auto;padding:12px}
img{width:100%;background:#222}pre{white-space:pre-wrap}small{color:#abc}
table{width:100%;border-collapse:collapse;margin:18px 0}td,th{padding:8px;text-align:left;border-bottom:1px solid #394250}th{color:#abc}h3{margin-bottom:6px}</style>
<h2>Orange Pi 카메라 · YOLOv5n 보드 단독 탐지</h2>
<p>카메라 입력을 보드에서 탐지한 결과입니다. 최신 프레임을 우선 처리합니다.</p>
<img id="view" alt="첫 프레임 수신 대기"><p id="state">연결 중…</p>
<h3>Edge 데이터와 처리 상태</h3><table><tbody id="stats"></tbody></table>
<small>카메라·BGR·모델 입력 크기는 서로 다른 메모리 표현의 크기이며 합산 전송량이 아닙니다.
전체 모델 내부의 dark3 등 중간 특징은 현재 실행에서 꺼내지 않습니다.
처리시간은 NV12 변환부터 탐지 결과까지이며, 센서 촬영·표시용 JPEG·브라우저 지연은 제외합니다.
처리 FPS는 처리시간만, 실행 FPS는 미리보기 생성과 입력 대기를 포함합니다. 정식 성능 비교·mAP 측정 화면이 아닙니다.</small>
<script>
const bytes=n=>`${n.toLocaleString()} B (${(n/1024).toFixed(1)} KiB)`;
const ms=n=>`${n.toFixed(1)} ms`;
async function refresh(){try {
 const r=await fetch('/snapshot.json',{cache:'no-store'});
 const packet=await r.json(),s=packet.status;
 if(!packet.jpeg){document.getElementById('state').textContent='첫 프레임 대기 중';return;}
 const image=document.getElementById('view');
 // 이미지 디코딩 완료 후 같은 프레임의 수치를 함께 교체합니다.
 await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=reject;image.src='data:image/jpeg;base64,'+packet.jpeg;});
 document.getElementById('state').textContent=`입력 프레임 ID ${s.capture_id} / 처리 ${s.processed}장 / 탐지 ${s.detections}개`;
 const rows=[['실행 경로',s.mode],['특징 추출·전체 탐지 위치','Edge NPU + CPU 후처리'],
 ['카메라 원시 프레임',`${s.camera_shape} / ${s.camera_format} / ${bytes(s.camera_bytes)}`],
 ['변환 후 BGR 버퍼',bytes(s.bgr_bytes)],
 ['모델 입력',`${s.model_input_shape} / ${s.model_input_format} / ${bytes(s.model_input_bytes)}`],
 ['모델 최종 출력',`${s.output_shape} / ${s.output_dtype} / ${bytes(s.output_bytes)} (내부 중간 특징과 다름)`],
 ['FCM 압축 데이터·크기 감소율','해당 없음 (보드 단독)'],
 ['실험용 서버 전송·서버 처리','해당 없음 (보드 단독)'],
 ['화면 표시용 JPEG',bytes(s.preview_bytes)+' / 실험 전송량과 별개'],
 ['전처리 / NPU / 후처리',`${ms(s.preprocess_ms)} / ${ms(s.npu_ms)} / ${ms(s.postprocess_ms)}`],
 ['선택 프레임 처리시간',ms(s.process_ms)],
 ['호스트 프레임 수신 완료부터 결과까지',ms(s.host_receive_to_result_ms)+' / 센서 E2E 아님'],
 ['평균 처리 FPS / 실행 FPS',`${s.processing_fps.toFixed(2)} / ${s.loop_fps.toFixed(2)}`],
 ['직전 선택 프레임 이후 건너뛴 입력',s.skipped_since_last+'장']];
 const body=document.getElementById('stats');body.replaceChildren();
 for(const [key,value] of rows){const tr=document.createElement('tr');for(const v of [key,value]){const td=document.createElement('td');td.textContent=v;tr.appendChild(td);}body.appendChild(tr);}
} catch(e){document.getElementById('state').textContent='연결 끊김: '+e.message;}
finally{setTimeout(refresh,250);}
}refresh();
</script></html>'''


class Preview:
    def __init__(self, port):
        self.lock = threading.Lock()
        self.jpeg = None
        self.status = {'state': '카메라 프레임 대기'}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                with owner.lock:
                    jpeg, status = owner.jpeg, dict(owner.status)
                if self.path == '/':
                    data, kind, code = HTML.encode(), 'text/html; charset=utf-8', 200
                elif self.path == '/status.json':
                    data, kind, code = json.dumps(status, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 200
                elif self.path == '/snapshot.json':
                    packet = dict(status=status, jpeg=base64.b64encode(jpeg).decode('ascii') if jpeg else None)
                    data, kind, code = json.dumps(packet, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 200
                elif self.path == '/frame.jpg':
                    data, kind, code = (jpeg or b''), 'image/jpeg', (200 if jpeg else 503)
                else:
                    data, kind, code = b'Not found', 'text/plain', 404
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def publish(self, jpeg, status):
        with self.lock:
            self.jpeg, self.status = jpeg, status

    def close(self):
        self.server.shutdown()
        self.server.server_close()
