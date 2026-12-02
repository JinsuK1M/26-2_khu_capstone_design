"""Loopback-only browser preview, accessed through SSH port forwarding."""
import json
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

HTML = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<title>Orange Pi SW FCM</title>
<style>body{background:#14181f;color:#eef;font:16px system-ui;max-width:1000px;margin:24px auto;padding:12px}
img{width:100%;background:#222}pre{white-space:pre-wrap}small{color:#abc}
table{width:100%;border-collapse:collapse;margin:18px 0}td,th{padding:8px;text-align:left;border-bottom:1px solid #394250}th{color:#abc}h3{margin-bottom:6px}</style>
<h2>Orange Pi · SW FCM · 서버 탐지</h2>
<p>HM combined4 / QP20 / 10bit 단색. 보드에서 특징을 압축하고 서버에서 복원·탐지합니다. 최신 프레임을 우선 처리합니다.</p>
<img id="view" alt="첫 프레임 수신 대기"><p id="state">연결 중…</p>
<h3>Edge 데이터와 처리 상태</h3><table><tbody id="stats"></tbody></table>
<small>크기 감소율은 dark3 float32 메모리 크기 대비 FCM payload 기준입니다.
TCP 요청 JSON·길이 필드·VPN·패킷 헤더는 payload에 포함하지 않습니다.
처리시간에는 서버 결과 반환까지 포함하며 미리보기 그리기·JPEG·브라우저 지연은 제외합니다.
서버 처리 범위는 복원·탐지이며 응답 직렬화·전송은 제외합니다. 첫 호출 지연 포함, 정식 성능 비교·mAP 아님.</small>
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
 const rows=[['실행 경로',s.mode],['입력 프레임 ID',s.capture_id],
 ['카메라 NV12 입력', '1280 × 960 / '+bytes(s.camera_bytes)],
 ['모델 입력', '640 × 640 × 3 BGR uint8 / '+bytes(s.model_input_bytes)],
 ['Edge dark3 원본', '1 × 256 × 80 × 80 float32 / '+bytes(s.dark3_bytes)],
 ['Edge FENet 출력', '128 × 40 × 40 float32 / '+bytes(s.fenet_bytes)],
 ['HM combined4 압축 비트스트림',bytes(s.bitstream_bytes)],['FCM 헤더',bytes(s.header_bytes)],
 ['전송 payload (비트스트림 + FCM 헤더)',bytes(s.payload_bytes)],
 ['dark3 대비 payload 크기 감소율',s.reduced_pct.toFixed(2)+'%'],
 ['서버 확인 수신 payload',s.server_payload_bytes==null?'서버에서 크기를 반환하지 않음':bytes(s.server_payload_bytes)],
 ['서버 복원 특징', '프로토콜상 1 × 256 × 80 × 80 float32 (보드 직접 관측 아님)'],
 ['전처리 / dark3 / FENet',`${ms(s.preprocess_ms)} / ${ms(s.npu_ms)} / ${ms(s.fenet_ms)}`],
 ['양자화 / HM 코덱',`${ms(s.quantize_ms)} / ${ms(s.codec_ms)}`],
 ['Edge 처리시간',ms(s.edge_ms)],['서버 처리시간',ms(s.server_ms)],
 ['전송 시작부터 응답까지',ms(s.rtt_ms)],
 ['왕복 − 서버 처리',ms(s.network_residual_ms)+' (통신·직렬화 등 잔여 시간)'],
 ['선택 프레임 처리 시작부터 결과까지',ms(s.process_ms)],
 ['호스트 수신 완료부터 결과까지',ms(s.host_receive_to_result_ms)+' / 센서 E2E 아님'],
 ['평균 처리 FPS / 실행 FPS',`${s.processing_fps.toFixed(2)} / ${s.loop_fps.toFixed(2)}`],
 ['화면 표시용 JPEG',bytes(s.preview_bytes)+' / 실험 payload와 별개']];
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
