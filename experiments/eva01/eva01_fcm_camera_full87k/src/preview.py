"""동일 프레임의 검출 영상·데이터 크기·시간을 표시하는 루프백 미리보기."""
import json
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

HTML = '<!doctype html><html lang="ko"><meta charset="utf-8"><title>EVA FCM 카메라</title>\n<style>body{background:#14181f;color:#eef;font:16px system-ui;max-width:1000px;margin:24px auto;padding:12px}img{max-width:100%;background:#222}td{padding:8px;border-bottom:1px solid #394250}table{width:100%;border-collapse:collapse}small{color:#abc}a{color:#adf}</style>\n<h2>EVA-01 · 최종87k · 보드 FCM 압축 · 서버 객체 검출</h2>\n<p>카메라 최신 입력 → EVA 앞 4블록 → FENet → HM QP20 → 서버 DRNet·나머지 모델</p>\n<img id="view" alt="첫 결과 대기"><p id="state">모델 초기화·카메라 입력 대기</p><table id="stats"></table>\n<small>보드 입력은 336×336 직접 리사이즈 후 352 패딩입니다. 같은 처리 프레임의 영상과 수치를 함께 표시합니다.\n압축 크기는 HM만, 요청 크기는 JSON과 길이 필드를 포함합니다. 화면용 JPEG와 TCP·VPN 헤더는 별도입니다.\n읽기 완료→응답은 사용자 공간 기준이며 센서 E2E가 아닙니다. 첫 호출 포함, mAP·정식 성능 비교 아님.</small>\n<script>\nconst B=n=>`${n.toLocaleString()} B (${(n/1024).toFixed(2)} KiB)`, T=n=>`${n.toFixed(1)} ms`;\nasync function refresh(){try{\n const packet=await fetch(\'/snapshot.json\',{cache:\'no-store\'}).then(r=>{if(!r.ok)throw Error(r.status);return r.json()});\n if(!packet.jpeg){document.getElementById(\'state\').textContent=\'첫 결과 대기 중\';return;}\n const image=document.getElementById(\'view\');\n await new Promise((yes,no)=>{image.onload=yes;image.onerror=no;image.src=\'data:image/jpeg;base64,\'+packet.jpeg;});\n const s=packet.status;\n document.getElementById(\'state\').textContent=`입력 ID ${s.capture_id} / 처리 ${s.processed}장 / 탐지 ${s.detections}개 / 실행 처리율 ${s.loop_fps.toFixed(2)} FPS`;\n const rows=[[\'카메라 입력\',`1280×960 NV12 / ${B(s.camera_nv12_bytes)}`],[\'BGR 원시 이미지\',B(s.bgr_bytes)],\n [\'정규화 모델 입력\',`1×3×352×352 float32 / ${B(s.input_float32_bytes)}`],\n [\'EVA k4 특징\',`1×1408×22×22 float32 / ${B(s.k4_float32_bytes)}`],\n [\'FENet 출력\',`1×256×12×12 float32 / ${B(s.fenet_float32_bytes)}`],\n [\'HM 비트스트림\',B(s.payload_bytes)],[\'요청 데이터 (JSON·길이 포함)\',B(s.request_application_bytes)],\n [\'k4 float32 대비 HM 크기 감소\',s.payload_vs_k4_reduction_pct.toFixed(2)+\'%\'],\n [\'FENet float32 대비 HM 크기 감소\',s.payload_vs_fenet_reduction_pct.toFixed(2)+\'%\'],\n [\'전처리\',T(s.preprocess_ms)],[\'보드 추출·압축\',T(s.encode_ms)],[\'송신 시작→응답 (RTT)\',T(s.rtt_ms)],\n [\'서버 처리\',T(s.server_ms)],[\'통신·기타 잔여 시간\',T(s.transport_and_unmeasured_ms)],\n [\'선택 프레임 처리 시작→응답\',T(s.process_ms)],[\'사용자 공간 수신 완료→응답\',T(s.host_receive_to_result_ms)],\n [\'직전 선택 이후 건너뛴 입력\',s.skipped_before_selection],[\'표시용 JPEG (실험 payload와 별개)\',B(s.preview_bytes)]];\n const table=document.getElementById(\'stats\');table.replaceChildren();\n for(const row of rows){const tr=document.createElement(\'tr\');for(const v of row){const td=document.createElement(\'td\');td.textContent=v;tr.appendChild(td)}table.appendChild(tr)}\n}catch(e){document.getElementById(\'state\').textContent=\'연결 대기 또는 종료: \'+e.message}\nfinally{setTimeout(refresh,350)}}refresh();\n</script></html>'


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
