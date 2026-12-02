"""NV12 카메라 → EVA k4/FENet/HM → TCP 서버 검출 → 같은 프레임 미리보기."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
FRAME_BYTES = 1843200


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class LatestFrame:
    """처리 대기 입력은 최신 한 장만 유지한다."""
    def __init__(self,stream):
        self.stream=stream
        self.lock=threading.Lock()
        self.latest=(None,0,0.0)
        self.ended=threading.Event()
        self.error=None
        self.thread=threading.Thread(target=self.read,daemon=True)

    def read(self):
        try:
            while True:
                data=bytearray()
                while len(data)<FRAME_BYTES:
                    part=self.stream.read(FRAME_BYTES-len(data))
                    if not part:
                        if data:self.error='카메라 프레임 도중 스트림이 끊겼습니다.'
                        return
                    data.extend(part)
                received=time.perf_counter()
                with self.lock:
                    self.latest=(bytes(data),self.latest[1]+1,received)
        except BaseException as error:
            self.error=repr(error)
        finally:
            self.ended.set()

    def snapshot(self):
        with self.lock:return self.latest


def preprocess(data,cv2,np):
    if len(data)!=FRAME_BYTES:raise ValueError('NV12 프레임 크기 오류')
    bgr=cv2.cvtColor(np.frombuffer(data,np.uint8).reshape(1440,1280),cv2.COLOR_YUV2BGR_NV12)
    small=cv2.resize(bgr,(336,336),interpolation=cv2.INTER_LINEAR)
    rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb=(rgb-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
    canvas=np.zeros((1,352,352,3),np.float32)
    canvas[0,:336,:336]=rgb
    if not np.isfinite(canvas).all():raise ValueError('정규화 입력이 유한하지 않습니다.')
    return bgr,np.ascontiguousarray(canvas)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',default=None)
    p.add_argument('--device',default='/dev/video11')
    p.add_argument('--host',default='100.90.83.29')
    p.add_argument('--port',type=int,default=9997)
    p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--preview-port',type=int,default=8087)
    args=p.parse_args()
    if not math.isfinite(args.seconds) or args.seconds<=0 or not 1<=args.preview_port<=65535 or not 1<=args.port<=65535:
        p.error('seconds>0, port=1~65535이어야 합니다.')
    if args.run_id is not None and (not args.run_id.startswith('camera_full_') or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in args.run_id)):
        p.error('잘못된 실행ID')
    out=ROOT/'runs'/(args.run_id or ('camera_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    out.mkdir(parents=True,exist_ok=args.run_id is not None)
    if (out/'report.json').exists():raise RuntimeError('기존 실행 결과를 덮어쓰지 않습니다.')
    print('결과 폴더:',out,flush=True)
    report={'state':'running','mode':'eva_fcm_camera','training_pair':'L100_full87k','qp':20,
            'device':args.device,'camera_hw':[960,1280],'camera_format':'NV12',
            'input_hw':[336,336],'canvas_hw':[352,352],'warmup':0,'duration_requested_s':args.seconds,
            'policy':'카메라는 계속 읽고 대기 입력은 최신 한 장만 유지. 요청은 순차 전송하고 응답 확인 후 다음 최신 입력 선택.',
            'note':'실제 카메라 연속 동작 확인. 사용자 공간의 프레임 읽기 완료 시각부터 계측. 센서 노출/드라이버 버퍼 시간 미포함. 첫 호출 포함. 그리기/JPEG/브라우저 지연은 처리시간 제외. mAP·정식 성능 비교 아님.',
            'preprocessing':'NV12→BGR→336x336 직접 리사이즈→RGB→평균/표준편차 정규화→오른쪽/아래 정규화0 패딩352. 앞부분/위치정보는 보드에서1회만 적용.',
            'server_ms_note':'정확한 서버 계측 경계·MPS 동기화는 미확인. RTT-server_ms는 통신 및 계측 밖 잔여시간.'}
    proc=reader=preview=encoder=link=caplog=None
    rows=[]
    started=None
    last_result=None
    last_jpeg=None
    n=None
    def stage(text):
        report['stage']=text
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print('[EVA 카메라]',text,flush=True)
    try:
        stage('배포 코드 검사·카메라 라이브러리 준비')
        deps=json.loads((ROOT/'configs/camera_dependencies.json').read_text())
        for file,key in [('check_network.py','network_module_sha256'),('eva_send_test.py','vendor_client_sha256')]:
            if hashlib.sha256((ROOT/'vendor'/file).read_bytes()).hexdigest()!=deps[key]:
                raise RuntimeError('기존 검증 코드와 해시 불일치: '+file)
        if hashlib.sha256((ROOT/'src/board_encoder.py').read_bytes()).hexdigest()!=deps['board_encoder_sha256']:
            raise RuntimeError('최종87k 보드 부호화 코드 해시 불일치')
        n=module('eva_network_camera',ROOT/'vendor/check_network.py')
        import cv2
        import numpy as np
        preview_module=module('eva_camera_preview',ROOT/'src/preview.py')
        stage('기존 모델·입력·코덱 검사와 NPU 초기화')
        provenance=json.loads((ROOT/'configs/provenance.json').read_text())
        encoder=n.BoardEncoder(out,provenance)
        record=dict(encoder.record)
        record['validated_reference_input_sha256']=record.pop('input_sha256')
        report['board']=record
        report['server_pair_note']='Server model version follows teammate confirmation; no mandatory DRNet hash echo in current wire protocol.'
        client=module('eva_camera_link',ROOT/'vendor/eva_send_test.py')
        client.recv_msg=n.bounded_receiver(client)
        stage('서버 TCP 연결: 최종 L100 8.7만 장 DRNet')
        link=client.EvaLink(args.host,args.port,timeout=120)
        stage('카메라1280x960 NV12 형식·stride 확인')
        subprocess.run(['v4l2-ctl','-d',args.device,'--set-fmt-video=width=1280,height=960,pixelformat=NV12'],check=True)
        fmt=subprocess.check_output(['v4l2-ctl','-d',args.device,'--get-fmt-video'],text=True)
        (out/'camera_format.txt').write_text(fmt)
        print(fmt,flush=True)
        for pat in (r'Width/Height\s*:\s*1280/960',r"Pixel Format\s*:\s*'NV12'",r'Bytes per Line\s*:\s*1280\b',r'Size Image\s*:\s*1843200\b'):
            if not re.search(pat,fmt):raise RuntimeError('카메라 형식이 기존 검증 규격과 다릅니다. camera_format.txt 확인')
        preview=preview_module.Preview(args.preview_port)
        caplog=(out/'capture.log').open('wb')
        proc=subprocess.Popen(['v4l2-ctl','-d',args.device,'--stream-mmap=4','--stream-skip=10',
                               '--stream-count=0','--stream-to=-'],stdout=subprocess.PIPE,stderr=caplog,bufsize=0)
        reader=LatestFrame(proc.stdout)
        started=last_new=time.perf_counter()
        reader.thread.start()
        seen=0
        stage('카메라 연속 처리 시작. 미리보기 http://127.0.0.1:'+str(args.preview_port))
        while time.perf_counter()-started<args.seconds:
            data,number,received=reader.snapshot()
            if reader.ended.is_set():raise RuntimeError('카메라 스트림 종료: '+str(reader.error or 'capture.log 확인'))
            if number==seen:
                if time.perf_counter()-last_new>15:raise RuntimeError('15초 동안 새 카메라 프레임 없음. capture.log 확인')
                time.sleep(.003)
                continue
            last_new=time.perf_counter()
            skipped=number-seen-1
            seen=number
            begin=time.perf_counter()
            image,encoder.inputs=preprocess(data,cv2,np)
            pre_end=time.perf_counter()
            bits,meta,encode_ms,hm_log=encoder.encode(number)
            n.checked_meta(meta)
            response=link.infer_fcm(bits,meta['mean'],meta['std'],number,input_hw=[336,336],orig_hw=list(image.shape[:2]),split_k=4,qp=20)
            received_result=time.perf_counter()
            response=n.checked_response(response,number)
            hdr={'mode':'eva_fcm','frame_id':number,'split_k':4,'latent_shape':[1,256,12,12],
                 'mean':float(meta['mean']),'std':float(meta['std']),'qp':20,
                 'input_hw':[336,336],'orig_hw':list(image.shape[:2])}
            row={'capture_id':number,'skipped_before_selection':skipped,'detections':len(response['dets']),
                 'preprocess_ms':(pre_end-begin)*1000,'encode_ms':encode_ms,
                 'rtt_ms':response['rtt_ms'],'server_ms':response['server_ms'],
                 'transport_and_unmeasured_ms':response['transport_and_unmeasured_ms'],
                 'process_ms':(received_result-begin)*1000,
                 'host_receive_to_result_ms':(received_result-received)*1000,
                 'selection_wait_ms':(begin-received)*1000,
                 'payload_bytes':len(bits),'request_application_bytes':len(bits)+len(json.dumps(hdr).encode())+8,
                 'camera_nv12_bytes':len(data),'bgr_bytes':image.nbytes,'input_float32_bytes':encoder.inputs.nbytes,
                 'k4_float32_bytes':2725888,'fenet_float32_bytes':147456,
                 'payload_vs_k4_reduction_pct':100*(1-len(bits)/2725888),
                 'payload_vs_fenet_reduction_pct':100*(1-len(bits)/147456),'server_t':response.get('t',{})}
            rows.append(row)
            last_result=response
            # 이후 그리기·JPEG·저장은 처리 시간에 포함하지 않는다.
            shown=cv2.resize(image,(640,480),interpolation=cv2.INTER_LINEAR)
            for det in response['dets']:
                box=np.rint(np.asarray(det['box'])*.5).astype(int)
                box[[0,2]]=np.clip(box[[0,2]],0,639)
                box[[1,3]]=np.clip(box[[1,3]],0,479)
                cv2.rectangle(shown,tuple(box[:2]),tuple(box[2:]),(0,255,0),2)
                cv2.putText(shown,det['cls']+' %.2f'%det['conf'],(int(box[0]),max(15,int(box[1])-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0),1)
            ok,jpeg=cv2.imencode('.jpg',shown,[cv2.IMWRITE_JPEG_QUALITY,80])
            if not ok:raise RuntimeError('미리보기 JPEG 생성 실패')
            last_jpeg=jpeg.tobytes()
            status=dict(row,processed=len(rows),loop_fps=len(rows)/(time.perf_counter()-started),
                        preview_bytes=len(last_jpeg),state='running')
            preview.publish(last_jpeg,status)
            n.save(out/'last_response.json',response)
            n.save(out/'last_metadata.json',meta)
            n.save(out/'frames.json',rows)
            (out/'last_hm_encode.log').write_text(hm_log)
            print('처리=%d 입력ID=%d 탐지=%d HM=%dB 처리=%.1fms 수신완료→응답=%.1fms'%
                  (len(rows),number,len(response['dets']),len(bits),row['process_ms'],row['host_receive_to_result_ms']),flush=True)
        if not rows:raise RuntimeError('처리 완료한 카메라 프레임이 없습니다.')
        report['state']='completed'
    except KeyboardInterrupt:
        report['state']='stopped_by_user'
    except BaseException as error:
        report.update(state='failed',error=repr(error))
        raise
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            if reader:reader.thread.join(timeout=3)
            proc.stdout.close()
        if caplog:caplog.close()
        if link:link.close()
        if encoder:encoder.close()
        if preview:preview.close()
        report['processed_frames']=len(rows)
        report['skipped_before_selected_frames']=sum(r['skipped_before_selection'] for r in rows)
        report['read_frames']=reader.snapshot()[1] if reader else 0
        report['unselected_read_frames']=report['read_frames']-len(rows)
        if started is not None:report['elapsed_processing_loop_and_shutdown_s']=time.perf_counter()-started
        if rows:
            import statistics
            report['medians']={key:statistics.median(r[key] for r in rows) for key in
                               ('preprocess_ms','encode_ms','rtt_ms','server_ms','process_ms','host_receive_to_result_ms','payload_bytes')}
        if last_jpeg:(out/'last_preview.jpg').write_bytes(last_jpeg)
        if n:
            n.save(out/'report.json',report)
            n.save(out/'frames.json',rows)
        else:(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print('종료:',report['state'],'처리:',len(rows),'결과:',out,flush=True)
        if report.get('medians'):print(json.dumps(report['medians'],ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
