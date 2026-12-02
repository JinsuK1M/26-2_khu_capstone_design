"""최종87k 고정 사진 EVA FCM TCP 연결: 실제 보드 재부호화."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import struct

ROOT = Path(__file__).resolve().parents[1]
from board_encoder import BoardEncoder


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_meta(meta):
    for key, expected in {'C':256, 'H':12, 'W':12, 'frame_height':192,
                          'frame_width':192, 'bitdepth':10, 'qp':20}.items():
        if meta.get(key) != expected:
            raise ValueError('메타데이터 규격 불일치: ' + key)
    for key in ('mean', 'std'):
        if isinstance(meta[key], bool) or not isinstance(meta[key], (int, float)) or not math.isfinite(meta[key]):
            raise ValueError('통계 유한값 오류: ' + key)
    if meta['std'] <= 0:
        raise ValueError('std는 양수여야 합니다.')
    return meta


def checked_response(response, frame_id):
    if not isinstance(response, dict) or response.get('frame_id') != frame_id:
        raise ValueError('응답 frame_id가 요청과 다릅니다.')
    if response.get('error'):
        raise RuntimeError('서버 오류: ' + str(response['error']))
    for key in ('server_ms', 'rtt_ms'):
        v = response.get(key)
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0:
            raise ValueError('응답 시간 값 오류: ' + key)
    if not isinstance(response.get('dets'), list):
        raise ValueError('dets 목록이 없습니다.')
    for det in response['dets']:
        if not isinstance(det, dict) or not isinstance(det.get('cls'), str):
            raise ValueError('검출 클래스 오류')
        box = det.get('box')
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError('검출 박스 형상 오류')
        vals = box + [det.get('conf')]
        if any(isinstance(v, bool) or not isinstance(v, (float,int)) or not math.isfinite(v) for v in vals):
            raise ValueError('검출 수치 오류')
        if not 0 <= vals[-1] <= 1 or box[2] < box[0] or box[3] < box[1]:
            raise ValueError('검출 박스/점수 범위 오류')
    # 첨부 클라이언트의 net_ms는 순수 네트워크로 단정할 수 없어 명칭을 바꾼다.
    response.pop('net_ms', None)
    response['transport_and_unmeasured_ms'] = response['rtt_ms'] - response['server_ms']
    return response


def bounded_receiver(module):
    def recv_msg(sock):
        size, = struct.unpack('>I',module.recv_exact(sock,4))
        if not 0 < size <= 64*1024*1024:
            raise ValueError('서버 응답 메시지가 비었거나 64MiB 한도를 초과했습니다.')
        return module.recv_exact(sock,size)
    return recv_msg



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', default=None)
    p.add_argument('--source', choices=['board'], default='board')
    p.add_argument('--host', default='100.90.83.29')
    p.add_argument('--port', type=int, default=9997)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--repeat', type=int, default=3)
    args = p.parse_args()
    if args.repeat < 1 or args.repeat > 100 or not math.isfinite(args.timeout) or args.timeout <= 0 or not 1 <= args.port <= 65535:
        p.error('repeat=1~100, timeout>0, port=1~65535이어야 합니다.')
    if args.run_id is not None and (not args.run_id.startswith('network_full_') or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in args.run_id)):
        p.error('잘못된 실행 ID')
    folder = ROOT / 'runs' / (args.run_id or (args.source + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    folder.mkdir(parents=True, exist_ok=args.run_id is not None)
    if (folder/'report.json').exists():
        raise RuntimeError('기존 실행 결과가 있습니다. 덮어쓰지 않습니다.')
    report = {'state':'running', 'source':args.source, 'host':args.host, 'port':args.port,
              'training_pair':'L100_full87k', 'qp':20, 'input_hw':[336,336], 'orig_hw':[336,336],
              'requested_calls':args.repeat, 'warmup':0, 'per_call':[],
              'scope':'동일 고정 사진 TCP 연결 확인. 최종87k FENet으로 정규화 입력부터 실제 k4/FENet/HM/송신/응답 수신까지. 워밍업 없음(첫 호출 포함). 파일읽기/촬영/전처리/초기화/결과그림/결과저장 제외. 센서 E2E/mAP/정식 성능 비교 아님.',
              'time_note':'RTT-server_ms는 통신 및 서버 계측 밖 처리의 잔여값. 순수 네트워크 시간이 아님. 서버 측 server_ms의 정확한 시작/끝과 MPS 동기화는 미확인.',
              'coordinate_note':'고정 시험은 336×336 직접 리사이즈 좌표로 반환. 카메라 orig_hw를 재사용하지 않음.'}
    link = encoder = None
    def stage(value):
        report['stage'] = value
        save(folder/'report.json', report)
        print('[EVA TCP]',value,flush=True)
    print('결과 폴더:',folder,flush=True)
    try:
        stage('첨부 송신 코드 및 입력 검사')
        provenance = json.loads((ROOT/'configs/provenance.json').read_text())
        vendor = ROOT/'vendor/eva_send_test.py'
        if sha(vendor) != provenance['vendor_client_sha256']:
            raise RuntimeError('첨부 EvaLink 코드 해시 불일치')
        report['provenance'] = provenance
        report['server_pair_note'] = 'User reports final DRNet server is ready. Current protocol has no mandatory model hash echo; pair version is not independently authenticated.'
        vendor_module = load_module('server_eva_client',vendor)
        vendor_module.recv_msg = bounded_receiver(vendor_module)
        stage('서버 TCP 연결 (서버가 eva_fcm 및 최종 L100 8.7만 장 DRNet으로 실행 중이어야 함)')
        link = vendor_module.EvaLink(args.host,args.port,timeout=args.timeout)
        if args.source == 'board':
            stage('기존 검증 모델·입력·코덱 검사 및 NPU 초기화')
            encoder = BoardEncoder(folder,provenance)
            report['board'] = encoder.record
        stage('고정 사진 순차 요청. 하나의 TCP 연결 재사용')
        for frame_id in range(args.repeat):
            full_start = time.perf_counter()
            encode_ms = None
            if encoder:
                bits,meta,encode_ms,hm_log = encoder.encode(frame_id)
                checked_meta(meta)
            response = link.infer_fcm(bits,meta['mean'],meta['std'],frame_id,
                                      input_hw=[336,336],orig_hw=[336,336],split_k=4,qp=20)
            full_ms = (time.perf_counter()-full_start)*1000
            response = checked_response(response,frame_id)
            header = {'mode':'eva_fcm','frame_id':frame_id,'split_k':4,'latent_shape':[1,256,12,12],
                      'mean':float(meta['mean']),'std':float(meta['std']),'qp':20,
                      'input_hw':[336,336],'orig_hw':[336,336]}
            row = {'frame_id':frame_id, 'payload_bytes':len(bits), 'payload_sha256':hashlib.sha256(bits).hexdigest(),
                   'request_header_bytes':len(json.dumps(header).encode()),
                   'request_application_bytes':len(bits)+len(json.dumps(header).encode())+8,
                   'encode_ms':encode_ms,'rtt_ms':response['rtt_ms'],'server_ms':response['server_ms'],
                   'transport_and_unmeasured_ms':response['transport_and_unmeasured_ms'],
                   'detection_count':len(response['dets'])}
            if encoder:
                row['normalized_input_to_response_ms'] = full_ms
                (folder/('hm_encode_%03d.log'%frame_id)).write_text(hm_log)
            report['per_call'].append(row)
            save(folder/('response_%03d.json'%frame_id),response)
            save(folder/('metadata_%03d.json'%frame_id),meta)
            save(folder/'metadata.json',dict(meta,input_hw=[336,336],orig_hw=[336,336],split_k=4,training_pair='L100_full87k'))
            save(folder/'report.json',report)
            print('frame=%d 탐지=%d payload=%dB RTT=%.2fms server=%.2fms%s' %
                  (frame_id,len(response['dets']),len(bits),response['rtt_ms'],response['server_ms'],
                   (' 입력버퍼→응답=%.2fms'%full_ms) if encoder else ''),flush=True)
        if encoder:
            encoder.save_last_outputs()
        import statistics
        keys = ['rtt_ms','server_ms','transport_and_unmeasured_ms']
        if encoder:
            keys += ['encode_ms','normalized_input_to_response_ms']
        report.update(state='completed',completed_calls=len(report['per_call']),
                      medians={k:statistics.median(r[k] for r in report['per_call']) for k in keys},
                      payload_note='payload는 HM만. request_application_bytes는 JSON+두 길이필드 포함. TCP/VPN/패킷 헤더는 제외.')
        return 0
    except BaseException as error:
        report.update(state='failed',completed_calls=len(report['per_call']),error=repr(error))
        raise
    finally:
        if encoder:
            encoder.close()
        if link:
            link.close()
        save(folder/'report.json',report)
        print('상태:',report['state'],'결과:',folder,flush=True)
        if report.get('medians'):
            print(json.dumps(report['medians'],ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    sys.exit(main())
