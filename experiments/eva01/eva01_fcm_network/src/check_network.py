"""고정 사진 EVA FCM TCP 연결: 저장 비트스트림 또는 실제 보드 재부호화."""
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
EXPERIMENTS = Path.home() / 'yolox_project/experiments'
OLD = EXPERIMENTS / 'eva01_fenet_scaled_rms_v1'
SAVED = OLD / 'runs/board_encode_20261129_015932_330399'
STREAM_SHA = '06d2f6c29ab04a8f4d05a1925ecbdac9cb00ab591eb43bff51d7f7f8eb56d905'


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


class BoardEncoder:
    """검증한 기존 모델·입력·양자화·HM을 그대로 사용. 새 모델 변환 없음."""
    def __init__(self, folder, provenance):
        self.engines = []
        base = OLD / 'src/check_board_encode_path.py'
        if sha(base) != provenance['base_encoder_script_sha256']:
            raise RuntimeError('기존 검증 부호화 코드 해시 불일치. 파일을 덮어쓰지 말고 확인하세요.')
        b = self.base = load_module('validated_encoder', base)
        self.np = np = b.np
        self.folder = folder
        contract = json.loads((b.PREFIX / 'configs/contract.json').read_text())
        validation = json.loads((OLD / 'runs' / b.VALIDATED / 'report.json').read_text())
        if validation.get('state') != 'completed' or validation.get('provisional_numeric_screen_pass') is not True:
            raise RuntimeError('기존 보드 FENet 수치 검사 통과 기록이 없습니다.')
        models = [b.PREFIX / 'models/eva01_k4_352_fp.rknn', OLD / validation['candidate_rknn_file']]
        for path, expected in zip(models, (b.PREFIX_SHA, b.FENET_SHA)):
            if sha(path) != expected:
                raise RuntimeError('현재 L100 2만 장 검증 모델 해시 불일치: ' + str(path))
        source = b.PREFIX / 'inputs/input_nchw.npy'
        if sha(source) != contract['input_sha256']:
            raise RuntimeError('정규화 입력 버퍼 해시 불일치')
        x = np.load(source, allow_pickle=False)
        if x.shape != (1,3,352,352) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('검증 입력 형상/dtype/유한값 오류')
        self.inputs = np.ascontiguousarray(x.transpose(0,2,3,1))
        bundle = Path.home() / 'yolox_project/fcm_l37/fcm_bundle'
        common = bundle / 'fcm_common.py'
        hm = bundle / 'hm'
        self.encoder = hm / 'bin/TAppEncoderStatic'
        self.config = hm / 'cfg/encoder_intra_main_rext.cfg'
        for path, expected in ((common, '9460670f9c476b12bf082751c1e743f2eea997a3eaf45af67b2db8ed9704083c'),
                               (self.encoder, 'e66c479a4fdeae2c5bf82b177cdd6d2781107e8d550ce2805edb96a61caf714f'),
                               (self.config, '47fd69a48c0c3b69d5ea9ab28ddb755e384e17311b63512ca3ce844af5195e98')):
            if sha(path) != expected:
                raise RuntimeError('기존 양자화/HM 파일 해시 불일치: ' + str(path))
        # Torch 및 코덱을 먼저 import. RKNN 변환기는 import하지 않는다.
        import torch
        torch.set_num_threads(4)
        self.torch = torch
        self.quantize = load_module('eva_quantizer', common).quantize_feature
        from rknnlite.api import RKNNLite
        try:
            for path in models:
                engine = RKNNLite()
                self.engines.append(engine)
                if engine.load_rknn(str(path)) != 0 or engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
                    raise RuntimeError('보드 RKNN 초기화 실패')
        except BaseException:
            self.close()
            raise
        self.record = {'prefix_rknn_sha256':b.PREFIX_SHA, 'fenet_rknn_sha256':b.FENET_SHA,
                       'input_sha256':contract['input_sha256'], 'preprocessing':contract['preprocessing'],
                       'npu_core':'NPU_CORE_0'}

    def encode(self, frame_id):
        import subprocess
        np = self.np
        b = self.base
        start = time.perf_counter()
        feature = b.output_nchw(self.engines[0].inference(inputs=[self.inputs], data_format=['nhwc']), (1,1408,22,22))
        bridge = np.ascontiguousarray(feature.transpose(0,2,3,1))
        y = b.output_nchw(self.engines[1].inference(inputs=[bridge], data_format='nhwc'), (1,256,12,12))
        if y.max() <= y.min():
            raise RuntimeError('FENet이 상수를 출력했습니다.')
        latent = self.torch.from_numpy(y[0])
        std, mean = float(latent.std()), float(latent.mean())
        q = self.quantize(latent, n_bit=10)
        if q.shape != (192,192) or not np.isfinite(q).all() or q.min() < 0 or q.max() > 1023:
            raise ValueError('양자화 프레임 오류')
        raw = self.folder / 'input10.yuv'
        stream = self.folder / 'stream.bin'
        q.astype('<u2').tofile(raw)
        command = [str(self.encoder), '-c', str(self.config), '--Level=6.2', '--InputBitDepth=10',
                   '--InternalBitDepth=10', '--InputChromaFormat=400', '--ConformanceWindowMode=1',
                   '--IntraPeriod=1', '--GOPSize=1', '-i',str(raw),'-f','1','-fr','1',
                   '-wdt','192','-hgt','192','-q','20','-b',str(stream)]
        result = subprocess.run(command, cwd=self.folder, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise RuntimeError('HM 인코딩 실패: ' + result.stderr[-1000:] + result.stdout[-1000:])
        bits = stream.read_bytes()
        if not bits:
            raise RuntimeError('빈 비트스트림')
        meta = {'C':256, 'H':12, 'W':12, 'frame_height':192, 'frame_width':192,
                'bitdepth':10, 'qp':20, 'mean':mean, 'std':std, 'bitstream_bytes':len(bits)}
        checked_meta(meta)
        end = time.perf_counter()
        # 저장·로그는 위 encode 구간과 외부 전체 구간 밖에서 진행한다.
        return bits, meta, (end-start)*1000, result.stdout + '\n' + result.stderr

    def close(self):
        for engine in reversed(self.engines):
            engine.release()
        self.engines = []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', choices=['saved','board'], default='saved')
    p.add_argument('--host', default='100.90.83.29')
    p.add_argument('--port', type=int, default=9997)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--repeat', type=int, default=3)
    args = p.parse_args()
    if args.repeat < 1 or args.repeat > 100 or not math.isfinite(args.timeout) or args.timeout <= 0 or not 1 <= args.port <= 65535:
        p.error('repeat=1~100, timeout>0, port=1~65535이어야 합니다.')
    folder = ROOT / 'runs' / (args.source + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    report = {'state':'running', 'source':args.source, 'host':args.host, 'port':args.port,
              'training_pair':'L100_20k', 'qp':20, 'input_hw':[336,336], 'orig_hw':[336,336],
              'requested_calls':args.repeat, 'warmup':0, 'per_call':[],
              'scope':'동일 고정 사진 TCP 연결 확인. saved는 기존 비트스트림 재전송. board는 기존 정규화 입력부터 실제 k4/FENet/HM/송신/응답 수신까지. 워밍업 없음(첫 호출 포함). 파일읽기/촬영/전처리/초기화/결과그림/결과저장 제외. 센서 E2E/mAP/정식 성능 비교 아님.',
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
        if args.source == 'saved':
            bits = (SAVED/'stream.bin').read_bytes()
            if hashlib.sha256(bits).hexdigest() != STREAM_SHA:
                raise RuntimeError('검증된 QP20 비트스트림 해시 불일치')
            meta = checked_meta(json.loads((SAVED/'metadata.json').read_text()))
            if meta['bitstream_bytes'] != len(bits):
                raise ValueError('metadata 비트스트림 길이 불일치')
        vendor_module = load_module('server_eva_client',vendor)
        vendor_module.recv_msg = bounded_receiver(vendor_module)
        stage('서버 TCP 연결 (서버가 eva_fcm 및 L100 2만 장 DRNet으로 실행 중이어야 함)')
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
            save(folder/'report.json',report)
            print('frame=%d 탐지=%d payload=%dB RTT=%.2fms server=%.2fms%s' %
                  (frame_id,len(response['dets']),len(bits),response['rtt_ms'],response['server_ms'],
                   (' 입력버퍼→응답=%.2fms'%full_ms) if encoder else ''),flush=True)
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
