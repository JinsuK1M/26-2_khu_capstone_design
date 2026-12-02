"""제공 비트스트림과 모의 서버로 요청·응답 및 오류 중단 검사. 실제 서버/NPU 아님."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import struct
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
spec = importlib.util.spec_from_file_location('network_check', ROOT/'src/check_network.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
GOLDEN = ROOT.parent/'eva01_fenet_L100_full_validation/bundle/bundle_fenet_L100_full/golden'


def exact(sock, n):
    buf = b''
    while len(buf) < n:
        part = sock.recv(n-len(buf))
        if not part:
            raise EOFError('모의 서버 요청 중단')
        buf += part
    return buf


def message(sock):
    n, = struct.unpack('>I', exact(sock,4))
    return exact(sock,n)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for name in ('vendor','configs','saved'):
            (self.root/name).mkdir()
        shutil.copy(ROOT/'vendor/eva_send_test.py',self.root/'vendor/eva_send_test.py')
        shutil.copy(ROOT/'configs/provenance.json',self.root/'configs/provenance.json')
        self.bits = (GOLDEN/'frame_0_qp20.bin').read_bytes()
        stats=json.loads((GOLDEN/'golden.json').read_text())['samples']['0']
        self.meta={'C':256,'H':12,'W':12,'frame_height':192,'frame_width':192,'bitdepth':10,'qp':20,'mean':stats['mean'],'std':stats['std'],'bitstream_bytes':len(self.bits)}
        (self.root/'saved/stream.bin').write_bytes(self.bits)
        (self.root/'saved/metadata.json').write_text(json.dumps(self.meta))
        self.patch_root = mock.patch.object(m,'ROOT',self.root)
        self.patch_root.start()

    def tearDown(self):
        self.patch_root.stop()
        self.temp.cleanup()

    def exercise(self, source='board', fault=None):
        client, server = socket.socketpair()
        client.settimeout(3)
        server.settimeout(3)
        class FixtureSocket:
            # socketpair는AF_UNIX이므로TCP_NODELAY만설정하지않고프레이밍I/O를검사한다.
            def setsockopt(self,*args):
                pass
            def sendall(self,data):
                return client.sendall(data)
            def recv(self,n):
                return client.recv(n)
            def close(self):
                return client.close()
        received, errors = [], []
        def serve():
            try:
                for i in range(3):
                    header = json.loads(message(server))
                    bits = message(server)
                    received.append((header,bits))
                    if fault == 'disconnect':
                        return
                    if fault == 'oversize':
                        server.sendall(struct.pack('>I',64*1024*1024+1))
                        return
                    r = {'frame_id':i,'server_ms':1.0,'dets':[{'cls':'bus','conf':.9,'box':[1,2,300,330]}], 't':{'drnet_ms':.2}}
                    if fault == 'frame_id':
                        r['frame_id'] = 99
                    if fault == 'server_error':
                        r['error'] = 'wrong DRNet'
                    data = json.dumps(r).encode()
                    wire = struct.pack('>I',len(data))+data
                    # TCP 계열 recv가 길이필드/본문을 나눠 돌려주는 상황 재현.
                    for start in range(0,len(wire),3):
                        server.sendall(wire[start:start+3])
                    if fault:
                        return
            except BaseException as e:
                errors.append(repr(e))
            finally:
                server.close()
        thread = threading.Thread(target=serve,daemon=True)
        thread.start()
        bits, meta = self.bits, self.meta
        class FakeEncoder:
            def __init__(self,folder,provenance):
                self.record = {'fixture_only':True}
            def encode(self,frame_id):
                return bits,copy.deepcopy(meta),.01,'fixture HM log'
            def close(self):
                pass
            def save_last_outputs(self):
                pass
        caught = None
        with mock.patch.object(socket,'create_connection',return_value=FixtureSocket()) as connect, \
             mock.patch.object(m,'BoardEncoder',FakeEncoder), \
             mock.patch.object(sys,'argv',['check_network.py','--source',source,'--repeat','3']), \
             contextlib.redirect_stdout(io.StringIO()):
            try:
                self.assertEqual(m.main(),0)
            except Exception as e:
                caught = e
            self.assertEqual(connect.call_count,1)
        thread.join(4)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors,[])
        report = json.loads(next((self.root/'runs').glob('*/report.json')).read_text())
        for i,(header,payload) in enumerate(received):
            self.assertEqual(header['frame_id'],i)
            self.assertEqual(header['mode'],'eva_fcm')
            self.assertEqual(header['latent_shape'],[1,256,12,12])
            self.assertEqual(header['mean'],meta['mean'])
            self.assertEqual(header['std'],meta['std'])
            self.assertEqual(header['input_hw'],[336,336])
            self.assertEqual(header['orig_hw'],[336,336])
            self.assertEqual(payload,bits)
        return report,received,caught

    def test_full87k_persistent_fragmented_wire(self):
        report,received,error = self.exercise()
        self.assertIsNone(error)
        self.assertEqual(report['state'],'completed')
        self.assertEqual(len(received),3)
        row = report['per_call'][0]
        self.assertEqual(row['payload_bytes'],6807)
        self.assertEqual(row['request_application_bytes'],6807+row['request_header_bytes']+8)
        self.assertIn('normalized_input_to_response_ms',row)
        self.assertEqual(report['training_pair'],'L100_full87k')

    def test_board_orchestration_with_fixture_encoder(self):
        report,received,error = self.exercise('board')
        self.assertIsNone(error)
        self.assertEqual(report['state'],'completed')
        self.assertEqual(len(received),3)
        self.assertIn('normalized_input_to_response_ms',report['per_call'][0])
        self.assertTrue(report['board']['fixture_only'])

    def test_failure_stops_and_preserves_report(self):
        for fault in ('frame_id','server_error','disconnect','oversize'):
            with self.subTest(fault=fault):
                shutil.rmtree(self.root/'runs',ignore_errors=True)
                report,received,error = self.exercise(fault=fault)
                self.assertIsNotNone(error)
                self.assertEqual(report['state'],'failed')
                self.assertEqual(report['completed_calls'],0)
                self.assertEqual(len(received),1)

    def test_invalid_statistics_rejected(self):
        for val in (float('nan'),float('inf'),0,-1,True):
            with self.subTest(val=val),self.assertRaises(ValueError):
                m.checked_meta(dict(self.meta,std=val))


if __name__ == '__main__':
    unittest.main()
