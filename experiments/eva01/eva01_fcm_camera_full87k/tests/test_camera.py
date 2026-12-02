"""카메라·NPU·서버는모의객체,OpenCV전처리와프레임선택/응답연결은실행검사."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
spec=importlib.util.spec_from_file_location('live_camera_test',ROOT/'src/live_camera.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class CameraTests(unittest.TestCase):
    def test_preprocess_matches_existing_direct_resize_contract(self):
        frame=np.concatenate((np.full(1280*960,100,np.uint8),np.full(1280*480,128,np.uint8))).tobytes()
        image,x=m.preprocess(frame,cv2,np)
        self.assertEqual(image.shape,(960,1280,3))
        self.assertEqual(x.shape,(1,352,352,3))
        self.assertEqual(x.dtype,np.float32)
        self.assertTrue(x.flags.c_contiguous)
        ref=cv2.resize(image,(336,336),interpolation=cv2.INTER_LINEAR)[:,:,::-1].astype(np.float32)
        ref=(ref-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
        np.testing.assert_array_equal(x[0,:336,:336],ref)
        self.assertTrue((x[0,336:,:,:]==0).all())
        self.assertTrue((x[0,:,336:,:]==0).all())

    def test_latest_slot_and_truncated_frame(self):
        stream=io.BytesIO(b'a'*m.FRAME_BYTES+b'b'*m.FRAME_BYTES+b'bad')
        reader=m.LatestFrame(stream)
        reader.read()
        data,count,timestamp=reader.snapshot()
        self.assertEqual(count,2)
        self.assertEqual(data,b'b'*m.FRAME_BYTES)
        self.assertIsNotNone(reader.error)
        self.assertTrue(reader.ended.is_set())

    def test_camera_loop_preserves_ids_coordinates_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            shutil.copytree(ROOT/'vendor',root/'vendor')
            shutil.copytree(ROOT/'configs',root/'configs')
            shutil.copytree(ROOT/'src',root/'src')
            fixed=ROOT.parent/'eva01_fcm_network_full87k/runs/network_full_20261130_101524_42725/board_results'
            bits=(fixed/'stream.bin').read_bytes()
            meta=json.loads((fixed/'metadata.json').read_text())
            actual_module=m.module
            network=actual_module('network_fixture',ROOT/'vendor/check_network.py')
            calls=[]
            closed=[]
            class Encoder:
                def __init__(self,*args):self.record={'input_sha256':'reference_only'}
                def encode(self,number):
                    self.assert_input()
                    time.sleep(.01)
                    return bits,meta,10.0,'fixture HM'
                def assert_input(self):
                    assert self.inputs.shape==(1,352,352,3)
                    assert np.isfinite(self.inputs).all()
                def close(self):closed.append('encoder')
            network.BoardEncoder=Encoder
            class Link:
                def __init__(self,*args,**kwargs):pass
                def infer_fcm(self,bits,mean,std,number,**kw):
                    calls.append((number,kw))
                    return {'frame_id':number,'rtt_ms':1.0,'server_ms':.5,'t':{},
                            'dets':[{'cls':'bus','conf':.9,'box':[100,120,1000,900]}]}
                def close(self):closed.append('link')
            class Preview:
                def __init__(self,*args):self.published=[]
                def publish(self,jpeg,status):
                    assert jpeg[:2]==b'\xff\xd8'
                    assert status['capture_id']==calls[-1][0]
                def close(self):closed.append('preview')
            stop=threading.Event()
            frame=np.concatenate((np.full(1280*960,100,np.uint8),np.full(1280*480,128,np.uint8))).tobytes()
            class Pipe:
                def read(self,n):
                    if stop.wait(.004):return b''
                    return frame[:n]
                def close(self):closed.append('pipe')
            class Process:
                stdout=Pipe()
                def poll(self):return None
                def terminate(self):stop.set()
                def wait(self,**kwargs):return 0
                def kill(self):stop.set()
            def module(name,path):
                if name=='eva_network_camera':return network
                if name=='eva_camera_link':return types.SimpleNamespace(EvaLink=Link)
                if name=='eva_camera_preview':return types.SimpleNamespace(Preview=Preview)
                raise AssertionError(name)
            fmt="Width/Height : 1280/960\nPixel Format : 'NV12'\nBytes per Line : 1280\nSize Image : 1843200\n"
            with mock.patch.object(m,'ROOT',root),mock.patch.object(m,'module',side_effect=module), \
                 mock.patch.object(m.subprocess,'run'),mock.patch.object(m.subprocess,'check_output',return_value=fmt), \
                 mock.patch.object(m.subprocess,'Popen',return_value=Process()), \
                 mock.patch.object(sys,'argv',['live_camera.py','--seconds','.12']),contextlib.redirect_stdout(io.StringIO()):
                m.main()
            report=json.loads(next((root/'runs').glob('*/report.json')).read_text())
            self.assertEqual(report['state'],'completed')
            self.assertEqual(report['training_pair'],'L100_full87k')
            self.assertGreater(report['processed_frames'],0)
            self.assertEqual(report['processed_frames'],len(calls))
            self.assertIn('validated_reference_input_sha256',report['board'])
            self.assertNotIn('input_sha256',report['board'])
            self.assertTrue(all(kw['orig_hw']==[960,1280] and kw['input_hw']==[336,336] for _,kw in calls))
            self.assertEqual(sorted(closed),['encoder','link','pipe','preview'])


if __name__=='__main__':unittest.main()
