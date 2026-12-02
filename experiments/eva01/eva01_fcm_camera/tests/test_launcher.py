"""실제SSH없이설치묶음과루프백미리보기포트전달을검사한다."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class CameraLauncherTests(unittest.TestCase):
    def test_install_and_preview_forwarding(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            local=root/'local';local.mkdir()
            fake=root/'bin';fake.mkdir()
            board=root/'board'
            (board/'yolox_project/experiments').mkdir(parents=True)
            for name in ('run_from_mac.sh','eva01_fcm_camera_tools.tar.gz'):shutil.copy(ROOT/name,local/name)
            scripts={
                'scp':'''#!/usr/bin/env python3
import os,pathlib,shutil,sys
shutil.copyfile(sys.argv[-2],pathlib.Path(os.environ['EVA_FIXTURE_HOME'])/'yolox_project/experiments/eva01_fcm_camera_tools.tar.gz')
''',
                'ssh':'''#!/usr/bin/env python3
import os,pathlib,sys
from unittest import mock
home=pathlib.Path(os.environ['EVA_FIXTURE_HOME'])
if sys.argv[-1].endswith('python -u -'):
    with mock.patch('pathlib.Path.home',return_value=home),mock.patch('os.sync',create=True):exec(compile(sys.stdin.read(),'fixture_install','exec'))
else:
    assert '127.0.0.1:8086:127.0.0.1:8086' in sys.argv
    assert 'ExitOnForwardFailure=yes' in sys.argv
    assert '--seconds 60 --preview-port 8086' in sys.argv[-1]
    print('fixture only: camera command not executed')
'''}
            for name,data in scripts.items():
                p=fake/name;p.write_text(data);p.chmod(0o755)
            env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH'],EVA_FIXTURE_HOME=str(board))
            result=subprocess.run(['bash',str(local/'run_from_mac.sh')],env=env,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            installed=board/'yolox_project/experiments/eva01_fcm_camera'
            self.assertEqual((installed/'src/live_camera.py').read_bytes(),(ROOT/'src/live_camera.py').read_bytes())
            self.assertTrue((board/'yolox_project/experiments/eva01_fenet_scaled_rms_v1/src/check_board_encode_path.py').is_file())


if __name__=='__main__':unittest.main()
