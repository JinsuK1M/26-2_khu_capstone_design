"""가짜scp/ssh로맥런처설치·해시·순서·실패전달을검사.실제원격접속없음."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def test_install_and_failure_propagation(self):
        for fail_saved in (False,True):
            with self.subTest(fail_saved=fail_saved), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                local = root/'local'
                local.mkdir()
                fake = root/'bin'
                fake.mkdir()
                board = root/'board_home'
                (board/'yolox_project/experiments').mkdir(parents=True)
                previous=board/'yolox_project/experiments/eva01_fcm_network'
                # 실제 실패 당시와 같이통신도구5개만설치됐고보조코드는없는상태로시작.
                for name in ('README.txt','src/check_network.py','vendor/eva_send_test.py',
                             'vendor/eva_protocol.md','configs/provenance.json'):
                    dest=previous/name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes((ROOT/name).read_bytes())
                evidence=previous/'runs/saved_previous/report.json'
                evidence.parent.mkdir(parents=True)
                evidence.write_text('{"state":"completed","sentinel":"keep"}')
                calls = root/'calls.jsonl'
                for name in ('run_from_mac.sh','eva01_fcm_network_tools.tar.gz'):
                    shutil.copy(ROOT/name,local/name)
                scp = '''#!/usr/bin/env python3
import os,pathlib,shutil,sys
shutil.copyfile(sys.argv[-2],pathlib.Path(os.environ['EVA_FIXTURE_HOME'])/'yolox_project/experiments/eva01_fcm_network_tools.tar.gz')
'''
                ssh = '''#!/usr/bin/env python3
import json,os,pathlib,sys
from unittest import mock
command=sys.argv[-1]
home=pathlib.Path(os.environ['EVA_FIXTURE_HOME'])
if command.endswith('python -u -'):
    code=sys.stdin.read()
    with mock.patch('pathlib.Path.home',return_value=home),mock.patch('os.sync',create=True):
        exec(compile(code,'fixture_remote_install','exec'))
else:
    with open(os.environ['EVA_FIXTURE_CALLS'],'a') as f:f.write(json.dumps(command)+'\\n')
    if '--source saved ' in command and os.environ['EVA_FIXTURE_FAIL']=='1':sys.exit(31)
    print('[fixture only] remote inference not executed')
'''
                for name,data in [('scp',scp),('ssh',ssh)]:
                    path=fake/name
                    path.write_text(data)
                    path.chmod(0o755)
                env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH'],
                         EVA_FIXTURE_HOME=str(board),EVA_FIXTURE_CALLS=str(calls),
                         EVA_FIXTURE_FAIL='1' if fail_saved else '0')
                done=subprocess.run(['bash',str(local/'run_from_mac.sh')],env=env,capture_output=True,text=True,timeout=30)
                self.assertEqual(done.returncode,31 if fail_saved else 0,done.stdout+done.stderr)
                observed=[json.loads(s) for s in calls.read_text().splitlines()]
                self.assertEqual(len(observed),1 if fail_saved else 2)
                self.assertIn('--source saved ',observed[0])
                if not fail_saved:self.assertIn('--source board ',observed[1])
                installed=board/'yolox_project/experiments/eva01_fcm_network'
                self.assertEqual((installed/'src/check_network.py').read_bytes(),(ROOT/'src/check_network.py').read_bytes())
                helper=board/'yolox_project/experiments/eva01_fenet_scaled_rms_v1/src/check_board_encode_path.py'
                self.assertEqual(helper.read_bytes(),(ROOT.parent/'eva01_fenet_scaled_rms_v1/src/check_board_encode_path.py').read_bytes())
                self.assertEqual(json.loads(evidence.read_text())['sentinel'],'keep')


if __name__=='__main__':unittest.main()
