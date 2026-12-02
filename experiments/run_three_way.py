"""저장60장: 두 보드 모델과 HW FCM을 순서 교대하여 각3회 비교."""
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import run_alternating_models as common

ROOT = Path(__file__).resolve().parent
EDGE = ROOT.parent / 'darknet53'
HOST, PORT = '100.90.83.29', 9997
ORDER = ['yolox', 'yolov5n', 'fcm_hw', 'yolov5n', 'fcm_hw', 'yolox', 'fcm_hw', 'yolox', 'yolov5n']


def main():
    inputs = EDGE / 'replay_inputs/20261105-213322-017934'
    manifest = inputs / 'manifest.json'
    if common.sha(manifest) != common.MANIFEST:
        raise ValueError('입력 manifest 불일치')
    frames = json.loads(manifest.read_text())['frames']
    if len(frames) != 60:
        raise ValueError('60장 입력 필요')
    expected = [(f['frame_id'], f['file'], f['sha256']) for f in frames]
    for f in frames:
        path = (inputs / f['file']).resolve()
        if not path.is_relative_to(inputs.resolve()) or common.sha(path) != f['sha256']:
            raise ValueError('입력 파일 해시/경로 불일치')
    for c in common.MODELS.values():
        base = ROOT / c['directory']
        if common.sha(base / c['model']) != c['model_sha'] or common.sha(base / 'src' / c['post']) != c['post_sha']:
            raise ValueError('보드 모델/후처리 버전 불일치')
    with socket.create_connection((HOST, PORT), timeout=10):
        pass
    sys.path.insert(0, str(EDGE))
    from compare_bandwidth import tc, qdiscs, shape, restore
    subprocess.run(['sudo', '-v'], check=True)
    original = qdiscs()
    if len(original) != 1 or original[0].get('kind') != 'fq_codel':
        raise RuntimeError('기본 fq_codel 상태에서 시작해야 합니다')
    filters = tc('filter', 'show', 'dev', 'tailscale0', capture=True)
    if filters.strip():
        raise RuntimeError('기존 필터가 있어 중단합니다')
    route = subprocess.check_output(['ip', 'route', 'get', HOST], text=True)
    if 'dev tailscale0' not in route:
        raise RuntimeError('서버 경로가 tailscale0가 아닙니다')
    out = ROOT / 'three_way_runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report = dict(state='running', order=ORDER, runs=[], summary={}, original_qdisc=original,
                  manifest_sha256=common.MANIFEST, upload_mbps=5, warmup=5,
                  note='각 경로3회/60장. 파일읽기 제외, 전처리부터 최종 결과 확보까지. FCM은 응답 수신 포함. 처리율=60/프레임 처리시간 합. 센서 E2E/mAP 아님. 대역폭 상한은 서버 TCP 업로드만 적용; burst16KiB latency5s.')
    common.write(out / 'report.json', report)
    print('통합 결과 폴더:', out, flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    try:
        for i, name in enumerate(ORDER, 1):
            if name == 'fcm_hw':
                shape('5', HOST, PORT)
                base, pattern = EDGE, 'replay_fcm_hw_server_runs/*'
                worker = EDGE / 'replay_fcm_hw_server.py'
                command = [sys.executable, '-u', str(worker), '--inputs', str(inputs), '--host', HOST, '--port', str(PORT), '--warmup', '5']
            else:
                restore()
                c = common.MODELS[name]
                base = ROOT / c['directory']
                pattern = 'runs/replay60_fast_*'
                worker = base / 'src/replay_board_60_fast.py'
                command = [sys.executable, '-u', str(worker), '--inputs', str(inputs), '--warmup', '5']
            before = set(base.glob(pattern))
            entry = dict(sequence=i, model=name, before=common.snapshot(), worker_sha256=common.sha(worker))
            report['runs'].append(entry)
            log = out / f'{i:02d}_{name}.log'
            (out / f'{i:02d}_qdisc_before.txt').write_text(tc('-s', 'qdisc', 'show', 'dev', 'tailscale0', capture=True))
            (out / f'{i:02d}_filters.txt').write_text(tc('filter', 'show', 'dev', 'tailscale0', capture=True))
            print(f'[{i}/9] {name} 측정 중', flush=True)
            with log.open('w') as stream:
                subprocess.run(command, cwd=base, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600)
            entry['after'] = common.snapshot()
            created = set(base.glob(pattern)) - before
            if len(created) != 1:
                raise RuntimeError('결과 폴더 식별 실패: 동시 실행 금지')
            run = created.pop()
            result = json.loads((run / 'report.json').read_text())
            if name == 'fcm_hw':
                for key, value in dict(state='completed', expected_frames=60, completed_frames=60, mode='fcm_hw_v1', qp=20, manifest_sha256=common.MANIFEST).items():
                    if result.get(key) != value:
                        raise ValueError(f'FCM 조건 불일치: {key}')
                if len(result.get('warmups', [])) != 5:
                    raise ValueError('FCM 워밍업 불일치')
                with (run / 'frames.csv').open() as f:
                    rows = list(csv.DictReader(f))
                if [(int(r['frame_id']), r['file'], r['sha256']) for r in rows] != expected:
                    raise ValueError('FCM 입력 순서/해시 불일치')
                durations = [float(r['e2e_ms']) for r in rows]
                timing = result['measured']['e2e_ms']
                fps = 60000 / sum(durations)
                entry['measured'] = result['measured']
            else:
                common.validate(result, common.MODELS[name])
                timing = result['measured']['total_ms']
                fps = result['processing_fps']
            entry.update(run_directory=str(run), median_ms=timing['median'], p95_ms=timing['p95'], mean_ms=timing['mean'], processing_fps=fps)
            (out / f'{i:02d}_qdisc_after.txt').write_text(tc('-s', 'qdisc', 'show', 'dev', 'tailscale0', capture=True))
            common.write(out / 'report.json', report)
            print(f'  중앙값={entry["median_ms"]:.2f}ms p95={entry["p95_ms"]:.2f}ms 처리율={fps:.2f}fps', flush=True)
        for name in ('yolox', 'yolov5n', 'fcm_hw'):
            rows = [r for r in report['runs'] if r['model'] == name]
            values = [r['median_ms'] for r in rows]
            report['summary'][name] = dict(runs=3, median_of_run_medians_ms=statistics.median(values), min_run_median_ms=min(values), max_run_median_ms=max(values), median_processing_fps=statistics.median(r['processing_fps'] for r in rows), per_run_p95_ms=[r['p95_ms'] for r in rows])
        report['state'] = 'completed'
    except BaseException as e:
        report.update(state='failed', error=repr(e))
        raise
    finally:
        try:
            restore()
            report['restored'] = True
        except BaseException as e:
            report.update(restored=False, restore_error=repr(e))
            print('복구 실패. sudo tc qdisc replace dev tailscale0 root handle 7ffe: fq_codel 로 복구 후 확인하세요.', flush=True)
        common.write(out / 'report.json', report)
        print(json.dumps(dict(state=report['state'], restored=report['restored'], summary=report['summary']), ensure_ascii=False, indent=2), flush=True)
        print('저장:', out, flush=True)


if __name__ == '__main__':
    main()
