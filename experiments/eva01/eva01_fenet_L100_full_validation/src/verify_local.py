"""Final FENet CPU, RMS ranges and supplied golden checks; no board deployment."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import numpy as np
import onnxruntime as ort
from convert_fenet_rms import errors, options

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'bundle/bundle_fenet_L100_full'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024**2), b''): h.update(part)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def session(path):
    return ort.InferenceSession(str(path), sess_options=options(), providers=['CPUExecutionProvider'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--skip-conversion', action='store_true')
    args = p.parse_args()
    out = ROOT / 'results/local_validation.json'
    report = {'state': 'running', 'scope': 'Mac CPU sample checks only; no RKNN/NPU/live server/mAP validation.', 'samples': []}
    try:
        source = BUNDLE / 'fenet_eva_k4.onnx'
        spec = json.loads((BUNDLE / 'spec.json').read_text())
        assert sha(source) == spec['onnx_sha256'] and source.stat().st_size == spec['onnx_bytes']
        raw = session(source)
        print('[로컬] 최종 ONNX → 새 PyTorch 기준 샘플3개 비교', flush=True)
        for i in range(3):
            x = np.load(BUNDLE / f'samples/input_{i}.npy', allow_pickle=False)
            ref = np.load(BUNDLE / f'samples/output_torch_{i}.npy', allow_pickle=False)
            assert x.shape == (1,1408,22,22) and x.dtype == np.float32
            assert ref.shape == (1,256,12,12) and ref.dtype == np.float32
            actual = raw.run(['y'], {'features': x})[0]
            diff = errors(actual, ref)
            assert diff['relative_l2'] <= 1e-5
            report['samples'].append({'sample': i, 'original_onnx_vs_torch': diff})
            print(i, diff, flush=True)
        del raw
        candidate = ROOT / 'models/fenet_full_stable_rms32.onnx'
        conversion = ROOT / 'results/stable_rms32_validation.json'
        if not args.skip_conversion:
            subprocess.run([sys.executable, '-u', str(ROOT/'src/convert_stable_rms.py')], check=True)
        checked = json.loads(conversion.read_text())
        assert checked['state'] == 'completed' and checked['input_sha256'] == sha(source)
        assert checked['output_sha256'] == sha(candidate)
        converted = session(candidate)
        for row in report['samples']:
            i = row['sample']
            x = np.load(BUNDLE/f'samples/input_{i}.npy', allow_pickle=False)
            ref = np.load(BUNDLE/f'samples/output_torch_{i}.npy', allow_pickle=False)
            row['stable_rms32_onnx_vs_torch'] = errors(converted.run(['y'], {'features': x})[0], ref)
            assert row['stable_rms32_onnx_vs_torch']['relative_l2'] <= 1e-5
        del converted
        print('[로컬] 기존 보드 양자화·역양자화 함수와 최종 golden 대조', flush=True)
        import torch
        torch.set_num_threads(4)
        from fcm_common import quantize_feature, dequantize_frame
        golden = BUNDLE / 'golden'
        spec_gold = json.loads((golden/'golden.json').read_text())
        for row in report['samples']:
            i = row['sample']
            y = np.load(golden/f'y_{i}.npy', allow_pickle=False)
            ref = np.load(BUNDLE/f'samples/output_torch_{i}.npy', allow_pickle=False)[0]
            row['golden_y_vs_torch'] = errors(y, ref)
            tensor = torch.from_numpy(y)
            std, mean = float(tensor.std()), float(tensor.mean())
            frame = quantize_feature(tensor, n_bit=10)
            expected = np.load(golden/f'frame_{i}.npy', allow_pickle=False)
            row['quantized_frame_equal'] = bool(np.array_equal(frame, expected))
            row['yuv_bytes_equal'] = frame.astype('<u2').tobytes() == (golden/f'frame_{i}.yuv').read_bytes()
            row['std'], row['mean'] = std, mean
            row['golden_stats_equal'] = std == spec_gold['samples'][str(i)]['std'] and mean == spec_gold['samples'][str(i)]['mean']
            assert row['quantized_frame_equal'] and row['yuv_bytes_equal'] and row['golden_stats_equal']
            row['qp'] = {}
            for qp in (20,25):
                decoded = np.load(golden/f'frame_{i}_qp{qp}_decoded.npy', allow_pickle=False)
                restored = dequantize_frame(decoded.astype(np.int32),256,12,12,std,mean).numpy()
                expected_recon = np.load(golden/f'recon_{i}_qp{qp}.npy', allow_pickle=False)
                diff = errors(restored, expected_recon)
                size = (golden/f'frame_{i}_qp{qp}.bin').stat().st_size
                row['qp'][str(qp)] = {'supplied_bitstream_bytes':size, 'restored_exact_equal':bool(np.array_equal(restored,expected_recon)), 'restored_error':diff}
                assert size == spec_gold['samples'][str(i)][f'qp{qp}']['bin_bytes'] and row['qp'][str(qp)]['restored_exact_equal']
            print('sample',i,'frame/YUV/stats/reconstruction matched',flush=True)
        report.update(state='completed', original_onnx_sha256=sha(source), candidate_onnx_sha256=sha(candidate),
            original_vs_torch_relative_l2_max=max(r['original_onnx_vs_torch']['relative_l2'] for r in report['samples']),
            stable_rms32_vs_original_relative_l2_max=max(r['vs_new_original_onnx_cpu']['relative_l2'] for r in checked['samples']),
            selected_rms_intermediate_max=max(v['max_abs'] for r in checked['samples'] for v in r['rms_ranges']),
            fp16_finite_limit=65504, range_scope='Only the converter-selected RMS square/mean intermediates for 3 supplied samples; not a proof for all operations or camera scenes.',
            hm_note='Provided decoded frames used locally. Actual HM encode/decode must be checked on board.',
            archive_provenance=json.loads((ROOT/'configs/received_bundle.json').read_text())['provenance_note'])
    except BaseException as e:
        report.update(state='failed', error=repr(e)); raise
    finally:
        save(out,report)
        print('로컬 검증 기록:',out,flush=True)


if __name__ == '__main__': main()
