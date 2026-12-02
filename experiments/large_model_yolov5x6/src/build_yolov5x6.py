"""검증된 YOLOv5x6 ONNX를 RK3588 FP 모델로 변환합니다."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

from rknn.api import RKNN

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ONNX = '464857bdd238eb5bf0b3b9193de1307739558c7cc223f77909edbc0f3af7734b'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = ROOT / 'models/yolov5x6_logits.onnx'
    output = ROOT / 'models/yolov5x6_logits_fp.rknn'
    if sha(source) != EXPECTED_ONNX:
        raise RuntimeError('검증된 ONNX 해시와 다릅니다.')
    folder = ROOT / 'runs' / ('build_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(state='running', stage='시작', onnx_sha256=EXPECTED_ONNX,
                  target_platform='rk3588', quantization=False,
                  input='RGB uint8 NHWC를 런타임에 공급. RKNN mean=0, std=255로 원본 0..1 입력 재현',
                  output=str(output),
                  note='RKNN 변환만 수행합니다. 성공해도 NPU 실행·탐지 정확도 검증 완료를 의미하지 않습니다. 변환 중 메모리 부족은 추론 메모리 부족과 별개입니다.')

    def save():
        temporary = folder / 'report.json.tmp'
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temporary.replace(folder / 'report.json')

    rknn = RKNN(verbose=False)
    try:
        operations = [
            ('config', lambda: rknn.config(target_platform='rk3588', mean_values=[[0,0,0]], std_values=[[255,255,255]])),
            ('load_onnx', lambda: rknn.load_onnx(model=str(source))),
            ('build', lambda: rknn.build(do_quantization=False)),
            ('export_rknn', lambda: rknn.export_rknn(str(output))),
        ]
        print('결과 폴더:', folder, flush=True)
        for name, operation in operations:
            report['stage'] = name
            save()
            print(name + ' 시작', flush=True)
            start = perf_counter()
            code = operation()
            report[name] = dict(return_code=code, elapsed_s=perf_counter()-start)
            if code not in (None, 0):
                raise RuntimeError(f'{name} 실패: {code}')
            print(name + ' 완료', flush=True)
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError('RKNN 출력 파일이 없습니다.')
        report.update(state='completed', stage='RKNN 빌드 완료', rknn_sha256=sha(output), rknn_bytes=output.stat().st_size)
    except BaseException as error:
        report.update(state='failed', error=repr(error))
        raise
    finally:
        rknn.release()
        report['process_peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        save()
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print('저장:', folder, flush=True)


if __name__ == '__main__':
    main()
