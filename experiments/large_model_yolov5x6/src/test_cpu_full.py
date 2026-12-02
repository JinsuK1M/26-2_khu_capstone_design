"""YOLOv5x6 전체 모델을 실제 보드 CPU에서 한 번 실행합니다. NPU·mAP 측정 아님."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np
import torch
from load_yolov5x6 import load_model, ROOT, EXPECTED, REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=Path.home() / 'yolox_project/rknn_model_zoo/examples/yolox/model/bus.jpg')
    args = parser.parse_args()
    image_path = args.image.expanduser().resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError('입력 사진을 읽지 못했습니다: ' + str(image_path))
    out = ROOT / 'runs' / ('cpu_full_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(state='running', stage='모델 로딩 전', device='cpu', input_size=640,
                  checkpoint_sha256=EXPECTED, source_revision=REVISION,
                  image=str(image_path), image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                  note='batch1, float32, CPU 4스레드, 전체 모델 1회 추론. 디코딩은 공식 Detect에 포함. NMS·NPU·mAP·정식 속도 비교 아님. 최대 RSS는 프로세스 전체의 Linux 메모리 사용량이며 모델 단독 크기가 아님.')

    def save():
        tmp = out / 'report.json.tmp'
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        tmp.replace(out / 'report.json')

    print('결과 폴더:', out, flush=True)
    torch.set_num_threads(4)
    save()
    try:
        print('전체 모델을 CPU float32로 로딩 중...', flush=True)
        tick = perf_counter()
        model = load_model()
        report.update(load_ms=(perf_counter()-tick)*1000,
                      parameters=sum(p.numel() for p in model.parameters()), stage='전체 모델 로딩 완료')
        save()
        h, w = image.shape[:2]
        ratio = min(640 / h, 640 / w)
        rw, rh = round(w * ratio), round(h * ratio)
        dw, dh = (640-rw)/2, (640-rh)/2
        resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.copyMakeBorder(resized, round(dh-.1), round(dh+.1), round(dw-.1), round(dw+.1),
                                   cv2.BORDER_CONSTANT, value=(114,114,114))
        x = torch.from_numpy(np.ascontiguousarray(canvas[:, :, ::-1].transpose(2,0,1))).float().unsqueeze(0)/255
        report['stage'] = '전체 모델 추론 시작'
        save()
        print('전체 모델 추론 중. 첫 호출 1회이며 워밍업 없음.', flush=True)
        tick = perf_counter()
        with torch.inference_mode():
            prediction = model(x)[0]
        elapsed = (perf_counter()-tick)*1000
        if tuple(prediction.shape) != (1, 25500, 85) or not torch.isfinite(prediction).all():
            raise RuntimeError('전체 모델 출력 크기·값 확인 필요: ' + str(tuple(prediction.shape)))
        score = prediction[0,:,4] * prediction[0,:,5:].amax(dim=1)
        report.update(state='completed', stage='전체 모델 CPU 추론 완료',
                      output_shape=list(prediction.shape), output_dtype=str(prediction.dtype),
                      first_inference_ms=elapsed, max_candidate_score=float(score.max()),
                      candidates_score_ge_025=int((score>=.25).sum()),
                      interpretation='이 조건에서 보드 CPU 단독 전체 실행에 성공했습니다. 보드 단독 실행 불가라는 근거로 사용할 수 없습니다.')
        np.save(out / 'prediction_decoded.npy', prediction.numpy())
    except BaseException as error:
        report.update(state='failed', error=repr(error))
        raise
    finally:
        report['process_peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        save()
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print('저장:', out, flush=True)


if __name__ == '__main__':
    main()
