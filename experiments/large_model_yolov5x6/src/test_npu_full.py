"""YOLOv5x6 전체 신경망의 RK3588 NPU 로딩·실행 확인. mAP·전체 탐지 FPS 아님."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np
from rknnlite.api import RKNNLite

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = '7f7da10d775f312157a5a5007551876c88c55bccbd6fa9fb0a7dc99e907da3f8'
SHAPES = [(1,255,80,80), (1,255,40,40), (1,255,20,20), (1,255,10,10)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=Path.home() / 'yolox_project/rknn_model_zoo/examples/yolox/model/bus.jpg')
    args = parser.parse_args()
    model = ROOT / 'models/yolov5x6_logits_fp.rknn'
    if hashlib.sha256(model.read_bytes()).hexdigest() != EXPECTED:
        raise RuntimeError('검증한 RKNN 빌드와 파일 해시가 다릅니다.')
    image_path = args.image.expanduser().resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    h, w = image.shape[:2]
    ratio = min(640/h,640/w)
    rw, rh = round(w*ratio), round(h*ratio)
    dw, dh = (640-rw)/2, (640-rh)/2
    resized = cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(resized,round(dh-.1),round(dh+.1),round(dw-.1),round(dw+.1),
                               cv2.BORDER_CONSTANT,value=(114,114,114))
    inputs = np.ascontiguousarray(canvas[:,:,::-1])[None]
    assert inputs.shape == (1,640,640,3) and inputs.dtype == np.uint8
    out = ROOT / 'runs' / ('npu_full_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    report = dict(state='running',stage='모델 로딩 전',
                  rknn_sha256=EXPECTED,npu_core='NPU_CORE_0',
                  image=str(image_path), image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                  preprocessing=dict(color='RGB',dtype='uint8',input_shape=list(inputs.shape),
                                     ratio=ratio,pad_xy=[dw,dh],normalization='/255는 RKNN 설정에 포함'),
                  warmup_calls=3,measured_calls=5,
                  note='전체 신경망의 NPU API 호출만 측정. 첫 호출 별도, 추가 워밍업2회 후 5회 측정. 입력 전처리·출력 검사·CPU sigmoid/좌표복원/NMS는 시간에서 제외. 탐지 정확도·전체 FPS 아님. RSS는 프로세스 기준으로 전체 NPU/드라이버 할당 메모리를 나타내지 않음.')

    def save():
        temporary = out / 'report.json.tmp'
        temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2))
        temporary.replace(out/'report.json')

    runtime = RKNNLite()
    times = []
    try:
        print('결과 폴더:',out,flush=True)
        save()
        if runtime.load_rknn(str(model)) != 0:
            raise RuntimeError('RKNN 파일 로딩 실패')
        report['stage']='NPU 런타임 초기화'
        save()
        print('NPU 런타임 초기화 중...',flush=True)
        if runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError('NPU 런타임 초기화 실패')
        report['stage']='전체 모델 NPU 추론'
        save()
        for i in range(8):
            start=perf_counter()
            values=runtime.inference(inputs=[inputs],data_format=['nhwc'])
            ms=(perf_counter()-start)*1000
            if values is None or len(values)!=4:
                raise RuntimeError('NPU 출력 4개가 필요합니다.')
            for value,shape in zip(values,SHAPES):
                if value.shape!=shape or not np.isfinite(value).all():
                    raise RuntimeError('NPU 출력 형상·값 오류: '+str(value.shape))
            if i==0:
                report['first_inference_api_ms']=ms
            if i>=3:
                times.append(ms)
            print(f"호출 {i+1}/8: {ms:.2f}ms ({'워밍업' if i<3 else '측정'})",flush=True)
        report.update(state='completed',stage='전체 모델 NPU 실행 완료',
                      outputs=[dict(shape=list(v.shape),dtype=str(v.dtype),minimum=float(v.min()),maximum=float(v.max())) for v in values],
                      npu_api_ms=dict(mean=float(np.mean(times)),median=float(np.median(times)),p95=float(np.percentile(times,95))),
                      interpretation='640 입력·batch1·현재 RKNN 파일에서 전체 신경망 NPU 실행 성공. 최종 박스 해석과 정확도 검증은 별도입니다.')
        np.savez(out/'last_logits.npz',**{f'p{i+3}':v for i,v in enumerate(values)})
        np.save(out/'input_rgb_uint8_nhwc.npy',inputs)
    except BaseException as error:
        report.update(state='failed',error=repr(error))
        raise
    finally:
        runtime.release()
        report['completed_measured_calls']=len(times)
        report['process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        save()
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
        print('저장:',out,flush=True)


if __name__=='__main__':
    main()
