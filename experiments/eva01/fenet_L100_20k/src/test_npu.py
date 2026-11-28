"""EVA FENet 실제 보드 검사. 특징 오차/호출 시간만, 코덱·탐지·mAP 제외."""
from datetime import datetime
from pathlib import Path
import argparse
import json
import resource
import sys
from time import perf_counter

import numpy as np

from common import ROOT, INPUT, OUTPUT, ORIGINAL_SHA, verify_bundle, select_onnx, load_sample, metrics, sha, write_json


def normalize_output(outputs):
    if outputs is None or len(outputs) != 1:
        raise RuntimeError("FENet 출력 개수 불일치")
    y = np.asarray(outputs[0])
    raw_shape, raw_dtype = list(y.shape), str(y.dtype)
    layout = "NCHW"
    if y.shape == (1,12,12,256):
        y = y.transpose(0,3,1,2)
        layout = "NHWC->NCHW"
    if y.shape != OUTPUT or y.dtype.kind != "f" or not np.isfinite(y).all():
        raise RuntimeError("FENet 출력 형상/dtype/유한값 불일치: " + str((y.shape,y.dtype)))
    return np.ascontiguousarray(y,dtype=np.float32), dict(raw_shape=raw_shape,raw_dtype=raw_dtype,layout_conversion=layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["original", "fixed"], default="fixed")
    parser.add_argument("--feature", type=Path, help="이미 저장된 실제 EVA 보드 출력으로 FENet 연결도 확인")
    args = parser.parse_args()
    folder = ROOT / "runs" / ("npu_" + args.variant + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    report = dict(state="running", variant=args.variant, scope="FENet의 실제 보드 RKNN 호출 및 기준 특징 비교. 카메라/실시간 prefix 연속 실행/양자화/HM/DRNet/서버/최종 탐지/mAP 제외.",
                  npu_core="NPU_CORE_0",input_data_format="nchw",warmup=3,measured_calls_per_sample=5,
                  saved_board_feature_check="included" if args.feature else "not_included")
    engine = None
    def stage(message):
        report["stage"]=message
        write_json(folder/"report.json",report)
        print("[보드 실행]",message,flush=True)
    stage("번들·변환 모델·입력 검사 시작")
    try:
        checked = verify_bundle()
        report["full_coco500_comparison"] = checked["full_coco500_comparison"]
        source, source_hash = select_onnx(args.variant)
        build = json.loads((ROOT / "configs" / ("build_result_" + args.variant + ".json")).read_text())
        model = ROOT / build["rknn_file"]
        if build["onnx_sha256"] != source_hash or sha(model) != build["rknn_sha256"]:
            raise RuntimeError("변환 모델과 소스 해시 불일치")
        report.update(parent_onnx_sha256=ORIGINAL_SHA,onnx_sha256=source_hash,rknn_sha256=build["rknn_sha256"],
                      fenet_weight_sha256=checked["spec"]["weights"]["sha256"])
        cases = []
        for index in range(3):
            x,y = load_sample(index)
            cases.append(("sample_"+str(index),x,y,"bundle PyTorch CPU"))
        if args.feature:
            stage("저장된 EVA 보드 특징의 CPU 기준 생성 시작")
            path = args.feature.expanduser().resolve()
            feature = np.load(path,allow_pickle=False)
            if feature.shape != INPUT or feature.dtype != np.float32 or not np.isfinite(feature).all():
                raise RuntimeError("추가 실제 보드 특징의 형상/dtype/유한값 불일치")
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads=4
            opts.inter_op_num_threads=1
            session=ort.InferenceSession(str(source),sess_options=opts,providers=["CPUExecutionProvider"])
            reference=session.run(["y"],{"features":np.ascontiguousarray(feature)})[0]
            cases.append(("saved_board_feature",np.ascontiguousarray(feature),reference,"same saved board feature -> FENet ONNX CPU"))
            report["extra_input_sha256"] = sha(path)
            del session
        stage("RKNNLite import 시작")
        from rknnlite.api import RKNNLite
        engine=RKNNLite()
        stage("RKNN 모델 로딩 시작")
        if engine.load_rknn(str(model)) != 0:
            raise RuntimeError("RKNN 로딩 실패")
        stage("CORE0 초기화 시작")
        if engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError("CORE0 초기화 실패")
        for warmup_index in range(3):
            stage(f"워밍업 {warmup_index+1}/3 시작")
            normalize_output(engine.inference(inputs=[cases[0][1]],data_format="nchw"))
        results=[]
        for name,x,reference,boundary in cases:
            durations=[]
            for index in range(5):
                stage(f"{name} 측정 {index+1}/5 시작")
                tick=perf_counter()
                outputs=engine.inference(inputs=[x],data_format="nchw")
                elapsed=(perf_counter()-tick)*1000
                y,layout=normalize_output(outputs)
                durations.append(elapsed)
                print(f"{name} {index+1}/5: API={elapsed:.3f}ms",flush=True)
            comparison=metrics(y,reference)
            screen=bool(comparison["relative_l2"]<=.02 and comparison["cosine"]>=.999)
            np.save(folder/("npu_y_"+name+".npy"),y,allow_pickle=False)
            if name=="saved_board_feature":
                np.save(folder/"cpu_y_saved_board_feature.npy",reference,allow_pickle=False)
            row=dict(sample=name,reference=boundary,input_shape=list(x.shape),output_shape=list(y.shape),output_dtype=str(y.dtype),
                     npu_api_ms=dict(samples=durations,mean=float(np.mean(durations)),median=float(np.median(durations)),p95=float(np.percentile(durations,95))),
                     comparison=comparison,provisional_numeric_screen_pass=screen,**layout)
            results.append(row)
            report["samples"]=results
            write_json(folder/"report.json",report)
        success=all(row["provisional_numeric_screen_pass"] for row in results)
        report.update(state="completed" if success else "needs_review",execution_completed=True,
                      stage="RKNN runtime completed",
                      provisional_numeric_screen_pass=success,
                      numeric_screen_note="relativeL2<=0.02/cosine>=0.999는 잠정 특징 수치 점검. 코덱 이후 복원 품질이나 탐지 mAP 합격을 의미하지 않음.")
    except BaseException as error:
        report.update(state="failed",error=repr(error))
        raise
    finally:
        if engine is not None:
            engine.release()
        report["process_peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        write_json(folder/"report.json",report)
        print("실제 보드 결과 폴더:",folder,flush=True)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return 0 if report["provisional_numeric_screen_pass"] else 2


if __name__=="__main__":
    sys.exit(main())
