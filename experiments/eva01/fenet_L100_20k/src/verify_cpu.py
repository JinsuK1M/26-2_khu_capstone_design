"""원본 ONNX/PyTorch 샘플 재검증과 정적 상수 접기 후보 생성. NPU 검증 아님."""
from datetime import datetime
import argparse
from collections import Counter
import gc
import json
import sys

print("[CPU 검사] Python 진입:",sys.version.split()[0],flush=True)
print("[CPU 검사] onnx import 시작",flush=True)
import onnx
print("[CPU 검사] onnx import 완료, onnxruntime import 시작",flush=True)
import onnxruntime as ort
print("[CPU 검사] onnxruntime import 완료",flush=True)

from common import ROOT, BUNDLE, INPUT, OUTPUT, ORIGINAL_SHA, verify_bundle, load_sample, metrics, sha, write_json


def options(level):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = level
    opts.log_severity_level = 3
    return opts


def check_graph(path):
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    domains = sorted({n.domain for n in model.graph.node})
    if any(name not in ("", "ai.onnx") for name in domains):
        raise RuntimeError("표준 ONNX 이외의 연산 domain 포함: " + str(domains))
    def dims(value):
        return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in value.type.tensor_type.shape.dim]
    if len(model.graph.input)!=1 or len(model.graph.output)!=1:
        raise RuntimeError("ONNX 입출력 수 불일치")
    if model.graph.input[0].name != "features" or model.graph.output[0].name != "y":
        raise RuntimeError("ONNX 입출력 이름 불일치")
    if model.graph.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT or model.graph.output[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise RuntimeError("ONNX 입출력 dtype이 float32가 아닙니다.")
    if tuple(dims(model.graph.input[0])) != INPUT or tuple(dims(model.graph.output[0])) != OUTPUT:
        raise RuntimeError("ONNX 고정 입출력 크기 불일치")
    return dict(nodes=len(model.graph.node), ops=dict(Counter(n.op_type for n in model.graph.node)), domains=domains)


def compare(session, progress=None, label=""):
    values, checks = [], []
    for index in range(3):
        if progress is not None:
            progress(f"{label} 샘플{index} CPU 추론 시작")
        x, reference = load_sample(index)
        y = session.run(["y"], {"features": x})[0]
        result = metrics(y, reference)
        if result["relative_l2"] > 1e-4:
            raise RuntimeError("ONNX CPU 대 원래 PyTorch CPU 상대L2 불일치: " + str(result))
        checks.append(dict(sample=index, shape=list(y.shape), dtype=str(y.dtype), **result))
        values.append(y)
        print(f"[CPU 검사] {label} 샘플{index} 완료: 상대L2={result['relative_l2']:.3e}",flush=True)
    return values, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-fixed", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "runs" / ("cpu_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    report = dict(state="running", scope="원본 및 정적 ONNX CPU 수치 검사. 실제 보드/FENet NPU/코덱/DRNet/전체 검출/mAP 검증 아님.", onnxruntime=ort.__version__)
    def stage(message):
        report["stage"]=message
        write_json(folder/"report.json",report)
        print("[CPU 검사]",message,flush=True)
    stage("번들 해시·샘플·COCO 목록 검사 시작")
    try:
        checked = verify_bundle()
        report["bundle_checks"] = dict(onnx_sha256=ORIGINAL_SHA, ids_sha256=checked["ids_sha256"], full_coco500_comparison=checked["full_coco500_comparison"])
        original = BUNDLE / "fenet_eva_k4.onnx"
        stage("원본 ONNX 그래프 검사 시작")
        report["original_graph"] = check_graph(original)
        stage("원본 ONNX Runtime CPU 세션 생성 시작")
        session = ort.InferenceSession(str(original), sess_options=options(ort.GraphOptimizationLevel.ORT_DISABLE_ALL), providers=["CPUExecutionProvider"])
        values, report["original_vs_torch"] = compare(session,stage,"원본")
        del session
        gc.collect()
        if args.prepare_fixed:
            (ROOT / "models").mkdir(exist_ok=True)
            fixed = ROOT / "models/fenet_eva_k4_fixed.onnx"
            if not fixed.exists():
                stage("정적 상수 접기 후보 생성 시작")
                opts = options(ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
                opts.optimized_model_filepath = str(fixed)
                session = ort.InferenceSession(str(original), sess_options=opts, providers=["CPUExecutionProvider"])
                session.run(["y"], {"features":load_sample(0)[0]})
                del session
                gc.collect()
            stage("정적 ONNX 그래프 검사 시작")
            report["fixed_graph"] = check_graph(fixed)
            stage("정적 ONNX Runtime CPU 세션 생성 시작")
            session = ort.InferenceSession(str(fixed), sess_options=options(ort.GraphOptimizationLevel.ORT_DISABLE_ALL), providers=["CPUExecutionProvider"])
            changed, report["fixed_vs_torch"] = compare(session,stage,"정적")
            report["fixed_vs_original"] = [dict(sample=i, **metrics(b,a)) for i,(a,b) in enumerate(zip(values,changed))]
            if any(row["relative_l2"]>1e-5 for row in report["fixed_vs_original"]):
                raise RuntimeError("정적화 전후 출력 차이가 큽니다.")
            del session
            meta=dict(parent_onnx_sha256=ORIGINAL_SHA, onnx_sha256=sha(fixed), onnx_bytes=fixed.stat().st_size,
                      input_shape=list(INPUT),output_shape=list(OUTPUT),source="ONNX Runtime BASIC optimization/constant folding; fixed input only",
                      onnxruntime=ort.__version__, cpu_samples_passed=3, fixed_vs_torch=report["fixed_vs_torch"], fixed_vs_original=report["fixed_vs_original"])
            write_json(ROOT / "configs/fixed_model.json",meta)
            report["fixed_model"] = meta
        report.update(state="completed",stage="CPU verification completed")
    except BaseException as error:
        report.update(state="failed",error=repr(error))
        raise
    finally:
        write_json(folder / "report.json",report)
        print("CPU 결과 폴더:",folder,flush=True)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
