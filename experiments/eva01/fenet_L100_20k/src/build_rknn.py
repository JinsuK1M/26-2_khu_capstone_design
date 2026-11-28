"""EVA FENet 실제20k 가중치 변환. 모델은 매번 새 runs 폴더에 저장."""
from datetime import datetime
import argparse
import json
import resource
from time import perf_counter

from common import ROOT, ORIGINAL_SHA, verify_bundle, select_onnx, sha, write_json


def require_ok(code, stage):
    if code not in (0, None):
        raise RuntimeError(stage + " 실패: " + str(code))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["original", "fixed"], default="fixed")
    args = parser.parse_args()
    folder = ROOT / "runs" / ("build_" + args.variant + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    report = dict(state="running", variant=args.variant, scope="FCM FENet RKNN 변환만. 보드 실행/양자화/HM/DRNet/최종 탐지/mAP 아님.")
    engine = None
    def stage(message):
        report["stage"]=message
        write_json(folder/"report.json",report)
        print("[RKNN 빌드]",message,flush=True)
    stage("번들·소스 검사 시작")
    try:
        checked = verify_bundle()
        source, source_hash = select_onnx(args.variant)
        report.update(onnx_sha256=source_hash, parent_onnx_sha256=ORIGINAL_SHA,
                      fenet_weight_sha256=checked["spec"]["weights"]["sha256"], full_coco500_comparison=checked["full_coco500_comparison"])
        stage("rknn.api import 시작")
        from rknn.api import RKNN
        stage("RKNN 객체 생성 시작")
        engine = RKNN(verbose=True)
        stage("특징 입력: 재정규화 없이 RK3588 설정. INT8 미사용")
        require_ok(engine.config(target_platform="rk3588"), "config")
        stage("load_onnx 시작")
        require_ok(engine.load_onnx(model=str(source)), "load_onnx")
        stage("FENet RKNN 빌드 시작: "+args.variant)
        tick = perf_counter()
        require_ok(engine.build(do_quantization=False), "build")
        report["build_seconds"] = perf_counter() - tick
        target = folder / ("fenet_" + args.variant + "_fp.rknn")
        stage("RKNN export 시작")
        require_ok(engine.export_rknn(str(target)), "export_rknn")
        report.update(state="completed", stage="RKNN build completed",rknn_file=str(target.relative_to(ROOT)), rknn_sha256=sha(target), rknn_bytes=target.stat().st_size,
                      build_mode="do_quantization=False; 실제 정밀도/CPU·NPU 실행 배치는 컴파일 로그 및 실측 확인 필요")
        write_json(ROOT / "configs" / ("build_result_" + args.variant + ".json"), report)
    except BaseException as error:
        report.update(state="failed",error=repr(error))
        raise
    finally:
        if engine is not None:
            engine.release()
        report["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        write_json(folder / "report.json",report)
        print("변환 결과 폴더:",folder,flush=True)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
