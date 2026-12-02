"""나머지 6개 영상의 YOLOX 정확도 평가와 기존 첫 영상 포함 통합 집계."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ARCHIVE_SHA = "401d43d3de78e05a41989e070550f43530f7f74acfe384b68c5dc821e5a6509b"
MODEL_SHA = "7d52901298cd9a0f52e6d8abdf9de74fec2214701129ea7c530e8007d979a7c8"
UTILS_SHA = "22e3db133d52a8e39295c1d78b26882e3b23669f3e06e258993cf44549ff4aa8"
POST_SHA = "e8a22ed0a05d96499a71e090b57d1610cd1d8ac255a2658ad5901e9787a4e45c"


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            value.update(chunk)
    return value.hexdigest()


def save(path,obj):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    temporary.replace(path)


def check_run(folder,clip,frames,manifest_sha,annotation_sha):
    report = json.loads((folder/"report.json").read_text())
    expected = dict(state="completed",mode="yolox_board_visdrone_subset",clip=clip,
                    expected_images=frames,completed_images=frames,
                    model_sha256=MODEL_SHA,postprocess_sha256=POST_SHA,eval_utils_sha256=UTILS_SHA,
                    manifest_sha256=manifest_sha,annotation_sha256=annotation_sha,
                    conf=.001,nms=.45,max_detections=[1,10,100])
    for key,value in expected.items():
        if report.get(key)!=value:
            raise ValueError(f"기존 결과의 조건 불일치: {folder}: {key}")
    ids = report.get("frame_ids",[])
    if ids!=list(range(1,frames+1)):
        raise ValueError(f"프레임 누락/순서 오류: {folder}")
    gt = json.loads((folder/"ground_truth_coco.json").read_text())
    pred = json.loads((folder/"predictions_coco.json").read_text())
    if sorted(im["id"] for im in gt["images"])!=ids:
        raise ValueError("정답 이미지 ID와 처리 이미지 ID가 다릅니다")
    known_ids = set(ids)
    if any(p["image_id"] not in known_ids for p in pred):
        raise ValueError("예측의 이미지 ID 오류")
    return report


def merge_runs(folders):
    """영상별로 중복되는 프레임 ID를 전역 ID로 변경. AP 단순 평균을 하지 않음."""
    gt = dict(info={"description":"VisDrone seven-sequence COCO-overlapping subset"},
              licenses=[],images=[],annotations=[],categories=[])
    predictions = []
    categories = {}
    for folder in folders:
        item = json.loads((folder/"ground_truth_coco.json").read_text())
        pred = json.loads((folder/"predictions_coco.json").read_text())
        remap = {}
        for image in item["images"]:
            new_id = len(gt["images"])+1
            if image["id"] in remap:
                raise ValueError("영상 내부의 이미지 ID 중복")
            remap[image["id"]] = new_id
            gt["images"].append(dict(image,id=new_id))
        for annotation in item["annotations"]:
            gt["annotations"].append(dict(annotation,id=len(gt["annotations"])+1,
                                          image_id=remap[annotation["image_id"]]))
        predictions.extend(dict(p,image_id=remap[p["image_id"]]) for p in pred)
        for category in item["categories"]:
            if category["id"] in categories and categories[category["id"]]!=category:
                raise ValueError("영상 간 클래스 정의 불일치")
            categories[category["id"]] = category
    gt["categories"] = [categories[c] for c in sorted(categories)]
    return gt,predictions


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--prior-run",type=Path,default=root/"runs/yolox_map_20261121_234452_108885")
    args = parser.parse_args()
    import pycocotools.cocoeval
    from visdrone_eval_utils import score
    if sha(Path(__file__).with_name("visdrone_eval_utils.py"))!=UTILS_SHA or sha(Path(__file__).with_name("yolox_postprocess_fast.py"))!=POST_SHA:
        raise ValueError("평가/후처리 코드가 첫 영상 평가 때와 다릅니다")
    if args.archive:
        archive = args.archive.expanduser().resolve()
        print("전송 파일 SHA256 검사 중...",flush=True)
        if sha(archive)!=ARCHIVE_SHA:
            raise ValueError("추가 영상 ZIP이 원본과 다릅니다. 전송 완료 여부를 확인하세요.")
        target = root/"datasets"
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                path = (target/name).resolve()
                if not path.is_relative_to(target.resolve()) or not name.startswith("visdrone2019_remaining6/"):
                    raise ValueError("허용하지 않은 압축 경로")
            bundle.extractall(target)
        print("추가 영상 압축 해제 완료",flush=True)
    dataset = root/"datasets/visdrone2019_remaining6"
    index_path = dataset/"index.json"
    index = json.loads(index_path.read_text())
    if len(index["clips"])!=6 or index["total_frames"]!=2382:
        raise ValueError("추가 영상 인덱스 확인 필요")
    prior = args.prior_run.expanduser().resolve()
    prior_report = check_run(prior,index["prior_clip"],index["prior_frames"],index["prior_manifest_sha256"],index["prior_annotation_sha256"])
    for clip in index["clips"]:
        source = (dataset/clip["directory"]).resolve()
        if not source.is_relative_to(dataset.resolve()):
            raise ValueError("영상 경로 오류")
        if sha(source/"manifest.json")!=clip["manifest_sha256"] or sha(source/"annotations"/(clip["clip"]+".txt"))!=clip["annotation_sha256"]:
            raise ValueError("입력 또는 정답 해시 불일치")
    out = root/"runs"/("yolox_seven_videos_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    summary = dict(state="running",dataset="VisDrone2019-VID-val",expected_total_images=2846,
                   index_sha256=sha(index_path),runs=[],
                   note="첫 영상 464장 결과 재사용, 나머지 6개 2382장은 전체 처리. 동일 conf0.001/NMS0.45/클래스 대응/제외 정책. 영상별 mAP와 모든 영상의 정답·예측을 합친 mAP는 별개. 공식 VisDrone 10종 점수·FPS 측정이 아님.")
    folders = [prior]
    summary["runs"].append(dict(clip=index["prior_clip"],frames=index["prior_frames"],reused=True,directory=str(prior),metrics=prior_report["metrics"]))
    save(out/"summary.json",summary)
    print("통합 결과 폴더:",out,flush=True)
    try:
        for number,clip in enumerate(index["clips"],1):
            print(f"[{number}/6] {clip['clip']} {clip['frames']}장 정확도 평가 중",flush=True)
            source = dataset/clip["directory"]
            folder = None
            # Reuse only fully completed runs with exactly matching inputs and settings.
            for candidate in sorted((root/"runs").glob("yolox_map_*"),reverse=True):
                try:
                    report = check_run(candidate,clip["clip"],clip["frames"],clip["manifest_sha256"],clip["annotation_sha256"])
                    folder = candidate
                    break
                except (OSError,ValueError,KeyError,TypeError):
                    continue
            reused = folder is not None
            if folder is None:
                log = out/(clip["clip"]+".log")
                command = [sys.executable,"-u",str(root/"src/evaluate_yolox_visdrone.py"),"--inputs",str(source)]
                with log.open("w",encoding="utf-8") as stream:
                    child = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                    try:
                        for line in child.stdout:
                            stream.write(line);stream.flush()
                            if line.startswith("결과 폴더:"):
                                folder = Path(line.split(":",1)[1].strip())
                            if re.match(r"^\d+/\d+:",line) or "Running per image evaluation" in line or "Accumulating" in line:
                                print(line.rstrip(),flush=True)
                        code = child.wait()
                    except BaseException:
                        child.terminate();child.wait();raise
                if code!=0 or folder is None:
                    raise RuntimeError(f"영상 평가 실패. 로그: {log}")
                report = check_run(folder,clip["clip"],clip["frames"],clip["manifest_sha256"],clip["annotation_sha256"])
            folders.append(folder)
            summary["runs"].append(dict(clip=clip["clip"],frames=clip["frames"],reused=reused,directory=str(folder),metrics=report["metrics"]))
            save(out/"summary.json",summary)
            print(f"완료: mAP={report['metrics']['AP']*100:.2f}% | mAP50={report['metrics']['AP50']*100:.2f}%",flush=True)
        print("7개 영상 전체 정답·예측을 합쳐 평가 중...",flush=True)
        gt,pred = merge_runs(folders)
        if len(gt["images"])!=2846:
            raise ValueError("통합 이미지 수 오류")
        save(out/"combined_ground_truth.json",gt)
        save(out/"combined_predictions.json",pred)
        summary["combined"] = dict(images=len(gt["images"]),ground_truth_objects=len(gt["annotations"]),
                                   categories=gt["categories"],metrics=score(gt,out/"combined_predictions.json"))
        summary["state"] = "completed"
    except BaseException as error:
        summary["state"] = "failed"
        summary["error"] = repr(error)
        raise
    finally:
        save(out/"summary.json",summary)
        print("=== 영상 7개 YOLOX 정확도 요약 ===",flush=True)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
        print("저장:",out,flush=True)


if __name__=="__main__":
    main()
