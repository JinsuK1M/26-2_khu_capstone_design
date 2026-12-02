"""EVA-01 검출기 전체 모델의 COCO mAP 기준값 측정 (분할·FCM 없는 기준).

FCM을 붙인 결과와 비교할 "원본 정확도"를 잰다. 실험 1과 같이 COCO val2017 파일 이름 순 앞 500장.

리사이즈 방식 (--resize):
  keep    : 가로세로 비율 유지, 긴 변 = --size, 오른쪽·아래 패딩 (detectron2 기본 방식, 기본값)
  stretch : --size × --size 로 바로 늘림 (contract.json의 336 probe와 같은 방식)

실행 (EVA-01/det 폴더에서):
  python eva_coco_eval.py --ckpt ~/eva/eva_coco_det.pth --coco ~/eva/coco --device mps
  python eva_coco_eval.py ... --resize stretch       # 보드 probe 방식
  python eva_coco_eval.py ... --size 1280 --limit 100  # 원래 학습 크기 참고값

COCO가 없으면 --download 로 주석 파일과 필요한 사진만 받는다 (--coco 폴더에 저장).
"""
import argparse
import os
import sys

if "mps" in sys.argv:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import contextlib
import io
import json
import math
import random
import time
import types
import urllib.request
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image

if not hasattr(Image, "LINEAR"):
    Image.LINEAR = Image.BILINEAR
try:
    import wandb  # noqa: F401
except ImportError:
    sys.modules["wandb"] = types.ModuleType("wandb")
try:
    import mmcv.ops  # noqa: F401
except ImportError:
    def _no_soft_nms(*a, **k):
        raise RuntimeError("soft-NMS에는 mmcv가 필요합니다")
    _mmcv, _ops = types.ModuleType("mmcv"), types.ModuleType("mmcv.ops")
    _ops.soft_nms = _no_soft_nms
    _mmcv.ops = _ops
    sys.modules["mmcv"], sys.modules["mmcv.ops"] = _mmcv, _ops

from detectron2.config import LazyConfig, instantiate
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def ensure_coco(root, limit, download, order="sorted", seed=20261106):
    ann = os.path.join(root, "annotations", "instances_val2017.json")
    img_dir = os.path.join(root, "val2017")
    if not os.path.exists(ann):
        if not download:
            raise SystemExit(f"주석 파일이 없습니다: {ann}\n  --download 를 붙이면 자동으로 받습니다.")
        os.makedirs(os.path.dirname(ann), exist_ok=True)
        zpath = os.path.join(root, "annotations_trainval2017.zip")
        print("주석 zip 다운로드 (약 250MB) ...", flush=True)
        urllib.request.urlretrieve(ANN_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:
            with z.open("annotations/instances_val2017.json") as src, open(ann, "wb") as dst:
                dst.write(src.read())
        os.remove(zpath)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(ann)
    imgs = sorted(coco.loadImgs(coco.getImgIds()), key=lambda r: r["id"])
    if order == "shuffle":  # 도혁 FCM 평가와 같은 목록: id 오름차순 → random.Random(seed).shuffle
        random.Random(seed).shuffle(imgs)
    if limit:
        imgs = imgs[:limit]
    os.makedirs(img_dir, exist_ok=True)
    missing = [r["file_name"] for r in imgs if not os.path.exists(os.path.join(img_dir, r["file_name"]))]
    if missing:
        if not download:
            raise SystemExit(f"사진 {len(missing)}장이 {img_dir}에 없습니다. --download 를 붙이면 받습니다.")
        print(f"사진 {len(missing)}장 다운로드 ...", flush=True)
        for i, name in enumerate(missing, 1):
            urllib.request.urlretrieve(IMG_URL.format(name), os.path.join(img_dir, name))
            if i % 50 == 0:
                print(f"  {i}/{len(missing)}", flush=True)
    return coco, imgs, img_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--coco", default="~/eva/coco", help="val2017/ 와 annotations/ 가 있는 폴더")
    ap.add_argument("--download", action="store_true", help="없는 주석·사진을 받음")
    ap.add_argument("--limit", type=int, default=500, help="목록 앞 N장 (0 = 5000장 전부)")
    ap.add_argument("--order", choices=["sorted", "shuffle"], default="sorted",
                    help="sorted: id 순 / shuffle: id 순을 random.Random(--seed)로 섞은 순서 (FCM 평가 목록)")
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--size", type=int, default=336)
    ap.add_argument("--resize", choices=["keep", "stretch"], default="keep")
    ap.add_argument("--device", default="mps", help="mps 또는 cpu")
    ap.add_argument("--conf", type=float, default=0.001, help="mAP용 점수 기준 (실험 1과 같이 0.001)")
    ap.add_argument("--out", default="~/eva/coco_eval")
    args = ap.parse_args()

    root, out_dir = os.path.expanduser(args.coco), os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    coco, imgs, img_dir = ensure_coco(root, args.limit, args.download, args.order, args.seed)
    canvas = int(math.ceil(args.size / 32) * 32)  # 특징 피라미드 stride 32 배수 (336 → 352)
    tag = f"{args.resize}{args.size}_n{len(imgs)}" + ("_shuffle" if args.order == "shuffle" else "")

    cfg = LazyConfig.load(args.config)
    cfg.model.backbone.square_pad = canvas
    cfg.model.backbone.net.use_act_checkpoint = False
    cfg.model.backbone.net.drop_path_rate = 0.0
    cfg.model.roi_heads.use_soft_nms = False
    for head in cfg.model.roi_heads.box_predictors:
        head.test_score_thresh = args.conf
    model = instantiate(cfg.model)
    state = torch.load(os.path.expanduser(args.ckpt), map_location="cpu", weights_only=True, mmap=True)["model"]
    model.load_state_dict(state, strict=True)
    del state
    model.roi_heads.mask_on = False  # 박스 mAP만 측정 (박스·점수는 mask와 무관)
    model.to(args.device).eval()

    cat_ids = sorted(coco.getCatIds())  # detectron2 클래스 번호 0..79 → COCO category_id
    results, times = [], []
    print(f"평가: {len(imgs)}장, 입력 {args.resize} {args.size} (캔버스 {canvas}), device {args.device}", flush=True)
    with torch.no_grad():
        for i, rec in enumerate(imgs, 1):
            bgr = cv2.imread(os.path.join(img_dir, rec["file_name"]))
            h, w = bgr.shape[:2]
            if args.resize == "keep":
                s = args.size / max(h, w)
                nh, nw = int(round(h * s)), int(round(w * s))
            else:
                nh = nw = args.size
            rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()
            sync(args.device)
            t0 = time.perf_counter()
            inst = model([{"image": image, "height": h, "width": w}])[0]["instances"].to("cpu")
            sync(args.device)
            times.append((time.perf_counter() - t0) * 1000)
            for b, sc, c in zip(inst.pred_boxes.tensor.tolist(), inst.scores.tolist(), inst.pred_classes.tolist()):
                results.append({"image_id": rec["id"], "category_id": cat_ids[c],
                                "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": sc})
            if i % 50 == 0 or i == len(imgs):
                print(f"  {i}/{len(imgs)}  (장당 중앙값 {np.median(times):.0f} ms)", flush=True)

    det_path = os.path.join(out_dir, f"dets_{tag}.json")
    json.dump(results, open(det_path, "w"))
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco, coco.loadRes(results) if results else COCO(), "bbox")
        ev.params.imgIds = [r["id"] for r in imgs]
        ev.evaluate()
        ev.accumulate()
    ev.summarize()
    names = ["mAP50_95", "mAP50", "mAP75", "AP_small", "AP_medium", "AP_large"]
    n_gt = len(coco.getAnnIds(imgIds=[r["id"] for r in imgs], iscrowd=None))
    print(f"목록: {args.order}, 첫 5개 id {[r['id'] for r in imgs[:5]]}, 정답 객체 {n_gt}개")
    summary = {"images": len(imgs), "order": args.order, "first_ids": [r["id"] for r in imgs[:5]], "gt_objects": n_gt, "size": args.size, "resize": args.resize, "canvas": canvas,
               "device": args.device, "conf": args.conf, "nms": "standard (soft-NMS 아님)",
               "median_ms_per_image": float(np.median(times[1:] if len(times) > 1 else times)),
               **{n: float(v) for n, v in zip(names, ev.stats[:6])}}
    json.dump(summary, open(os.path.join(out_dir, f"summary_{tag}.json"), "w"), ensure_ascii=False, indent=2)
    print(f"\n== {tag}: mAP50-95 {summary['mAP50_95']*100:.2f}%, mAP50 {summary['mAP50']*100:.2f}%, "
          f"장당 {summary['median_ms_per_image']:.0f} ms ==")
    print(f"저장: {det_path}, {out_dir}/summary_{tag}.json")


if __name__ == "__main__":
    main()
