import argparse, contextlib, glob, io, json, math, os, sys, traceback
import cv2, numpy as np, torch
MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)

def make_canvas(bgr, S, mode):
    h, w = bgr.shape[:2]
    if mode == "square": nh, nw = S, S
    else: sc = S / max(h, w); nh, nw = max(1, round(h * sc)), max(1, round(w * sc))
    rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32)
    C = math.ceil(S / 16) * 16 + 16; out = np.zeros((C, C, 3), np.float32); out[:nh, :nw] = (rgb - MEAN) / STD
    return torch.from_numpy(out.transpose(2, 0, 1).copy())[None], (nh, nw)

def to_coco(cat_ids, img_id, boxes, classes, scores):
    return [{"image_id": int(img_id), "category_id": int(cat_ids[int(c)]), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)}
            for (x1, y1, x2, y2), c, s in zip(boxes.tolist(), classes.tolist(), scores.tolist())]

def coco_eval(coco, results, img_ids):
    from pycocotools.cocoeval import COCOeval
    if not results: return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco.loadRes(results); E = COCOeval(coco, dt, "bbox"); E.params.imgIds = list(img_ids); E.evaluate(); E.accumulate(); E.summarize()
    return float(E.stats[0]) * 100, float(E.stats[1]) * 100

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/data/jin1625/eva_k4/mapcheck"); ap.add_argument("--coco", default="/data/jin1625/coco")
    ap.add_argument("--sizes", default="336,448,640,800,1024"); ap.add_argument("--modes", default="square,aspect"); args = ap.parse_args()
    import glob as _g, importlib, importlib.util, shutil
    BASE = "/data/jin1625/eva_det/det"; STUB = "/data/jin1625/eva_det/stubs"; CKPT = "/data/jin1625/eva_front/eva_coco_det.pth"
    orig = os.path.dirname(importlib.util.find_spec("detectron2").origin)
    for f in _g.glob(f"{orig}/_C*.so"): shutil.copy(f, f"{BASE}/detectron2/")
    sys.path.insert(0, STUB); sys.path.insert(0, BASE)
    from pycocotools.coco import COCO
    from detectron2.config import LazyConfig, instantiate
    from detectron2.structures import ImageList
    from detectron2.modeling.meta_arch.rcnn import GeneralizedRCNN
    cfg = LazyConfig.load(f"{BASE}/projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py"); cfg.model.backbone.net.use_act_checkpoint = False
    model = instantiate(cfg.model); ck = torch.load(CKPT, map_location="cpu"); ck = ck.get("model", ck)
    r = model.load_state_dict(ck, strict=False); assert not r.missing_keys and not r.unexpected_keys, "가중치 키 불일치"; del ck
    model = model.eval().cuda()
    with contextlib.redirect_stdout(io.StringIO()): coco = COCO(f"{args.coco}/annotations/instances_val2017.json")
    cat_ids = sorted(coco.getCatIds()); meta = json.load(open(f"{args.dir}/meta.json")); ids = [m["id"] for m in meta]
    imgs = [cv2.imread(f"{args.coco}/val2017/{m['file_name']}") for m in meta]
    print("이미지", len(meta), "장 | 정답 객체", sum(len(coco.getAnnIds(imgIds=[i])) for i in ids), "개 (3855이면 예린님 목록)", flush=True)
    rows = []
    for mode in args.modes.split(","):
        for S in [int(x) for x in args.sizes.split(",")]:
            res = []; ntok = None
            for m, bgr in zip(meta, imgs):
                H, W = bgr.shape[:2]; x, (nh, nw) = make_canvas(bgr, S, mode); x = x.cuda(); ntok = (x.shape[-1] // 16) ** 2
                with torch.no_grad():
                    feats = model.backbone(x); images = ImageList(x, [(nh, nw)])
                    proposals, _ = model.proposal_generator(images, feats, None); results, _ = model.roi_heads(images, feats, proposals, None)
                    ins = GeneralizedRCNN._postprocess(results, [{"height": H, "width": W}], images.image_sizes)[0]["instances"]
                res += to_coco(cat_ids, m["id"], ins.pred_boxes.tensor.cpu(), ins.pred_classes.cpu(), ins.scores.cpu())
            a, a50 = coco_eval(coco, res, ids); rows.append((mode, S, ntok, a, a50)); print(f"  {mode:6s} 긴 변 {S:5d} (토큰 {ntok:5d}) | mAP {a:5.2f} | AP50 {a50:5.2f}", flush=True)
    print("\n방식   긴 변   토큰수   mAP    AP50   (참고: YOLOX 보드 단독 49.15, 336 정사각 FCM 파이프라인의 원본 27.46)")
    for mode, S, ntok, a, a50 in rows: print(f"{mode:6s} {S:6d} {ntok:7d}  {a:6.2f} {a50:6.2f}")
    print("\n끝")

if __name__ == "__main__":
    try: main()
    except Exception as e: print("\n실패:", repr(e)[:400]); print("".join(traceback.format_exc().splitlines(True)[-10:])); sys.exit(1)
