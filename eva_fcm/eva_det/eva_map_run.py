import argparse, contextlib, glob, io, json, os, sys, traceback
import cv2, numpy as np, torch

MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)
def norm_pad(bgr336, pad=352):
    rgb = cv2.cvtColor(bgr336, cv2.COLOR_BGR2RGB).astype(np.float32); x = (rgb - MEAN) / STD
    out = np.zeros((pad, pad, 3), np.float32); out[:336, :336] = x
    return torch.from_numpy(out.transpose(2, 0, 1).copy())[None]
def jpeg_roundtrip(bgr, q):
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(enc, cv2.IMREAD_COLOR), len(enc)
def to_coco(cat_ids, img_id, W, H, boxes336, classes, scores, scale=True):
    b = boxes336.clone().float()
    if scale: b[:, [0, 2]] *= W / 336.0; b[:, [1, 3]] *= H / 336.0
    return [{"image_id": int(img_id), "category_id": int(cat_ids[int(c)]), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)}
            for (x1, y1, x2, y2), c, s in zip(b.tolist(), classes.tolist(), scores.tolist())]
def coco_eval(coco, results, img_ids):
    from pycocotools.cocoeval import COCOeval
    if not results: return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco.loadRes(results); E = COCOeval(coco, dt, "bbox"); E.params.imgIds = list(img_ids); E.evaluate(); E.accumulate(); E.summarize()
    return float(E.stats[0]) * 100, float(E.stats[1]) * 100

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/data/jin1625/eva_k4/mapcheck"); ap.add_argument("--coco", default="/data/jin1625/coco")
    ap.add_argument("--jpeg_q", default="10,20,30,50,75"); ap.add_argument("--no_native", action="store_true"); args = ap.parse_args()
    import importlib, importlib.util, shutil
    BASE = "/data/jin1625/eva_det/det"; STUB = "/data/jin1625/eva_det/stubs"; CKPT = "/data/jin1625/eva_front/eva_coco_det.pth"
    orig = os.path.dirname(importlib.util.find_spec("detectron2").origin)
    for f in glob.glob(f"{orig}/_C*.so"): shutil.copy(f, f"{BASE}/detectron2/")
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
    cat_ids = sorted(coco.getCatIds()); meta = json.load(open(f"{args.dir}/meta.json")); n = len(meta); ids = [m["id"] for m in meta]
    print("이미지", n, "장 | 정답 객체", sum(len(coco.getAnnIds(imgIds=[i])) for i in ids), "개 (예린님 목록이면 3855)", flush=True)

    @torch.no_grad()
    def head(features, canvas):
        images = ImageList(canvas, [(336, 336)])
        proposals, _ = model.proposal_generator(images, features, None)
        results, _ = model.roi_heads(images, features, proposals, None)
        ins = GeneralizedRCNN._postprocess(results, [{"height": 336, "width": 336}], images.image_sizes)[0]["instances"]
        return ins.pred_boxes.tensor.cpu(), ins.pred_classes.cpu(), ins.scores.cpu()
    @torch.no_grad()
    def from_block4(feat_nchw):
        bb = model.backbone; net = bb.net; z = feat_nchw.permute(0, 2, 3, 1)
        for blk in net.blocks[4:]: z = blk(z)
        bottom = {net._out_features[0]: z.permute(0, 3, 1, 2)}; f = bottom[bb.in_feature]; res = [s(f) for s in bb.stages]
        if bb.top_block is not None:
            tin = bottom[bb.top_block.in_feature] if bb.top_block.in_feature in bottom else res[bb._out_features.index(bb.top_block.in_feature)]
            res.extend(bb.top_block(tin))
        return {k: v for k, v in zip(bb._out_features, res)}
    imgs = [cv2.imread(f"{args.dir}/img336/{i:03d}.png") for i in range(n)]
    rows = []
    def run(name, kib, fn):
        res = []
        for i in range(n): res += fn(i)
        ap_, ap50 = coco_eval(coco, res, ids); rows.append((name, kib, ap_, ap50)); print(f"  {name:22s} {kib:7.1f} KiB | mAP {ap_:5.2f} | AP50 {ap50:5.2f}", flush=True)
    def inject(dirpath):
        def fn(i):
            x = torch.from_numpy(np.load(f"{dirpath}/{i:03d}.npy")).cuda(); m = meta[i]
            return to_coco(cat_ids, m["id"], m["width"], m["height"], *head(from_block4(x), norm_pad(imgs[i]).cuda()))
        return fn
    print("측정 시작", flush=True)
    run("원본 특징(336, 압축 없음)", 0.0, inject(f"{args.dir}/ref"))
    for d in sorted(glob.glob(f"{args.dir}/recon_*")):
        sizes = [int(open(p).read()) for p in sorted(glob.glob(f"{d}/*.bytes"))]
        if len(sizes) < n: print("  건너뜀(아직 덜 만들어짐):", d, len(sizes), "/", n); continue
        run("FCM " + os.path.basename(d).replace("recon_", ""), float(np.mean(sizes)) / 1024, inject(d))
    for q in [int(x) for x in args.jpeg_q.split(",") if x]:
        kb = []
        def fn(i, q=q):
            dec, nb = jpeg_roundtrip(imgs[i], q); kb.append(nb); x = norm_pad(dec).cuda(); m = meta[i]
            with torch.no_grad(): feats = model.backbone(x)
            return to_coco(cat_ids, m["id"], m["width"], m["height"], *head(feats, x))
        res = []
        for i in range(n): res += fn(i)
        ap_, ap50 = coco_eval(coco, res, ids); rows.append((f"JPEG q{q}", float(np.mean(kb)) / 1024, ap_, ap50)); print(f"  JPEG q{q:<17d} {np.mean(kb) / 1024:7.1f} KiB | mAP {ap_:5.2f} | AP50 {ap50:5.2f}", flush=True)
    if not args.no_native:
        def native(i):
            m = meta[i]; bgr = cv2.imread(f"{args.coco}/val2017/{m['file_name']}"); H, W = bgr.shape[:2]; sc = 1024.0 / max(H, W)
            t = torch.from_numpy(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (int(W * sc), int(H * sc))).transpose(2, 0, 1).copy()).float().cuda()
            with torch.no_grad(): ins = model([{"image": t, "height": H, "width": W}])[0]["instances"]
            return to_coco(cat_ids, m["id"], W, H, ins.pred_boxes.tensor.cpu(), ins.pred_classes.cpu(), ins.scores.cpu(), scale=False)
        run("참고: 원래 해상도(긴 변 1024)", -1.0, native)
    base = rows[0][2]
    print("\n방식                      크기(KiB)   mAP    AP50   mAP 차이(원본 336 대비)")
    for name, kib, a, a50 in sorted(rows, key=lambda t: (t[1] < 0, t[1])): print(f"{name:26s} {kib:8.1f}  {a:6.2f} {a50:6.2f}   {a - base:+6.2f}")
    print("\n끝")

if __name__ == "__main__":
    try: main()
    except Exception as e: print("\n실패:", repr(e)[:400]); print("".join(traceback.format_exc().splitlines(True)[-10:])); sys.exit(1)
