import argparse, glob, json, os, sys, traceback
import cv2, numpy as np, torch

MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)

def norm_pad(bgr336, pad=352):
    rgb = cv2.cvtColor(bgr336, cv2.COLOR_BGR2RGB).astype(np.float32); x = (rgb - MEAN) / STD
    out = np.zeros((pad, pad, 3), np.float32); out[:336, :336] = x
    return torch.from_numpy(out.transpose(2, 0, 1).copy())[None]

def jpeg_roundtrip(bgr336, q):
    ok, enc = cv2.imencode(".jpg", bgr336, [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(enc, cv2.IMREAD_COLOR), len(enc)

def iou_matrix(a, b):
    area = lambda x: (x[:, 2] - x[:, 0]).clamp(min=0) * (x[:, 3] - x[:, 1]).clamp(min=0)
    lt = torch.max(a[:, None, :2], b[None, :, :2]); rb = torch.min(a[:, None, 2:], b[None, :, 2:]); wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]; return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)

def agree(gt, pr, thr=0.5, iou_thr=0.5):
    gb, gc, gs = gt; pb, pc, ps = pr; gk = gs >= thr; pk = ps >= thr
    gb, gc, pb, pc = gb[gk], gc[gk], pb[pk], pc[pk]; tp = 0; used = set()
    if len(gb) and len(pb):
        iou = iou_matrix(gb, pb)
        for gi in range(len(gb)):
            best, bj = 0.0, -1
            for pj in range(len(pb)):
                if pj in used or int(pc[pj]) != int(gc[gi]): continue
                v = float(iou[gi, pj])
                if v > best: best, bj = v, pj
            if best >= iou_thr: tp += 1; used.add(bj)
    return tp, len(gb), len(pb)

def summarize(rows):
    tp = sum(r[0] for r in rows); ng = sum(r[1] for r in rows); npd = sum(r[2] for r in rows)
    p = tp / npd if npd else 0.0; r_ = tp / ng if ng else 0.0; return p, r_, (2 * p * r_ / (p + r_) if p + r_ else 0.0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/data/jin1625/eva_k4/detcheck"); ap.add_argument("--jpeg_q", default="10,20,30,50,75,90")
    args = ap.parse_args()
    import glob as _g, importlib, importlib.util, shutil
    BASE = "/data/jin1625/eva_det/det"; STUB = "/data/jin1625/eva_det/stubs"; CKPT = "/data/jin1625/eva_front/eva_coco_det.pth"
    orig = os.path.dirname(importlib.util.find_spec("detectron2").origin)
    for f in _g.glob(f"{orig}/_C*.so"): shutil.copy(f, f"{BASE}/detectron2/")
    sys.path.insert(0, STUB); sys.path.insert(0, BASE)
    from detectron2.config import LazyConfig, instantiate
    from detectron2.structures import ImageList
    from detectron2.modeling.meta_arch.rcnn import GeneralizedRCNN
    cfg = LazyConfig.load(f"{BASE}/projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py"); cfg.model.backbone.net.use_act_checkpoint = False
    model = instantiate(cfg.model); ck = torch.load(CKPT, map_location="cpu"); ck = ck.get("model", ck)
    r = model.load_state_dict(ck, strict=False); assert not r.missing_keys and not r.unexpected_keys, "가중치 키 불일치"; del ck
    model = model.eval().cuda()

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
    n = len(glob.glob(f"{args.dir}/ref/*.npy")); print("이미지", n, "장")
    ref = [torch.from_numpy(np.load(f"{args.dir}/ref/{i:03d}.npy")).cuda() for i in range(n)]
    imgs = [cv2.imread(f"{args.dir}/img336/{i:03d}.png") for i in range(n)]
    cap = {}; hk = model.backbone.net.blocks[3].register_forward_hook(lambda m, a, o: cap.__setitem__("o", o.detach()))
    with torch.no_grad(): full0 = model.backbone(norm_pad(imgs[0]).cuda())
    hk.remove(); mine = cap["o"].permute(0, 3, 1, 2)
    print("무결성(첫 장): 포크 모델 앞4블록 vs ref 상대 L2 = %.2e" % float(torch.linalg.norm(mine - ref[0]) / torch.linalg.norm(ref[0])))
    gts = [head(from_block4(ref[i]), norm_pad(imgs[i]).cuda()) for i in range(n)]
    print("기준(원본 특징) 검출: 장당 평균 %.1f개, 점수>=0.5 장당 %.1f개" % (np.mean([len(g[2]) for g in gts]), np.mean([int((g[2] >= 0.5).sum()) for g in gts])))
    results = []
    for d in sorted(glob.glob(f"{args.dir}/recon_*")):
        kib = np.mean(json.load(open(f"{d}/bytes.json"))) / 1024; rows = []
        for i in range(n):
            rec = torch.from_numpy(np.load(f"{d}/{i:03d}.npy")).cuda(); rows.append(agree(gts[i], head(from_block4(rec), norm_pad(imgs[i]).cuda())))
        results.append((os.path.basename(d).replace("recon_", "FCM "), kib, *summarize(rows)))
    for q in [int(x) for x in args.jpeg_q.split(",")]:
        rows = []; kb = []
        for i in range(n):
            dec, nb = jpeg_roundtrip(imgs[i], q); kb.append(nb); x = norm_pad(dec).cuda()
            with torch.no_grad(): feats = model.backbone(x)
            rows.append(agree(gts[i], head(feats, x)))
        results.append((f"JPEG q{q}", np.mean(kb) / 1024, *summarize(rows)))
    print("\n방식              평균크기(KiB)  정밀도  재현율   F1   (원본 특징 검출 대비, 점수>=0.5·IoU>=0.5·같은 클래스)")
    for name, kib, p, r_, f1 in sorted(results, key=lambda t: t[1]): print(f"{name:18s} {kib:10.1f}   {p:6.3f}  {r_:6.3f}  {f1:6.3f}")
    print("\n끝")

if __name__ == "__main__":
    try: main()
    except Exception as e: print("\n실패:", repr(e)[:400]); print("".join(traceback.format_exc().splitlines(True)[-10:])); sys.exit(1)
