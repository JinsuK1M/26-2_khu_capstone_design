import argparse, json, os, random, sys

def select_images(ann_path, n=500, seed=20261106):
    d = json.load(open(ann_path)); info = {i["id"]: i for i in d["images"]}
    ids = sorted(info); l = list(ids); random.Random(seed).shuffle(l)
    return [{"id": i, "file_name": info[i]["file_name"], "width": info[i]["width"], "height": info[i]["height"]} for i in l[:n]]

def save_atomic(path, arr):
    import numpy as np
    tmp = f"{path}.tmp{os.getpid()}.npy"; np.save(tmp, arr); os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--qps", default="20,25"); ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="/data/jin1625/eva_k4/mapcheck"); ap.add_argument("--coco", default="/data/jin1625/coco")
    ap.add_argument("--front", default="/data/jin1625/eva_front/front4.pth"); args = ap.parse_args()
    import cv2, numpy as np, torch
    sys.path.insert(0, os.getcwd()); sys.path.insert(0, "/data/jin1625/eva_front")
    from fcm_l37 import quantize, dequantize, hm_encode, hm_decode
    from utils import load_checkpoint_encoder, load_checkpoint_decoder
    from src.training_config import load_training_config
    from src.lmsfcv2_second_stage import FENet, DRNet
    from data.dataset import eva_preprocess
    from eva_front_tools import EvaFrontModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = select_images(f"{args.coco}/annotations/instances_val2017.json", args.n)
    for sub in ("img336", "ref"): os.makedirs(f"{args.out}/{sub}", exist_ok=True)
    json.dump(meta, open(f"{args.out}/meta.json", "w"))
    front = EvaFrontModel(args.front, dev); refs = []
    for i, m in enumerate(meta):
        rp = f"{args.out}/ref/{i:03d}.npy"
        if os.path.exists(rp):
            try: refs.append(torch.from_numpy(np.load(rp))); continue
            except Exception: pass
        bgr = cv2.imread(f"{args.coco}/val2017/{m['file_name']}", cv2.IMREAD_COLOR)
        cv2.imwrite(f"{args.out}/img336/{i:03d}.png", cv2.resize(bgr, (336, 336), interpolation=cv2.INTER_LINEAR))
        ref = front.input_to_features([{"image": eva_preprocess(bgr)}], dev)["data"]["k4"].cpu()
        save_atomic(rp, ref.numpy().astype(np.float32)); refs.append(ref)
    print(f"이미지 {len(meta)}장 원본 특징 준비 완료 -> {args.out}", flush=True)
    qps = [int(q) for q in args.qps.split(",")]
    for spec in [s for s in args.models.split(";") if s]:
        tag, rest = spec.split("="); cfgd, ckd = rest.split(",")
        cfg = load_training_config(cfgd, "first_stage.yaml", "single_layer", "eva_k4")["fedrnet"]
        enc, dec = FENet(cfg).eval(), DRNet(cfg).eval()
        r1 = load_checkpoint_encoder(f"{ckd}/eva_k4_enc.pth", enc, "cpu"); r2 = load_checkpoint_decoder(f"{ckd}/eva_k4_dec.pth", dec, "cpu")
        enc = r1 if isinstance(r1, torch.nn.Module) else enc; dec = r2 if isinstance(r2, torch.nn.Module) else dec
        for qp in qps: os.makedirs(f"{args.out}/recon_{tag}_QP{qp}", exist_ok=True)
        for i, x in enumerate(refs):
            todo = [qp for qp in qps if not (os.path.exists(f"{args.out}/recon_{tag}_QP{qp}/{i:03d}.bytes") and os.path.exists(f"{args.out}/recon_{tag}_QP{qp}/{i:03d}.npy"))]
            if not todo: continue
            with torch.no_grad():
                y = enc([x]); C, H, W = y.shape[-3:]; frame = quantize(y); std, mean = float(y.std()), float(y.mean())
                for qp in todo:
                    bits = hm_encode(frame, qp); rec = dec(tuple(x.shape), dequantize(hm_decode(bits, *frame.shape), C, H, W, std, mean))["features"]
                    rec = rec[0] if isinstance(rec, (list, tuple)) else rec; od = f"{args.out}/recon_{tag}_QP{qp}"
                    save_atomic(f"{od}/{i:03d}.npy", rec.reshape(x.shape).numpy().astype(np.float32)); open(f"{od}/{i:03d}.bytes", "w").write(str(len(bits)))
            if i % 50 == 0: print(f"  {tag}: {i + 1}/{len(refs)}", flush=True)
        for qp in qps:
            od = f"{args.out}/recon_{tag}_QP{qp}"; sizes = [int(open(p).read()) for p in sorted(os.path.join(od, f) for f in os.listdir(od) if f.endswith(".bytes"))]
            print(f"{tag} QP{qp}: payload 평균 {np.mean(sizes) / 1024:.1f} KiB (최소 {min(sizes) / 1024:.1f}, 최대 {max(sizes) / 1024:.1f}), {len(sizes)}장", flush=True)
    print("준비 완료")

if __name__ == "__main__": main()
