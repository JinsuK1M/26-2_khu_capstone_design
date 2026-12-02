import argparse, json, os, sys
import cv2, lmdb, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "/data/jin1625/eva_front")
from fcm_l37 import quantize, dequantize, hm_encode, hm_decode
from utils import load_checkpoint_encoder, load_checkpoint_decoder
from src.training_config import load_training_config
from src.lmsfcv2_second_stage import FENet, DRNet
from data.dataset import eva_preprocess
from eva_front_tools import EvaFrontModel

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True)
ap.add_argument("--qps", default="20,25"); ap.add_argument("--n", type=int, default=50)
ap.add_argument("--out", default="/data/jin1625/eva_k4/detcheck")
ap.add_argument("--front", default="/data/jin1625/eva_front/front4.pth")
ap.add_argument("--val_lmdb", default="data/fcm_traindata_fe1/validation.lmdb")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
env = lmdb.open(args.val_lmdb, readonly=True, lock=False)
with env.begin() as txn: items = sorted([(k.decode(), bytes(v)) for k, v in txn.cursor()])[: args.n]
for sub in ("img336", "ref"): os.makedirs(f"{args.out}/{sub}", exist_ok=True)
front = EvaFrontModel(args.front, dev); refs = []
for i, (k, v) in enumerate(items):
    bgr = cv2.imdecode(np.frombuffer(v, np.uint8), cv2.IMREAD_COLOR)
    cv2.imwrite(f"{args.out}/img336/{i:03d}.png", cv2.resize(bgr, (336, 336), interpolation=cv2.INTER_LINEAR))
    ref = front.input_to_features([{"image": eva_preprocess(bgr)}], dev)["data"]["k4"].cpu()
    np.save(f"{args.out}/ref/{i:03d}.npy", ref.numpy().astype(np.float32)); refs.append(ref)
print(f"이미지 {len(items)}장, 원본 특징 저장 완료 -> {args.out}", flush=True)
qps = [int(q) for q in args.qps.split(",")]
for spec in args.models.split(";"):
    tag, rest = spec.split("="); cfgd, ckd = rest.split(",")
    cfg = load_training_config(cfgd, "first_stage.yaml", "single_layer", "eva_k4")["fedrnet"]
    enc, dec = FENet(cfg).eval(), DRNet(cfg).eval()
    r1 = load_checkpoint_encoder(f"{ckd}/eva_k4_enc.pth", enc, "cpu"); r2 = load_checkpoint_decoder(f"{ckd}/eva_k4_dec.pth", dec, "cpu")
    enc = r1 if isinstance(r1, torch.nn.Module) else enc; dec = r2 if isinstance(r2, torch.nn.Module) else dec
    for qp in qps:
        od = f"{args.out}/recon_{tag}_QP{qp}"; os.makedirs(od, exist_ok=True); sizes = []
        for i, x in enumerate(refs):
            with torch.no_grad():
                y = enc([x]); C, H, W = y.shape[-3:]; frame = quantize(y); std, mean = float(y.std()), float(y.mean())
                bits = hm_encode(frame, qp); rec = dec(tuple(x.shape), dequantize(hm_decode(bits, *frame.shape), C, H, W, std, mean))["features"]
                rec = rec[0] if isinstance(rec, (list, tuple)) else rec
            np.save(f"{od}/{i:03d}.npy", rec.reshape(x.shape).numpy().astype(np.float32)); sizes.append(len(bits))
        json.dump(sizes, open(f"{od}/bytes.json", "w"))
        print(f"{tag} QP{qp}: payload 평균 {np.mean(sizes) / 1024:.1f} KiB (최소 {min(sizes) / 1024:.1f}, 최대 {max(sizes) / 1024:.1f})", flush=True)
print("준비 완료")
