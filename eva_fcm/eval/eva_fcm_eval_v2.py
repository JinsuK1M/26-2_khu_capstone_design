import argparse, glob, os, sys, numpy as np, torch
sys.path.insert(0, os.getcwd())
from fcm_l37 import quantize, dequantize, hm_encode, hm_decode
from utils import load_checkpoint_encoder, load_checkpoint_decoder
from src.training_config import load_training_config
from src.lmsfcv2_second_stage import FENet, DRNet

ap = argparse.ArgumentParser()
ap.add_argument("--cfg_dir", required=True)
ap.add_argument("--ckpt_dir", required=True)
ap.add_argument("--feat_dir", required=True)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--qps", default="20,25")
ap.add_argument("--var", type=float, default=0.442)
ap.add_argument("--save_dir", default="")
ap.add_argument("--save_qp", type=int, default=20)
args = ap.parse_args()

cfg = load_training_config(args.cfg_dir, "first_stage.yaml", "single_layer", "eva_k4")["fedrnet"]
enc, dec = FENet(cfg).eval(), DRNet(cfg).eval()
r1 = load_checkpoint_encoder(f"{args.ckpt_dir}/eva_k4_enc.pth", enc, "cpu")
r2 = load_checkpoint_decoder(f"{args.ckpt_dir}/eva_k4_dec.pth", dec, "cpu")
enc = r1 if isinstance(r1, torch.nn.Module) else enc
dec = r2 if isinstance(r2, torch.nn.Module) else dec

files = sorted(glob.glob(f"{args.feat_dir}/**/*.npy", recursive=True))
st = torch.get_rng_state(); torch.manual_seed(0); perm = torch.randperm(len(files)).tolist(); torch.set_rng_state(st)
val = [files[i] for i in perm[:100]][: args.n]
qps = [int(q) for q in args.qps.split(",")]
res = {"noHM": []}; res.update({qp: [] for qp in qps}); idx = []

def rel(rec, x): return float(torch.linalg.norm(rec - x) / torch.linalg.norm(x))
with torch.no_grad():
    for k, f in enumerate(val):
        a = np.load(f); x = torch.from_numpy(a.reshape(-1, *a.shape[-3:])[:1].astype(np.float32))
        y = enc([x]); C, H, W = y.shape[-3:]; frame = quantize(y)
        std, mean = float(y.std()), float(y.mean())
        if k == 0: print(f"[첫 장 확인] 입력 {tuple(x.shape)} | FENet 출력 {tuple(y.shape)} | 프레임 {frame.shape}")
        def restore(fr):
            r = dec(tuple(x.shape), dequantize(fr, C, H, W, std, mean))["features"]
            r = r[0] if isinstance(r, (list, tuple)) else r
            return r.reshape(x.shape)
        rec0 = restore(frame); res["noHM"].append((0.0, rel(rec0, x), float(((rec0 - x) ** 2).mean())))
        if k == 0: print(f"[첫 장 확인] 복원 {tuple(rec0.shape)}")
        for qp in qps:
            bits = hm_encode(frame, qp); rec = restore(hm_decode(bits, *frame.shape))
            res[qp].append((len(bits) / 1024.0, rel(rec, x), float(((rec - x) ** 2).mean())))
            if args.save_dir and qp == args.save_qp:
                nm = os.path.splitext(os.path.basename(f))[0]
                os.makedirs(f"{args.save_dir}/ref", exist_ok=True); os.makedirs(f"{args.save_dir}/recon", exist_ok=True)
                np.save(f"{args.save_dir}/ref/{nm}.npy", x.numpy().astype(np.float32)); np.save(f"{args.save_dir}/recon/{nm}.npy", rec.numpy().astype(np.float32))
                idx.append({"image_id": nm, "payload_bytes": len(bits), "rel_l2": rel(rec, x)})
print(f"\n== {args.ckpt_dir} (M={cfg['M']}, 검증 {len(val)}장 평균) ==")
r = np.array(res["noHM"]); print(f"  HM 없이(양자화만): 상대L2 {r[:,1].mean():.4f} | MSE/분산 {r[:,2].mean()/args.var:.3f}")
for qp in qps:
    r = np.array(res[qp])
    print(f"  HM QP{qp}: payload {r[:,0].mean():.1f} KiB (최소 {r[:,0].min():.1f}, 최대 {r[:,0].max():.1f}) | 상대L2 {r[:,1].mean():.4f} | MSE/분산 {r[:,2].mean()/args.var:.3f}")

if args.save_dir:
    import json; json.dump(idx, open(f"{args.save_dir}/index.json", "w"), indent=1); print(f"  [저장] ref/recon {len(idx)}쌍 -> {args.save_dir} (QP{args.save_qp})")
