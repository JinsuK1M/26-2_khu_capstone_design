import argparse, hashlib, json, os, sys
import numpy as np, torch, torch.nn as nn

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

class Wrap(nn.Module):
    def __init__(self, enc): super().__init__(); self.enc = enc
    def forward(self, x):
        y = self.enc([x]); y = y[0] if isinstance(y, (list, tuple)) else y
        return y if y.dim() == 4 else y.unsqueeze(0)

def export_and_verify(w, samples, out_dir, name, opset):
    os.makedirs(f"{out_dir}/samples", exist_ok=True); onnx_path = f"{out_dir}/{name}.onnx"
    w = w.eval(); x0 = samples[0]
    with torch.no_grad(): y0 = w(x0)
    kw = dict(input_names=["features"], output_names=["y"], opset_version=opset, do_constant_folding=True)
    try: torch.onnx.export(w, x0, onnx_path, dynamo=False, **kw)
    except TypeError: torch.onnx.export(w, x0, onnx_path, **kw)
    info = {"onnx": os.path.basename(onnx_path), "onnx_bytes": os.path.getsize(onnx_path), "onnx_sha256": sha256(onnx_path), "opset": opset,
            "input": {"name": "features", "dtype": "float32", "layout": "NCHW", "shape": list(x0.shape)},
            "output": {"name": "y", "dtype": "float32", "layout": "NCHW", "shape": list(y0.shape)}}
    try:
        import onnx
        m = onnx.load(onnx_path); onnx.checker.check_model(m); ops = {}
        for n in m.graph.node: ops[n.op_type] = ops.get(n.op_type, 0) + 1
        info["ops"] = dict(sorted(ops.items())); info["n_nodes"] = len(m.graph.node)
    except ImportError:
        info["ops"] = "onnx 패키지 없음 (연산 목록 생략)"; info["n_nodes"] = -1
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]); errs = []
        for i, s in enumerate(samples):
            with torch.no_grad(): yt = w(s).numpy()
            yo = sess.run(None, {"features": s.numpy()})[0]; errs.append(float(np.abs(yt - yo).max()))
            np.save(f"{out_dir}/samples/input_{i}.npy", s.numpy().astype(np.float32)); np.save(f"{out_dir}/samples/output_torch_{i}.npy", yt.astype(np.float32))
        info["onnxruntime_vs_torch_max_abs_diff"] = errs
    except ImportError:
        info["onnxruntime_vs_torch_max_abs_diff"] = "onnxruntime 없음 (검증 생략)"
        for i, s in enumerate(samples):
            with torch.no_grad(): np.save(f"{out_dir}/samples/input_{i}.npy", s.numpy().astype(np.float32)); np.save(f"{out_dir}/samples/output_torch_{i}.npy", w(s).numpy().astype(np.float32))
    return info

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg_dir", default="configs_eva_img_L100"); ap.add_argument("--ckpt_dir", default="save/eva_img_L100")
    ap.add_argument("--samples", default="/data/jin1625/eva_k4/mapcheck/ref"); ap.add_argument("--n_samples", type=int, default=3)
    ap.add_argument("--out", default="/data/jin1625/eva_k4/bundle_fenet_L100_20k"); ap.add_argument("--opset", type=int, default=13)
    args = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    from src.training_config import load_training_config
    from src.lmsfcv2_second_stage import FENet
    from utils import load_checkpoint_encoder
    cfg = load_training_config(args.cfg_dir, "first_stage.yaml", "single_layer", "eva_k4")["fedrnet"]
    enc = FENet(cfg).eval(); r = load_checkpoint_encoder(f"{args.ckpt_dir}/eva_k4_enc.pth", enc, "cpu"); enc = r if isinstance(r, nn.Module) else enc
    samples = [torch.from_numpy(np.load(f"{args.samples}/{i:03d}.npy")).float() for i in range(args.n_samples)]
    info = export_and_verify(Wrap(enc), samples, args.out, "fenet_eva_k4", args.opset)
    info["weights"] = {"file": f"{args.ckpt_dir}/eva_k4_enc.pth", "sha256": sha256(f"{args.ckpt_dir}/eva_k4_enc.pth"), "note": "2만 장 학습(L100, 22 에폭 최종), M=256 P=512 블록 2개"}
    info["after_fenet"] = "y(float32, 256x12x12)는 CPU에서 10비트 양자화 후 192x192 프레임(12x12 타일 16x16개)에 배치하고 HM 인트라로 부호화 (fcm_l37.py의 quantize/hm_encode와 같은 방식)"
    json.dump(info, open(f"{args.out}/spec.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: info[k] for k in ("onnx", "onnx_bytes", "input", "output", "n_nodes", "ops", "onnxruntime_vs_torch_max_abs_diff")}, ensure_ascii=False, indent=1)); print("번들 저장:", args.out)

if __name__ == "__main__": main()
