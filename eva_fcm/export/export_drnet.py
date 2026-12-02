import argparse, hashlib, inspect, json, os, shutil, sys
import numpy as np, torch, torch.nn as nn

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

class Wrap(nn.Module):
    def __init__(self, dec, out_shape): super().__init__(); self.dec = dec; self.out_shape = tuple(out_shape)
    def forward(self, y):
        o = self.dec(self.out_shape, y)["features"]
        o = o[0] if isinstance(o, (list, tuple)) else o
        return o.reshape(self.out_shape)

def build_and_export(w, y_samples, out_dir, name, opset, ref_feats=None):
    os.makedirs(f"{out_dir}/golden", exist_ok=True); w = w.eval(); info = {}
    with torch.no_grad(): o0 = w(y_samples[0])
    info["input"] = {"name": "y", "dtype": "float32", "layout": "NCHW", "shape": list(y_samples[0].shape)}
    info["output"] = {"name": "features", "dtype": "float32", "layout": "NCHW", "shape": list(o0.shape)}
    ts = f"{out_dir}/{name}.pt"
    with torch.no_grad(): torch.jit.trace(w, y_samples[0], check_trace=False).save(ts)
    info["torchscript"] = {"file": os.path.basename(ts), "bytes": os.path.getsize(ts), "sha256": sha256(ts)}
    ox = f"{out_dir}/{name}.onnx"; kw = dict(input_names=["y"], output_names=["features"], opset_version=opset, do_constant_folding=True)
    try:
        try: torch.onnx.export(w, y_samples[0], ox, dynamo=False, **kw)
        except TypeError: torch.onnx.export(w, y_samples[0], ox, **kw)
        info["onnx"] = {"file": os.path.basename(ox), "bytes": os.path.getsize(ox), "sha256": sha256(ox), "opset": opset}
    except Exception as e: info["onnx"] = f"내보내기 실패: {repr(e)[:200]}"
    t = torch.jit.load(ts); errs = []
    for i, y in enumerate(y_samples):
        with torch.no_grad(): ot = w(y); oj = t(y)
        errs.append(float((ot - oj).abs().max()))
        np.save(f"{out_dir}/golden/drnet_in_{i}.npy", y.numpy().astype(np.float32)); np.save(f"{out_dir}/golden/drnet_out_{i}.npy", ot.numpy().astype(np.float32))
        if ref_feats is not None: info.setdefault("rel_l2_to_original_features", []).append(float(torch.linalg.norm(ot - ref_feats[i]) / torch.linalg.norm(ref_feats[i])))
    info["torchscript_vs_python_max_abs_diff"] = errs
    return info

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg_dir", default="configs_eva_img_L100"); ap.add_argument("--ckpt_dir", default="save/eva_img_L100")
    ap.add_argument("--golden", default="/data/jin1625/eva_k4/bundle_fenet_L100_20k/golden"); ap.add_argument("--ref", default="/data/jin1625/eva_k4/bundle_fenet_L100_20k/samples")
    ap.add_argument("--out", default="/data/jin1625/eva_k4/bundle_drnet_L100_20k"); ap.add_argument("--opset", type=int, default=13); ap.add_argument("--note", default="2만 장 학습(L100, 22 에폭 최종)")
    a = ap.parse_args(); sys.path.insert(0, os.getcwd())
    from src.training_config import load_training_config
    from src.lmsfcv2_second_stage import DRNet
    from utils import load_checkpoint_decoder
    cfg = load_training_config(a.cfg_dir, "first_stage.yaml", "single_layer", "eva_k4")["fedrnet"]
    dec = DRNet(cfg).eval(); r = load_checkpoint_decoder(f"{a.ckpt_dir}/eva_k4_dec.pth", dec, "cpu"); dec = r if isinstance(r, nn.Module) else dec
    out_shape = (1, 1408, 22, 22)
    ys = []; refs = []; names = []
    for i in range(3):
        for qp in (20, 25):
            ys.append(torch.from_numpy(np.load(f"{a.golden}/recon_{i}_qp{qp}.npy")).float().reshape(1, 256, 12, 12)); names.append(f"sample{i}_qp{qp}")
            refs.append(torch.from_numpy(np.load(f"{a.ref}/input_{i}.npy")).float().reshape(out_shape))
    info = build_and_export(Wrap(dec, out_shape), ys, a.out, "drnet_eva_k4", a.opset, refs)
    info["golden_order"] = names; info["weights"] = {"file": f"{a.ckpt_dir}/eva_k4_dec.pth", "sha256": sha256(f"{a.ckpt_dir}/eva_k4_dec.pth"), "note": a.note + ", FENet(eva_k4_enc.pth)과 같은 학습의 짝"}
    shutil.copy(f"{a.ckpt_dir}/eva_k4_dec.pth", f"{a.out}/eva_k4_dec.pth")
    try:
        src = [f"# DRNet 클래스 소스 ({inspect.getsourcefile(DRNet)})\n" + inspect.getsource(DRNet)]
        for base in DRNet.__mro__[1:3]:
            if base.__module__.split(".")[0] != "torch": src.append(f"\n# 부모 {base.__name__} ({inspect.getsourcefile(base)})\n" + inspect.getsource(base))
        open(f"{a.out}/drnet_source.py.txt", "w").write("\n".join(src))
    except (TypeError, OSError) as e: open(f"{a.out}/drnet_source.py.txt", "w").write(f"소스를 읽을 수 없음: {e}")
    json.dump(info, open(f"{a.out}/spec.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: info[k] for k in ("input", "output", "onnx", "torchscript_vs_python_max_abs_diff", "rel_l2_to_original_features")}, ensure_ascii=False, indent=1)); print("번들 저장:", a.out)

if __name__ == "__main__": main()
