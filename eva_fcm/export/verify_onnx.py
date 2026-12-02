import argparse, glob, hashlib, json, os, shutil, sys
import numpy as np

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def op_counts(m):
    c = {}
    for n in m.graph.node: c[n.op_type] = c.get(n.op_type, 0) + 1
    return dict(sorted(c.items()))

def compare(path, bundle, tag):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); out = []
    for f in sorted(glob.glob(f"{bundle}/samples/input_*.npy")):
        i = os.path.basename(f)[len("input_"):-len(".npy")]; x = np.load(f); ref = np.load(f"{bundle}/samples/output_torch_{i}.npy")
        y = sess.run(None, {"features": x})[0]
        out.append({"sample": i, "max_abs_diff": float(np.abs(y - ref).max()), "rel_l2": float(np.linalg.norm(y - ref) / np.linalg.norm(ref)), "out_shape": list(y.shape)})
    print(f"[{tag}] ORT 대 PyTorch(CPU) 샘플별:", [(o["sample"], "%.2e" % o["max_abs_diff"], "%.2e" % o["rel_l2"]) for o in out]); return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bundle", default="/data/jin1625/eva_k4/bundle_fenet_L100_20k"); ap.add_argument("--simplify", action="store_true")
    a = ap.parse_args(); import onnx
    spec_p = f"{a.bundle}/spec.json"; spec = json.load(open(spec_p)); path = f"{a.bundle}/{spec['onnx']}"
    shutil.copy(spec_p, spec_p + ".bak"); m = onnx.load(path); onnx.checker.check_model(m)
    spec["onnxruntime_vs_torch"] = compare(path, a.bundle, "원본 ONNX"); n0 = len(m.graph.node); print("원본 노드", n0, op_counts(m))
    if a.simplify:
        try:
            from onnxsim import simplify
            ms, ok = simplify(m); assert ok, "단순화 후 검증 실패"
            sp = path.replace(".onnx", "_sim.onnx"); onnx.save(ms, sp); onnx.checker.check_model(ms)
            res = compare(sp, a.bundle, "단순화 ONNX"); print("단순화 노드", len(ms.graph.node), op_counts(ms))
            spec["simplified"] = {"onnx": os.path.basename(sp), "bytes": os.path.getsize(sp), "sha256": sha256(sp), "n_nodes": len(ms.graph.node), "ops": op_counts(ms), "onnxruntime_vs_torch": res, "tool": "onnxsim"}
        except ImportError: print("onnxsim 이 없어 단순화는 생략합니다 (pip install --user onnxsim)")
    json.dump(spec, open(spec_p, "w"), ensure_ascii=False, indent=2); print("spec.json 갱신 (백업: spec.json.bak)")

if __name__ == "__main__": main()
