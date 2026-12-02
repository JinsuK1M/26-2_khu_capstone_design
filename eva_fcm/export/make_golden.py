import inspect, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd())
import fcm_l37 as F

B = sys.argv[1] if len(sys.argv) > 1 else "/data/jin1625/eva_k4/bundle_fenet_L100_20k"
OUT = f"{B}/golden"; os.makedirs(OUT, exist_ok=True)

names = ["quantize", "dequantize", "hm_encode", "hm_decode", "compress", "decompress", "tensor_to_frame", "inv_uniform_quant", "tiled_to_tensor", "compute_frame_resolution", "uniform_quant", "tensor_to_tiled"]
buf = [f"# fcm_l37.py 경로: {F.__file__}", f"# N_BIT = {getattr(F, 'N_BIT', '?')} | HM 경로 = {getattr(F, 'HM', '?')}", ""]
for n in names:
    fn = getattr(F, n, None)
    if fn is None: buf.append(f"# {n}: fcm_l37 안에 없음\n"); continue
    try: buf.append(f"# ---- {n}  ({inspect.getsourcefile(fn)})\n" + inspect.getsource(fn) + "\n")
    except (TypeError, OSError) as e: buf.append(f"# ---- {n}: 소스를 읽을 수 없음 ({e})\n")
open(f"{OUT}/fcm_functions_source.py.txt", "w").write("\n".join(buf))

meta = {"설명": "y(float32 256x12x12) -> quantize -> 정수 프레임 -> hm_encode(QP) -> hm_decode -> dequantize(std, mean) 의 기준값. 프레임 .yuv는 16비트 little-endian(<u2) 4:0:0 한 장이며 HM 입력 그대로",
        "복원에 필요한 값": "std, mean (float, y 전체의 표준편차와 평균). 프레임 크기는 채널·공간 크기로부터 고정(compute_frame_resolution)", "samples": {}}
for i in range(3):
    y = torch.from_numpy(np.load(f"{B}/samples/output_torch_{i}.npy"))[0]
    frame = np.asarray(F.quantize(y)); std, mean = float(y.std()), float(y.mean())
    np.save(f"{OUT}/y_{i}.npy", y.numpy().astype(np.float32)); np.save(f"{OUT}/frame_{i}.npy", frame.astype(np.uint16)); frame.astype("<u2").tofile(f"{OUT}/frame_{i}.yuv")
    m = {"y_shape": list(y.shape), "frame_shape": list(frame.shape), "frame_min": int(frame.min()), "frame_max": int(frame.max()),
         "y_min": float(y.min()), "y_max": float(y.max()), "std": std, "mean": mean}
    for qp in (20, 25):
        bits = F.hm_encode(frame, qp); open(f"{OUT}/frame_{i}_qp{qp}.bin", "wb").write(bits)
        dec = np.asarray(F.hm_decode(bits, *frame.shape)); np.save(f"{OUT}/frame_{i}_qp{qp}_decoded.npy", dec.astype(np.uint16))
        rec = F.dequantize(dec, *y.shape, std, mean); np.save(f"{OUT}/recon_{i}_qp{qp}.npy", torch.as_tensor(rec).numpy().astype(np.float32))
        m[f"qp{qp}"] = {"bin_bytes": len(bits), "decoded_vs_frame_mean_abs_diff": float(np.abs(dec.astype(float) - frame.astype(float)).mean())}
    meta["samples"][str(i)] = m
    print(f"샘플 {i}: y {tuple(y.shape)} -> 프레임 {frame.shape} (값 {frame.min()}~{frame.max()}) | std {std:.4f} mean {mean:.4f} | QP20 {m['qp20']['bin_bytes']} B, QP25 {m['qp25']['bin_bytes']} B")
json.dump(meta, open(f"{OUT}/golden.json", "w"), ensure_ascii=False, indent=1)
print("저장:", OUT)
