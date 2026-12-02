"""EVA k=4 + FCM(L100 2만 장, QP20) 서버 연결 확인 (README 4~5단계).

진수 보드 묶음(eva01_L100_20k_qp20_board_handoff)의 stream.bin을 서버 경로로 복원해서
  HM 복호 → 역양자화·통계 복원 → DRNet → blocks[4]부터 최종 검출
까지 실행하고, 압축 없는 특징으로 검출한 결과와 비교한다.

비교하는 세 경로 (모두 같은 사진, 같은 서버 코드로 blocks[4]부터 실행):
  reference : k4_feature_cpu.npy  (PyTorch CPU 앞 4블록, 압축 없음)
  npu_raw   : k4_feature_npu.npy  (보드 NPU 앞 4블록, 압축 없음)
  fcm       : stream.bin → HM → 복원 → DRNet (보드 NPU 앞 4블록 → FENet → 10비트 → HM QP20)

실행 (EVA-01/det 폴더에서, eva_server.py와 같은 폴더에 이 파일을 둘 것):
  python ~/eva/eva_fcm_check.py --ckpt ~/eva/eva_coco_det.pth \
      --handoff ~/eva/handoff_qp20 --drnet ~/eva/drnet/drnet_eva_k4.pt \
      --hm-decoder <TAppDecoderStatic 경로> --device mps
"""
import argparse
import os
import sys

if "mps" in sys.argv:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eva_server import EvaTail, FcmDecoder, compute_frame_resolution, dequantize_frame  # noqa: E402


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def compare(base, other, thr):
    a = [d for d in base if d["conf"] >= thr]
    b = [d for d in other if d["conf"] >= thr]
    used, pairs, missed = set(), [], []
    for d in a:
        best, bj = 0.0, -1
        for j, e in enumerate(b):
            if j not in used and e["cls"] == d["cls"]:
                v = iou(d["box"], e["box"])
                if v > best:
                    best, bj = v, j
        if bj >= 0 and best >= 0.5:
            used.add(bj)
            e = b[bj]
            pairs.append({"cls": d["cls"], "conf_a": d["conf"], "conf_b": e["conf"], "iou": round(best, 4),
                          "box_max_abs_px": max(abs(p - q) for p, q in zip(d["box"], e["box"]))})
        else:
            missed.append((d["cls"], d["conf"]))
    return {"thr": thr, "count_a": len(a), "count_b": len(b), "matched": len(pairs),
            "only_in_a": missed, "only_in_b": [(e["cls"], e["conf"]) for j, e in enumerate(b) if j not in used],
            "max_abs_score_diff": max((abs(p["conf_a"] - p["conf_b"]) for p in pairs), default=0.0),
            "min_iou": min((p["iou"] for p in pairs), default=None),
            "max_box_abs_px": max((p["box_max_abs_px"] for p in pairs), default=0.0), "pairs": pairs}


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return {"relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
            "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), "max_abs": float(np.abs(a - b).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--handoff", required=True, help="진수 보드 묶음을 푼 폴더 (payload/, reference/, codec/)")
    ap.add_argument("--drnet", required=True, help="drnet_eva_k4.pt 또는 .onnx")
    ap.add_argument("--hm-decoder", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--out", default="~/eva/fcm_check")
    args = ap.parse_args()

    H = os.path.expanduser(args.handoff)
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    meta = json.load(open(os.path.join(H, "payload", "metadata.json")))
    bits = open(os.path.join(H, "payload", "stream.bin"), "rb").read()
    ref = {n: np.load(os.path.join(H, "reference", f"{n}.npy")) for n in
           ("k4_feature_cpu", "k4_feature_npu", "latent_after_hm")}
    report = {"bitstream_bytes": len(bits), "qp": meta.get("qp"), "device": args.device}

    # 1) HM 복호 · 역양자화가 보드 기준 배열과 같은지
    fcm = FcmDecoder(args.drnet, args.hm_decoder, args.device)
    fh, fw = compute_frame_resolution(*fcm.latent_shape)
    frame = fcm.hm_decode(bits, fh, fw)
    board_dec = np.fromfile(os.path.join(H, "codec", "decoded10.yuv"), "<u2")[: fh * fw].reshape(fh, fw)
    lat = dequantize_frame(frame, *fcm.latent_shape, meta["std"], meta["mean"]).numpy()
    report["hm_decode_equals_board"] = bool(np.array_equal(frame, board_dec))
    report["latent_equals_board"] = bool(np.array_equal(lat.astype(np.float32), ref["latent_after_hm"]))
    print(f"[1] HM 복호 = 보드 decoded10: {report['hm_decode_equals_board']}, "
          f"복원 latent = latent_after_hm: {report['latent_equals_board']}")

    # 2) DRNet
    feat_fcm, t_fcm = fcm(bits, meta["std"], meta["mean"])
    feat_fcm = feat_fcm.float().cpu()
    report["drnet_vs_k4_npu"] = rel(feat_fcm.numpy(), ref["k4_feature_npu"])
    report["drnet_vs_k4_cpu"] = rel(feat_fcm.numpy(), ref["k4_feature_cpu"])
    report["fcm_timing_ms"] = t_fcm
    print(f"[2] DRNet 출력 {tuple(feat_fcm.shape)} vs 보드 NPU k4: relL2 {report['drnet_vs_k4_npu']['relative_l2']:.4f}, "
          f"cos {report['drnet_vs_k4_npu']['cosine']:.4f}  (도혁 QP20 골든 0.31~0.37 범위면 정상)")

    # 3) 최종 검출 비교
    tail = EvaTail(args.config, args.ckpt, 4, 352, args.device, 0.05, False)
    hw = [336, 336]
    tail(torch.zeros(1, tail.channels, tail.grid, tail.grid), hw, hw)  # 워밍업
    runs = {}
    for name, f in (("reference", torch.from_numpy(ref["k4_feature_cpu"]).float()),
                    ("npu_raw", torch.from_numpy(ref["k4_feature_npu"]).float()), ("fcm", feat_fcm)):
        dets, t = tail(f, hw, hw)
        runs[name] = {"dets": dets, "timing_ms": t}
        print(f"    {name:9s}: 점수 {args.thr} 이상 {sum(d['conf'] >= args.thr for d in dets)}개")
    report["compare"] = {"reference_vs_npu_raw": compare(runs["reference"]["dets"], runs["npu_raw"]["dets"], args.thr),
                         "reference_vs_fcm": compare(runs["reference"]["dets"], runs["fcm"]["dets"], args.thr),
                         "npu_raw_vs_fcm": compare(runs["npu_raw"]["dets"], runs["fcm"]["dets"], args.thr)}
    report["dets"] = {n: r["dets"] for n, r in runs.items()}
    report["tail_timing_ms"] = {n: r["timing_ms"] for n, r in runs.items()}
    json.dump(report, open(os.path.join(out_dir, "fcm_check.json"), "w"), ensure_ascii=False, indent=2)

    print("\n[3] 최종 검출 비교 (같은 클래스·IoU 0.5 이상으로 짝짓기)")
    for key, label in (("reference_vs_npu_raw", "CPU 원본 vs NPU 무압축"), ("reference_vs_fcm", "CPU 원본 vs FCM"),
                       ("npu_raw_vs_fcm", "NPU 무압축 vs FCM")):
        c = report["compare"][key]
        print(f" {label}: {c['count_a']}개 vs {c['count_b']}개, 짝 {c['matched']}개, 점수 차 최대 {c['max_abs_score_diff']:.3f}, "
              f"박스 차 최대 {c['max_box_abs_px']:.1f}px, 최소 IoU {c['min_iou']}")
        if c["only_in_a"] or c["only_in_b"]:
            print(f"   한쪽에만: {[(n, round(s, 3)) for n, s in c['only_in_a']]} / {[(n, round(s, 3)) for n, s in c['only_in_b']]}")
    print("\n FCM 경로 상위 10개:")
    for d in runs["fcm"]["dets"][:10]:
        print(f"   {d['cls']:14s} {d['conf']:.4f}  {d['box']}")

    try:
        import cv2
        img = np.load(os.path.join(H, "reference", "input_normalized_nchw.npy"))[0, :, :336, :336]
        mean = np.array([123.675, 116.28, 103.53]).reshape(3, 1, 1)
        std = np.array([58.395, 57.12, 57.375]).reshape(3, 1, 1)
        rgb = np.clip(img * std + mean, 0, 255).astype(np.uint8).transpose(1, 2, 0)
        tiles = []
        for name in ("reference", "npu_raw", "fcm"):
            im = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (672, 672))
            for d in runs[name]["dets"]:
                if d["conf"] >= args.thr:
                    x1, y1, x2, y2 = (int(v * 2) for v in d["box"])
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 200, 0), 2)
                    cv2.putText(im, f"{d['cls']} {d['conf']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
            cv2.putText(im, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            tiles.append(im)
        cv2.imwrite(os.path.join(out_dir, "fcm_check.jpg"), np.hstack(tiles))
    except Exception as e:
        print("그림 저장 생략:", e)
    print(f"\n저장: {out_dir}/fcm_check.json, {out_dir}/fcm_check.jpg")


if __name__ == "__main__":
    main()
