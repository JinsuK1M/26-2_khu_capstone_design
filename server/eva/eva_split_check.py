"""EVA-01 검출기 k=4 분할 연결 확인 (서버 쪽).

보드가 만든 blocks[0..3] 출력 특징을 받아 blocks[4]부터 나머지 블록 → SimpleFeaturePyramid
→ Cascade R-CNN → 최종 검출까지 실행하고, 세 경로의 결과를 비교한다.

  mac_full  : Mac에서 전체 모델을 처음부터 실행 (패치 임베딩·위치 임베딩·blocks[0..3] 포함)
  reference : reference_nchw.npy 를 blocks[4] 입력으로 주입 (PyTorch CPU 기준 특징)
  npu       : npu_output_nchw.npy 를 blocks[4] 입력으로 주입 (실제 보드 출력)

주입 방식: blocks[4]에 forward pre-hook을 걸어 입력을 받은 특징으로 바꾼다.
패치 임베딩·위치 임베딩은 다시 적용되지 않는다 (blocks[4] 이후만 주입값으로 계산됨).
전처리·패딩·후처리(원본 좌표 복원)는 detectron2 모델이 원래대로 수행한다.

실행 (EVA-01/det 폴더에서, detectron2 설치된 환경):
  python eva_split_check.py \
      --config projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py \
      --ckpt ~/eva/eva_coco_det.pth --transfer ~/eva/transfer_k4_v2 --out ~/eva/split_check
"""
import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np
import torch
from PIL import Image

# EVA의 detectron2(2022)는 Pillow 10 이전 이름을 쓴다. 최신 Pillow에서도 돌도록 별칭만 추가.
if not hasattr(Image, "LINEAR"):
    Image.LINEAR = Image.BILINEAR

# EVA의 detectron2는 학습 기록용으로 wandb를 import만 한다. 추론에는 필요 없으므로 없으면 빈 모듈로 대체.
try:
    import wandb  # noqa: F401
except ImportError:
    import sys
    import types
    sys.modules["wandb"] = types.ModuleType("wandb")

# soft-NMS(공식 mAP 평가 옵션)만 mmcv를 쓴다. 이 확인은 기본 NMS를 쓰므로 mmcv가 없으면 빈 모듈로 대체.
try:
    import mmcv.ops  # noqa: F401
except ImportError:
    import sys
    import types

    def _no_soft_nms(*a, **k):
        raise RuntimeError("soft-NMS에는 mmcv가 필요합니다 (이 확인 스크립트는 기본 NMS 사용)")
    _mmcv, _ops = types.ModuleType("mmcv"), types.ModuleType("mmcv.ops")
    _ops.soft_nms = _no_soft_nms
    _mmcv.ops = _ops
    sys.modules["mmcv"], sys.modules["mmcv.ops"] = _mmcv, _ops

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import LazyConfig, instantiate

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def to_dets(instances):
    inst = instances.to("cpu")
    boxes = inst.pred_boxes.tensor.numpy().astype(float)
    scores = inst.scores.numpy().astype(float)
    classes = inst.pred_classes.numpy().astype(int)
    order = np.argsort(-scores)
    return [{"cls": COCO_NAMES[classes[i]], "score": float(scores[i]),
             "box": [float(v) for v in boxes[i]]} for i in order]


def compare(base, other, thr):
    """base 기준으로 other에서 같은 클래스·IoU 최대인 것을 짝지음 (점수 thr 이상만)."""
    a = [d for d in base if d["score"] >= thr]
    b = [d for d in other if d["score"] >= thr]
    used, pairs, missed = set(), [], []
    for d in a:
        best, bi = 0.0, -1
        for j, e in enumerate(b):
            if j in used or e["cls"] != d["cls"]:
                continue
            v = iou(d["box"], e["box"])
            if v > best:
                best, bi = v, j
        if bi >= 0 and best >= 0.5:
            used.add(bi)
            e = b[bi]
            pairs.append({"cls": d["cls"], "score_a": d["score"], "score_b": e["score"],
                          "score_diff": e["score"] - d["score"], "iou": best,
                          "box_max_abs_px": max(abs(p - q) for p, q in zip(d["box"], e["box"]))})
        else:
            missed.append(d)
    extra = [e for j, e in enumerate(b) if j not in used]
    return {
        "thr": thr, "count_a": len(a), "count_b": len(b), "matched": len(pairs),
        "only_in_a": [(d["cls"], round(d["score"], 4)) for d in missed],
        "only_in_b": [(e["cls"], round(e["score"], 4)) for e in extra],
        "max_abs_score_diff": max((abs(p["score_diff"]) for p in pairs), default=0.0),
        "min_iou": min((p["iou"] for p in pairs), default=None),
        "max_box_abs_px": max((p["box_max_abs_px"] for p in pairs), default=0.0),
        "pairs": pairs,
    }


def feat_stats(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    d = a - b
    return {"max_abs": float(np.abs(d).max()), "mean_abs": float(np.abs(d).mean()),
            "relative_l2": float(np.linalg.norm(d) / max(np.linalg.norm(b), 1e-12)),
            "cosine": float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py")
    ap.add_argument("--ckpt", required=True, help="eva_coco_det.pth")
    ap.add_argument("--transfer", required=True, help="transfer_k4_v2 압축을 푼 폴더")
    ap.add_argument("--npu", default=None, help="npu_output_nchw.npy (기본: transfer/runs/*/ 에서 찾음)")
    ap.add_argument("--device", default="cpu", help="cpu 또는 mps")
    ap.add_argument("--thr", type=float, default=0.3, help="결과 비교용 점수 기준 (모델 자체 기준은 0.05)")
    ap.add_argument("--skip-hash", action="store_true", help="4GB 체크포인트 해시 확인 생략")
    ap.add_argument("--out", default="split_check")
    args = ap.parse_args()

    contract = json.load(open(os.path.join(args.transfer, "configs", "contract.json")))
    k = int(contract["split_k"])
    cin, ch, cw = contract["input_shape_nchw"][1:]
    pre = contract["preprocessing"]
    sh, sw = pre["source_input_hw"]
    os.makedirs(args.out, exist_ok=True)
    report = {"contract": {k2: contract[k2] for k2 in ("split_k", "checkpoint_sha256", "output_shape_nchw")},
              "device": args.device}

    # --- 파일 확인
    inp = np.load(os.path.join(args.transfer, "inputs", "input_nchw.npy")).astype(np.float32)
    ref = np.load(os.path.join(args.transfer, "inputs", "reference_nchw.npy")).astype(np.float32)
    npu_path = args.npu or sorted(glob.glob(os.path.join(args.transfer, "runs", "*", "npu_output_nchw.npy")))[-1]
    npu = np.load(npu_path).astype(np.float32)
    want = tuple(contract["output_shape_nchw"])
    assert inp.shape == (1, cin, ch, cw), inp.shape
    assert ref.shape == want and npu.shape == want, (ref.shape, npu.shape)
    report["npu_file"] = npu_path
    report["npu_vs_reference_feature"] = feat_stats(npu, ref)

    if not args.skip_hash:
        print("체크포인트 해시 계산 중 (4GB, 수십 초)...")
        h = sha256(args.ckpt)
        report["checkpoint_sha256_ok"] = h == contract["checkpoint_sha256"]
        print("checkpoint sha256", "일치" if report["checkpoint_sha256_ok"] else f"불일치: {h}")

    # --- 원본 크기(336) 이미지 복원: 정규화 해제, 패딩 부분 제외 (RGB 0..255 float)
    mean = np.array(pre["mean"], np.float32).reshape(3, 1, 1)
    std = np.array(pre["std"], np.float32).reshape(3, 1, 1)
    img = inp[0, :, :sh, :sw] * std + mean
    image = torch.from_numpy(np.ascontiguousarray(img))
    batched = [{"image": image, "height": sh, "width": sw}]

    # --- 모델 구성: 체크포인트 그대로, 패딩 캔버스만 352로
    cfg = LazyConfig.load(args.config)
    cfg.model.backbone.square_pad = ch
    cfg.model.backbone.net.use_act_checkpoint = False
    cfg.model.backbone.net.drop_path_rate = 0.0
    cfg.model.roi_heads.use_soft_nms = False
    model = instantiate(cfg.model)
    # 진수 맥 검사(check_mac_detector.py)와 같게: 체크포인트를 strict로 적용 (키·형상 하나라도 다르면 중단)
    state = torch.load(os.path.expanduser(args.ckpt), map_location="cpu", weights_only=True, mmap=True)["model"]
    model.load_state_dict(state, strict=True)
    del state
    model.to(args.device).eval()
    assert np.allclose(model.pixel_mean.view(-1).cpu().numpy(), pre["mean"]), "pixel_mean이 contract와 다름"
    assert np.allclose(model.pixel_std.view(-1).cpu().numpy(), pre["std"]), "pixel_std가 contract와 다름"
    vit = model.backbone.net
    blocks = vit.blocks
    print(f"블록 {len(blocks)}개, blocks[{k}]부터 주입")

    state = {"inject": None, "captured": None, "backbone_in": None, "t_resume": None}

    def pre_backbone(_m, inputs):
        state["backbone_in"] = inputs[0].detach().cpu().numpy()

    def pre_block(_m, inputs):
        x = inputs[0]
        state["captured"] = x.detach().permute(0, 3, 1, 2).cpu().numpy()  # NHWC → NCHW
        sync(args.device)
        state["t_resume"] = time.perf_counter()
        if state["inject"] is None:
            return None
        f = torch.from_numpy(state["inject"]).to(x.device, x.dtype).permute(0, 2, 3, 1).contiguous()
        assert f.shape == x.shape, f"주입 특징 {tuple(f.shape)} ≠ 블록 입력 {tuple(x.shape)}"
        return (f,)

    h1 = vit.register_forward_pre_hook(pre_backbone)
    h2 = blocks[k].register_forward_pre_hook(pre_block)

    runs = {}
    with torch.no_grad():
        # 워밍업 1회
        model(batched)
        for name, feat in (("mac_full", None), ("reference", ref), ("npu", npu)):
            state["inject"] = feat
            sync(args.device)
            t0 = time.perf_counter()
            out = model(batched)[0]["instances"]
            sync(args.device)
            t1 = time.perf_counter()
            runs[name] = {"dets": to_dets(out), "total_ms": (t1 - t0) * 1000,
                          "from_block_k_ms": (t1 - state["t_resume"]) * 1000}
            if name == "mac_full":
                mac_prefix = state["captured"]
                bb_in = state["backbone_in"]
            print(f"{name:9s}: 검출 {len(runs[name]['dets'])}개, 전체 {runs[name]['total_ms']:.0f} ms, "
                  f"blocks[{k}]~끝 {runs[name]['from_block_k_ms']:.0f} ms")
    h1.remove()
    h2.remove()

    # --- 입력·경계 확인
    report["model_input_vs_contract_input"] = feat_stats(bb_in, inp)
    report["mac_prefix_vs_reference_feature"] = feat_stats(mac_prefix, ref)
    report["timing_ms"] = {n: {"total": r["total_ms"], f"from_block_{k}": r["from_block_k_ms"]} for n, r in runs.items()}
    report["compare"] = {
        "reference_vs_npu": compare(runs["reference"]["dets"], runs["npu"]["dets"], args.thr),
        "mac_full_vs_reference": compare(runs["mac_full"]["dets"], runs["reference"]["dets"], args.thr),
    }
    report["dets"] = {n: [d for d in r["dets"] if d["score"] >= 0.05] for n, r in runs.items()}
    json.dump(report, open(os.path.join(args.out, "split_check.json"), "w"), ensure_ascii=False, indent=2)

    # --- 요약 출력
    def s(st):
        return f"max_abs {st['max_abs']:.4g}, relL2 {st['relative_l2']:.4g}, cos {st['cosine']:.6f}"
    print("\n[입력·특징]")
    print(" 모델 입력 vs contract 입력 :", s(report["model_input_vs_contract_input"]))
    print(" Mac 앞4블록 vs reference   :", s(report["mac_prefix_vs_reference_feature"]))
    print(" NPU 특징 vs reference      :", s(report["npu_vs_reference_feature"]))
    for key, label in (("reference_vs_npu", "reference vs NPU"), ("mac_full_vs_reference", "Mac 전체 vs reference")):
        c = report["compare"][key]
        print(f"\n[{label}] 점수 {c['thr']} 이상: {c['count_a']}개 vs {c['count_b']}개, 짝 {c['matched']}개")
        print(f" 점수 차 최대 {c['max_abs_score_diff']:.4f}, 박스 차 최대 {c['max_box_abs_px']:.2f}px, "
              f"최소 IoU {c['min_iou'] if c['min_iou'] is None else round(c['min_iou'], 4)}")
        if c["only_in_a"] or c["only_in_b"]:
            print(f" 한쪽에만: {c['only_in_a']} / {c['only_in_b']}")
        for p in c["pairs"][:10]:
            print(f"  {p['cls']:14s} {p['score_a']:.4f} → {p['score_b']:.4f}  IoU {p['iou']:.4f}")

    # --- 그림 (선택)
    try:
        import cv2
        canvas = []
        for name in ("mac_full", "reference", "npu"):
            im = cv2.cvtColor(np.clip(img.transpose(1, 2, 0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            im = cv2.resize(im, (sw * 2, sh * 2))
            for d in runs[name]["dets"]:
                if d["score"] < args.thr:
                    continue
                x1, y1, x2, y2 = (int(v * 2) for v in d["box"])
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(im, f"{d['cls']} {d['score']:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
            cv2.putText(im, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            canvas.append(im)
        cv2.imwrite(os.path.join(args.out, "split_check.jpg"), np.hstack(canvas))
    except Exception as e:  # 그림은 실패해도 결과에 영향 없음
        print("그림 저장 생략:", e)
    print(f"\n저장: {args.out}/split_check.json, {args.out}/split_check.jpg")


if __name__ == "__main__":
    main()
