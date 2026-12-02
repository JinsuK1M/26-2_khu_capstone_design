"""EVA-01 k=4 분할 서버.

보드가 보낸 blocks[0..3] 출력 특징 (1,1408,22,22)을 받아 blocks[4]부터
나머지 ViT 블록 → SimpleFeaturePyramid → RPN → Cascade ROI → 원본 좌표 박스까지 계산해 돌려준다.
패치 임베딩·위치 임베딩·앞 4블록은 서버에서 계산하지 않는다.

통신 규격은 YOLOX 서버와 같다 (docs/eva_server_protocol.md 참고).
  요청: [4바이트 길이][JSON 헤더] + [4바이트 길이][특징 바이트]
  응답: [4바이트 길이][JSON 결과]

실행 (EVA-01/det 폴더에서):
  python eva_server.py --ckpt ~/eva/eva_coco_det.pth                # CPU
  python eva_server.py --ckpt ~/eva/eva_coco_det.pth --device mps   # 맥 GPU
  python eva_server.py --ckpt ~/eva/eva_coco_det.pth --selftest ~/eva/transfer_k4_v2  # 시작 전 정확성 확인
"""
import argparse
import os
import sys

# MPS에서 지원하지 않는 연산은 CPU로 넘기도록 (torch import 전에 설정해야 함)
if "mps" in sys.argv:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import csv
import datetime
import json
import math
import socket
import struct
import subprocess
import tempfile
import time
import types

import numpy as np
import torch
from PIL import Image

# --- EVA의 detectron2(2022)를 최신 패키지에서 돌리기 위한 호환 처리 (추론 결과에는 영향 없음)
if not hasattr(Image, "LINEAR"):
    Image.LINEAR = Image.BILINEAR
try:
    import wandb  # noqa: F401
except ImportError:
    sys.modules["wandb"] = types.ModuleType("wandb")
try:
    import mmcv.ops  # noqa: F401
except ImportError:
    def _no_soft_nms(*a, **k):
        raise RuntimeError("soft-NMS에는 mmcv가 필요합니다 (이 서버는 기본 NMS 사용)")
    _mmcv, _ops = types.ModuleType("mmcv"), types.ModuleType("mmcv.ops")
    _ops.soft_nms = _no_soft_nms
    _mmcv.ops = _ops
    sys.modules["mmcv"], sys.modules["mmcv.ops"] = _mmcv, _ops

from detectron2.config import LazyConfig, instantiate
from detectron2.modeling.meta_arch.rcnn import GeneralizedRCNN
from detectron2.structures import ImageList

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
DTYPES = {"float32": np.float32, "float16": np.float16}
MAX_MSG = 64 * 1024 * 1024


# ---------------------------------------------------------------- 통신
def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("연결 끊김")
        buf += chunk
    return bytes(buf)


def recv_msg(sock):
    (n,) = struct.unpack(">I", recv_exact(sock, 4))
    if n > MAX_MSG:
        raise ConnectionError(f"메시지가 너무 큼: {n}")
    return recv_exact(sock, n)


def send_msg(sock, data):
    sock.sendall(struct.pack(">I", len(data)) + data)


# ---------------------------------------------------------------- 모델
def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


class EvaTail:
    """blocks[k]부터 최종 검출까지만 실행하는 서버 쪽 모델."""

    def __init__(self, config, ckpt, k, canvas, device, conf, masks):
        cfg = LazyConfig.load(config)
        cfg.model.backbone.square_pad = canvas
        cfg.model.backbone.net.use_act_checkpoint = False
        cfg.model.backbone.net.drop_path_rate = 0.0
        cfg.model.roi_heads.use_soft_nms = False
        for head in cfg.model.roi_heads.box_predictors:
            head.test_score_thresh = conf
        model = instantiate(cfg.model)
        state = torch.load(os.path.expanduser(ckpt), map_location="cpu", weights_only=True, mmap=True)["model"]
        model.load_state_dict(state, strict=True)  # 키·형상이 하나라도 다르면 중단
        del state
        model.roi_heads.mask_on = masks  # 박스만 필요하면 mask head 생략 (박스·점수는 동일)
        self.model = model.to(device).eval()
        self.vit = model.backbone.net
        self.k, self.canvas, self.device = k, canvas, device
        self.channels = self.vit.blocks[0].norm1.normalized_shape[0]
        self.grid = canvas // self.vit.patch_embed.proj.kernel_size[0]
        self.dummy = torch.zeros(1, 3, canvas, canvas, device=device)  # 크기 정보용 (값은 쓰이지 않음)

    @torch.no_grad()
    def __call__(self, feat_nchw, input_hw, out_hw):
        """feat_nchw: torch (1,C,g,g). input_hw: 패딩 전 리사이즈 크기. out_hw: 박스를 돌려줄 좌표계 크기."""
        t = {}
        sync(self.device)
        t0 = time.perf_counter()
        x = feat_nchw.to(self.device).permute(0, 2, 3, 1).contiguous()  # EVA 블록은 NHWC
        for blk in self.vit.blocks[self.k:]:
            x = blk(x)
        sfp = self.model.backbone
        base = x.permute(0, 3, 1, 2)
        pyramid = [stage(base) for stage in sfp.stages]
        if sfp.top_block is not None:
            pyramid.extend(sfp.top_block(pyramid[sfp._out_features.index(sfp.top_block.in_feature)]))
        features = dict(zip(sfp._out_features, pyramid))
        sync(self.device)
        t1 = time.perf_counter()
        images = ImageList(self.dummy, [tuple(input_hw)])
        proposals, _ = self.model.proposal_generator(images, features, None)
        results, _ = self.model.roi_heads(images, features, proposals, None)
        sync(self.device)
        t2 = time.perf_counter()
        out = GeneralizedRCNN._postprocess(results, [{"height": out_hw[0], "width": out_hw[1]}],
                                           images.image_sizes)[0]["instances"].to("cpu")
        t3 = time.perf_counter()
        t["backbone_ms"] = (t1 - t0) * 1000  # blocks[k..] + 특징 피라미드
        t["heads_ms"] = (t2 - t1) * 1000     # RPN + Cascade ROI
        t["post_ms"] = (t3 - t2) * 1000      # 원본 좌표 변환
        dets = [{"box": [round(float(v), 2) for v in b], "conf": round(float(s), 4), "cls": COCO_NAMES[int(c)]}
                for b, s, c in zip(out.pred_boxes.tensor, out.scores, out.pred_classes)]
        return dets, t


def parse_hw(hdr, tail):
    input_hw = [int(v) for v in hdr.get("input_hw", [tail.canvas, tail.canvas])]
    if max(input_hw) > tail.canvas or min(input_hw) <= 0:
        raise ValueError(f"input_hw {input_hw}가 캔버스 {tail.canvas}보다 큼")
    return input_hw, [int(v) for v in hdr.get("orig_hw", input_hw)]


def parse_fcm(hdr, payload, tail, k, fcm):
    """mode eva_fcm: payload = HM 비트스트림, 헤더에 mean·std. (특징, input_hw, out_hw, 시간) 반환."""
    if fcm is None:
        raise ValueError("서버가 FCM 없이 켜졌습니다 (--drnet, --hm-decoder 필요)")
    if int(hdr.get("split_k", k)) != k:
        raise ValueError(f"split_k 불일치: 보드 {hdr.get('split_k')} / 서버 {k}")
    if list(hdr.get("latent_shape", [1, 256, 12, 12])) != [1, *fcm.latent_shape]:
        raise ValueError(f"latent_shape 불일치: {hdr.get('latent_shape')}")
    std, mean = float(hdr["std"]), float(hdr["mean"])
    if not (np.isfinite(std) and np.isfinite(mean) and std > 0):
        raise ValueError(f"std/mean 이상: {std}, {mean}")
    if not payload:
        raise ValueError("비트스트림이 비어 있음")
    feat, t = fcm(payload, std, mean)
    want = (1, tail.channels, tail.grid, tail.grid)
    if tuple(feat.shape) != want:
        raise ValueError(f"DRNet 출력 {tuple(feat.shape)} ≠ {want}")
    input_hw, out_hw = parse_hw(hdr, tail)
    return feat, input_hw, out_hw, t


def parse_request(hdr, payload, tail, k):
    """헤더·payload 검사 후 (특징 텐서, input_hw, out_hw) 반환. 문제 있으면 ValueError."""
    if hdr.get("mode", "eva_raw") != "eva_raw":
        raise ValueError(f"지원하지 않는 mode: {hdr.get('mode')}")
    if int(hdr.get("split_k", k)) != k:
        raise ValueError(f"split_k 불일치: 보드 {hdr.get('split_k')} / 서버 {k}")
    dtype = hdr.get("dtype", "float32")
    if dtype not in DTYPES:
        raise ValueError(f"dtype은 {list(DTYPES)} 중 하나: {dtype}")
    want = [1, tail.channels, tail.grid, tail.grid]
    shape = list(hdr.get("shape", want))
    if shape != want:
        raise ValueError(f"shape 불일치: {shape} (서버 기대값 {want}, NCHW)")
    nbytes = int(np.prod(shape)) * np.dtype(DTYPES[dtype]).itemsize
    if len(payload) != nbytes:
        raise ValueError(f"길이 불일치: 받은 {len(payload)}바이트, 기대 {nbytes}바이트")
    arr = np.frombuffer(payload, dtype=np.dtype(DTYPES[dtype]).newbyteorder("<")).reshape(shape)
    if not np.isfinite(arr).all():
        raise ValueError("특징에 NaN/Inf 포함")
    input_hw = [int(v) for v in hdr.get("input_hw", [tail.canvas, tail.canvas])]
    if max(input_hw) > tail.canvas or min(input_hw) <= 0:
        raise ValueError(f"input_hw {input_hw}가 캔버스 {tail.canvas}보다 큼")
    out_hw = [int(v) for v in hdr.get("orig_hw", input_hw)]
    return torch.from_numpy(arr.astype(np.float32)), input_hw, out_hw


# ---------------------------------------------------------------- FCM 복원 (HM 복호 → 역양자화·통계 복원 → DRNet)
N_BIT = 10


def compute_frame_resolution(c, h, w):
    """fctm/CompressAI-Vision과 같은 타일 배치 크기 (256×12×12 → 192×192)."""
    short = int(math.sqrt(c))
    while c % short:
        short -= 1
    long_ = c // short
    if h == w:
        return min(long_, short) * h, max(long_, short) * w
    if h > w:
        return short * h, long_ * w
    return long_ * h, short * w


def dequantize_frame(frame, c, h, w, std, mean):
    """학습 측 fcm_l37.dequantize와 같은 계산: /1023 → 타일 해제 → 표본 mean·std로 복원."""
    fh, fw = compute_frame_resolution(c, h, w)
    x = torch.as_tensor(frame, dtype=torch.float32) / ((2 ** N_BIT) - 1)
    t = x.reshape(fh // h, h, fw // w, w).swapaxes(1, 2).reshape(1, c, h, w)
    return (t - t.mean()) / t.std() * std + mean


class FcmDecoder:
    def __init__(self, drnet_path, hm_decoder, device):
        self.hm = os.path.expanduser(hm_decoder)
        if not os.path.exists(self.hm):
            raise SystemExit(f"HM 디코더가 없습니다: {self.hm}  (--hm-decoder로 TAppDecoderStatic 경로 지정)")
        path = os.path.expanduser(drnet_path)
        self.device = device
        if path.endswith(".onnx"):
            import onnxruntime as ort
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.in_name = self.sess.get_inputs()[0].name
            self.kind = "onnx(cpu)"
        else:
            self.net = torch.jit.load(path, map_location="cpu").eval().to(device)
            self.kind = f"torchscript({device})"
        self.latent_shape = (256, 12, 12)

    def hm_decode(self, bits, fh, fw):
        with tempfile.TemporaryDirectory() as d:
            bin_path, yuv = os.path.join(d, "in.bin"), os.path.join(d, "out.yuv")
            open(bin_path, "wb").write(bits)
            r = subprocess.run([self.hm, "-b", bin_path, "-o", yuv, "-d", str(N_BIT)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if r.returncode != 0 or not os.path.exists(yuv):
                raise ValueError(f"HM 복호 실패 (비트스트림 {len(bits)}바이트, 종료 코드 {r.returncode})")
            a = np.fromfile(yuv, dtype="<u2")
        if a.size < fh * fw:
            raise ValueError(f"HM 복호 크기 {a.size} < {fh * fw}")
        return a[: fh * fw].reshape(fh, fw).astype(np.int64)

    @torch.no_grad()
    def __call__(self, bits, std, mean):
        c, h, w = self.latent_shape
        fh, fw = compute_frame_resolution(c, h, w)
        t0 = time.perf_counter()
        frame = self.hm_decode(bits, fh, fw)
        t1 = time.perf_counter()
        y = dequantize_frame(frame, c, h, w, std, mean)
        t2 = time.perf_counter()
        if self.kind.startswith("onnx"):
            feat = torch.from_numpy(self.sess.run(None, {self.in_name: y.numpy()})[0])
        else:
            feat = self.net(y.to(self.device))
            sync(self.device)
        t3 = time.perf_counter()
        return feat, {"hm_decode_ms": (t1 - t0) * 1000, "dequant_ms": (t2 - t1) * 1000, "drnet_ms": (t3 - t2) * 1000}


# ---------------------------------------------------------------- 자체 확인
def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def selftest(tail, transfer, args):
    """reference_nchw.npy를 이 서버 경로로 계산한 결과가, 원래 detectron2 전체 모델 실행에서
    blocks[k] 입력만 같은 특징으로 바꾼 결과(eva_split_check.py와 같은 방식)와 같은지 확인."""
    contract = json.load(open(os.path.join(transfer, "configs", "contract.json")))
    pre = contract["preprocessing"]
    sh, sw = pre["source_input_hw"]
    inp = np.load(os.path.join(transfer, "inputs", "input_nchw.npy")).astype(np.float32)
    ref = np.load(os.path.join(transfer, "inputs", "reference_nchw.npy")).astype(np.float32)
    mean = np.array(pre["mean"], np.float32).reshape(3, 1, 1)
    std = np.array(pre["std"], np.float32).reshape(3, 1, 1)
    image = torch.from_numpy(np.ascontiguousarray(inp[0, :, :sh, :sw] * std + mean))
    inject = torch.from_numpy(ref).permute(0, 2, 3, 1).contiguous().to(tail.device)
    hook = tail.vit.blocks[tail.k].register_forward_pre_hook(lambda m, x: (inject,))
    try:
        with torch.no_grad():
            full = tail.model([{"image": image, "height": sh, "width": sw}])[0]["instances"].to("cpu")
    finally:
        hook.remove()
    full = [(COCO_NAMES[int(c)], float(s), [float(v) for v in b])
            for b, s, c in zip(full.pred_boxes.tensor, full.scores, full.pred_classes)]
    dets, t = tail(torch.from_numpy(ref), [sh, sw], [sh, sw])
    mine = [(d["cls"], d["conf"], d["box"]) for d in dets]
    used, matched, score_diff, box_diff = set(), 0, 0.0, 0.0
    for c, s, b in full:  # 같은 클래스 중 가장 많이 겹치는 것과 짝짓기 (점수가 같은 검출의 순서 차이 무시)
        best, bj = -1.0, -1
        for j, (c2, s2, b2) in enumerate(mine):
            if j not in used and c2 == c:
                v = _iou(b, b2)
                if v > best:
                    best, bj = v, j
        if bj >= 0 and best > 0.999:
            used.add(bj)
            matched += 1
            score_diff = max(score_diff, abs(s - mine[bj][1]))
            box_diff = max(box_diff, max(abs(p - q) for p, q in zip(b, mine[bj][2])))
    ok = len(full) == len(mine) == matched and score_diff < 1e-3 and box_diff < 0.05
    print(f"[selftest] 원래 모델(blocks[{tail.k}] 주입) {len(full)}개 vs 서버 경로 {len(mine)}개, 짝 {matched}개, "
          f"점수 차 최대 {score_diff:.5f}, 박스 차 최대 {box_diff:.3f}px → {'통과' if ok else '실패'}")
    print(f"[selftest] 서버 경로 시간: 백본 {t['backbone_ms']:.0f} ms, 헤드 {t['heads_ms']:.0f} ms")
    if not ok:
        raise SystemExit("selftest 실패: 서버 경로와 전체 모델 결과가 다릅니다.")


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=4, help="보드가 계산한 블록 수 (서버는 blocks[k]부터)")
    ap.add_argument("--canvas", type=int, default=352, help="패딩 후 정사각 입력 크기")
    ap.add_argument("--device", default="cpu", help="cpu 또는 mps")
    ap.add_argument("--conf", type=float, default=0.25, help="결과 점수 기준 (mAP 평가 때는 0.001)")
    ap.add_argument("--masks", action="store_true", help="mask head도 실행 (박스 결과는 같고 느려짐)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9997)
    ap.add_argument("--threads", type=int, default=0, help="CPU 스레드 수 (0 = 기본값)")
    ap.add_argument("--selftest", default=None, help="transfer_k4_v2 폴더. 주면 시작 전에 정확성 확인")
    ap.add_argument("--drnet", default=None, help="DRNet (drnet_eva_k4.pt 또는 .onnx). 주면 mode eva_fcm 수신 가능")
    ap.add_argument("--hm-decoder", default=None, help="HM TAppDecoderStatic 경로 (eva_fcm에 필요)")
    ap.add_argument("--log-dir", default="~/eva/server_logs", help="프레임별 시간 CSV를 저장할 폴더 ('' = 저장 안 함)")
    ap.add_argument("--tag", default="", help="CSV 파일 이름에 붙일 표시 (예: L100_20k, final)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    print(f"[eva-server] 모델 로딩 (device={args.device}) ...", flush=True)
    tail = EvaTail(args.config, args.ckpt, args.k, args.canvas, args.device, args.conf, args.masks)
    fcm = None
    if args.drnet:
        if not args.hm_decoder:
            raise SystemExit("--drnet을 쓰려면 --hm-decoder도 필요합니다")
        fcm = FcmDecoder(args.drnet, args.hm_decoder, args.device)
        print(f"[eva-server] FCM 수신 가능: DRNet {fcm.kind}, HM {fcm.hm}", flush=True)
    print(f"[eva-server] 블록 {len(tail.vit.blocks)}개 중 blocks[{args.k}]부터 실행, "
          f"입력 특징 (1,{tail.channels},{tail.grid},{tail.grid})", flush=True)

    if args.selftest:
        selftest(tail, os.path.expanduser(args.selftest), args)

    for _ in range(2):  # 워밍업
        tail(torch.zeros(1, tail.channels, tail.grid, tail.grid), [args.canvas, args.canvas],
             [args.canvas, args.canvas])

    log_writer = None
    if args.log_dir:
        log_dir = os.path.expanduser(args.log_dir)
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(log_dir, f"server_{stamp}{'_' + args.tag if args.tag else ''}.csv")
        log_file = open(log_path, "w", newline="")
        cols = ["time", "client", "frame_id", "mode", "payload_bytes", "n_dets", "server_ms", "parse_ms",
                "hm_decode_ms", "dequant_ms", "drnet_ms", "backbone_ms", "heads_ms", "post_ms"]
        log_writer = csv.DictWriter(log_file, fieldnames=cols, extrasaction="ignore")
        log_writer.writeheader()
        log_file.flush()
        print(f"[eva-server] 프레임 기록: {log_path}", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"[eva-server] {args.host}:{args.port} 에서 연결 대기", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[eva-server] 연결: {addr}", flush=True)
        try:
            while True:
                hdr_raw = recv_msg(conn)
                payload = recv_msg(conn)
                t_start = time.perf_counter()
                hdr = {}
                try:
                    hdr = json.loads(hdr_raw)
                    t0 = time.perf_counter()
                    if hdr.get("mode") == "eva_fcm":
                        feat, input_hw, out_hw, t_fcm = parse_fcm(hdr, payload, tail, args.k, fcm)
                    else:
                        feat, input_hw, out_hw = parse_request(hdr, payload, tail, args.k)
                        t_fcm = {}
                    parse_ms = (time.perf_counter() - t0) * 1000 - sum(t_fcm.values())
                    dets, t = tail(feat, input_hw, out_hw)
                    t.update(t_fcm)
                except Exception as e:  # 잘못된 요청은 오류 응답 후 연결 유지
                    send_msg(conn, json.dumps({"frame_id": hdr.get("frame_id"), "error": str(e),
                                               "dets": [], "server_ms": 0.0}, ensure_ascii=False).encode())
                    print(f"[eva-server] 오류 frame {hdr.get('frame_id')}: {e}", flush=True)
                    continue
                server_ms = (time.perf_counter() - t_start) * 1000
                t["parse_ms"] = parse_ms
                resp = {"frame_id": hdr.get("frame_id"), "dets": dets, "server_ms": round(server_ms, 2),
                        "t": {k2: round(v, 2) for k2, v in t.items()}}
                send_msg(conn, json.dumps(resp, ensure_ascii=False).encode())
                if log_writer is not None:
                    log_writer.writerow({"time": datetime.datetime.now().isoformat(timespec="milliseconds"),
                                         "client": addr[0], "frame_id": hdr.get("frame_id"),
                                         "mode": hdr.get("mode", "eva_raw"), "payload_bytes": len(payload),
                                         "n_dets": len(dets), "server_ms": round(server_ms, 2),
                                         **{k2: round(v, 2) for k2, v in t.items()}})
                    log_file.flush()
                print(f"[eva-server] frame {hdr.get('frame_id')} | {len(payload)/1024:.0f}KB | {len(dets)} obj | "
                      f"server {server_ms:.0f}ms ({hdr.get('mode', 'eva_raw')}: " + (f"HM {t['hm_decode_ms']:.0f} + DRNet {t['drnet_ms']:.0f} + " if 'drnet_ms' in t else "") + f"백본 {t['backbone_ms']:.0f} + 헤드 {t['heads_ms']:.0f} "
                      f"+ 후처리 {t['post_ms']:.0f})", flush=True)
        except ConnectionError:
            print("[eva-server] 연결 종료, 다음 연결 대기", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
