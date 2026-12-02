# eva_front_tools.py : EVA-01 검출기의 앞 4블록(패치 임베딩 + 위치 임베딩 + 블록 0~3)을 서버에서 돌리는 도구
import collections, io, os, pickle, sys, zipfile
from functools import partial
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eva_vit_front import ViT                      # 같은 폴더의 eva_vit_front.py, eva_utils.py 필요

MEAN = np.array([123.675, 116.28, 103.53], np.float32)   # contract.json의 전처리
STD = np.array([58.395, 57.12, 57.375], np.float32)
_DT = {"FloatStorage": torch.float32, "HalfStorage": torch.float16, "BFloat16Storage": torch.bfloat16, "LongStorage": torch.int64}

def build_net(depth=4):
    return ViT(img_size=1280, patch_size=16, embed_dim=1408, depth=depth, num_heads=16, mlp_ratio=6144 / 1408, qkv_bias=True,
               norm_layer=partial(nn.LayerNorm, eps=1e-6), window_size=16, window_block_indexes=[i for i in range(depth) if i % 4 != 3],
               residual_block_indexes=[], use_rel_pos=True, out_feature="last_feat", beit_like_qkv_bias=True, beit_like_gamma=False,
               freeze_patch_embed=True, use_act_checkpoint=False)

class _U(pickle.Unpickler):          # 4.3GB 체크포인트를 통째로 올리지 않고 필요한 텐서만 읽기 위한 지연 로더
    def find_class(self, m, n):
        if m == "torch._utils" and n == "_rebuild_tensor_v2": return lambda st, off, size, stride, *a, **k: ("T", st, off, tuple(size), tuple(stride))
        if m == "torch" and n in _DT: return n
        if m == "collections" and n == "OrderedDict": return collections.OrderedDict
        return super().find_class(m, n)
    def persistent_load(self, pid): return ("S", pid[1], str(pid[2]), pid[4])

def extract(ckpt_path, out_path, k=4, prefix="backbone.net."):
    zf = zipfile.ZipFile(ckpt_path); pkl = [x for x in zf.namelist() if x.endswith("data.pkl")][0]; root = pkl[: -len("data.pkl")]
    ck = _U(io.BytesIO(zf.read(pkl))).load(); sd = ck["model"] if "model" in ck else ck
    keep = {}
    for key, d in sd.items():
        if not key.startswith(prefix): continue
        name = key[len(prefix):]
        if not (name.startswith(("patch_embed", "pos_embed")) or any(name.startswith(f"blocks.{i}.") for i in range(k))): continue
        _, st, off, size, stride = d; _, tname, skey, numel = st
        flat = torch.frombuffer(bytearray(zf.read(f"{root}data/{skey}")), dtype=_DT[tname])
        keep[name] = flat.as_strided(size, stride, off).clone().float()
    torch.save(keep, out_path); return len(keep)

def load_front(weights_path, depth=4):
    net = build_net(depth); net.load_state_dict(torch.load(weights_path, map_location="cpu"), strict=True)
    return net.eval()

def preprocess(img_bgr, size=336, pad=352):
    """contract.json: RGB, 336x336 직접 리사이즈(INTER_LINEAR), 평균·표준편차 정규화, 정규화 후 오른쪽/아래 0 패딩(352x352)"""
    import cv2
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = (cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) - MEAN) / STD
    out = np.zeros((pad, pad, 3), np.float32); out[:size, :size] = x
    return torch.from_numpy(out.transpose(2, 0, 1).copy())

class EvaFrontModel(nn.Module):
    """FCM 학습 코드의 task_model 자리에 들어가는 고정(동결) 앞부분. input_to_features 형식은 기존 YOLOX wrapper와 같다."""
    def __init__(self, weights_path, device="cpu"):
        super().__init__(); self.net = load_front(weights_path).to(device).eval()
        for p in self.net.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def input_to_features(self, batch, device):
        x = batch[0]["image"]; x = x.unsqueeze(0) if x.dim() == 3 else x
        return {"data": {"k4": self.net(x.to(device).float())["last_feat"]}}

if __name__ == "__main__":
    if sys.argv[1] == "extract":
        print("추출한 텐서 수:", extract(sys.argv[2], sys.argv[3]), "->", sys.argv[3])
