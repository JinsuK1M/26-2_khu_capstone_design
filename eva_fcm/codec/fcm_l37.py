import os, subprocess, tempfile
import numpy as np, torch
from fctm.libs.libenc.ft_conversion import tensor_to_frame
from fctm.libs.libcommon import compute_frame_resolution
from fctm.libs.libdec.ft_invconversion.frame_to_tensor import tiled_to_tensor
from fctm.libs.libdec.ft_invconversion.inverse_quantization import inv_uniform_quant
from utils import load_checkpoint_encoder, load_checkpoint_decoder
from src.training_config import load_training_config
from src.lmsfcv2_second_stage import FENet, DRNet

N_BIT = 10
HM = "/data/jin1625/HM-18.0"

def load_models(device="cpu", ckpt="save/yolox_l37_2nd"):
    cfg = load_training_config("configs", "first_stage.yaml", "single_layer", "yolox_l37")["fedrnet"]
    enc, dec = FENet(cfg).eval(), DRNet(cfg).eval()
    r1 = load_checkpoint_encoder(f"{ckpt}/det_l37_enc.pth", enc, device)
    r2 = load_checkpoint_decoder(f"{ckpt}/det_l37_dec.pth", dec, device)
    return (r1 if isinstance(r1, torch.nn.Module) else enc), (r2 if isinstance(r2, torch.nn.Module) else dec)

def quantize(y):
    frame, _ = tensor_to_frame(y, y.min(), y.max(), N_BIT, False, None, None)
    return frame.detach().numpy().astype(int)

def dequantize(frame, C, H, W, org_std, org_mean):
    fh, fw = compute_frame_resolution(C, H, W)
    x = inv_uniform_quant(torch.as_tensor(frame, dtype=torch.float32), N_BIT)
    t = tiled_to_tensor(x, H, W, fh // H, fw // W)
    return (t - t.mean()) / t.std() * org_std + org_mean

def hm_encode(frame, qp):
    h, w = frame.shape
    with tempfile.TemporaryDirectory() as d:
        yuv, binf = f"{d}/in.yuv", f"{d}/out.bin"
        frame.astype("<u2").tofile(yuv)
        cmd = (f"{HM}/bin/TAppEncoderStatic -c {HM}/cfg/encoder_intra_main_rext.cfg "
               f"--Level=6.2 --InputBitDepth=10 --InternalBitDepth=10 --InputChromaFormat=400 "
               f"--ConformanceWindowMode=1 -i {yuv} -f 1 -fr 1 -wdt {w} -hgt {h} -q {qp} -b {binf}")
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL)
        return open(binf, "rb").read()

def hm_decode(bits, h, w):
    with tempfile.TemporaryDirectory() as d:
        binf, yuv = f"{d}/in.bin", f"{d}/out.yuv"
        open(binf, "wb").write(bits)
        subprocess.run(f"{HM}/bin/TAppDecoderStatic -b {binf} -o {yuv}",
                       shell=True, check=True, stdout=subprocess.DEVNULL)
        a = np.fromfile(yuv, dtype="<u2")
        assert a.size == h * w, f"디코더 출력 크기 {a.size} != {h*w} (비트 깊이/크롬 확인)"
        return a.reshape(h, w).astype(int)

def compress(enc, l37, qp=20):
    with torch.no_grad():
        y = enc([l37])
    frame = quantize(y)
    return hm_encode(frame, qp), float(y.std()), float(y.mean()), frame.shape

def decompress(dec, bits, std, mean, shape, l37_shape=(1, 256, 80, 80)):
    frame = hm_decode(bits, *shape)
    recon = dequantize(frame, 128, 40, 40, std, mean)
    with torch.no_grad():
        return dec(l37_shape, recon)["features"]
