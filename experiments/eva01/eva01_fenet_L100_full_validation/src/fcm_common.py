# fcm_common.py : fctm(ISO/IEC, BSD) 의 변환 함수를 원본 그대로 가져온 독립 실행용 파일
# Copyright (c) 2023-2024, ISO/IEC. All rights reserved. (BSD 고지는 원본 fctm 저장소 참고)
# Parts referred to CompressAI-Vision (BSD-3-Clause-Clear, InterDigital).
import math
import torch
import torch.nn.functional as F
from torch import clamp
from torch import Tensor
from typing import Dict, Union

def compute_frame_resolution(num_channels, channel_height, channel_width):
    r"""Codes below referred to `"CompressAI-Vision"
    <https://github.com/InterDigitalInc/CompressAI-Vision>`,
    which is licensed under BSD-3-Clause-Clear.

    Full lincense statement can be found at
    <https://github.com/InterDigitalInc/CompressAI-Vision/blob/main/LICENSE>
    """

    short_edge = int(math.sqrt(num_channels))

    while (num_channels % short_edge) != 0:
        short_edge -= 1

    long_edge = num_channels // short_edge

    assert (short_edge * long_edge) == num_channels

    # try to make the shape close to a square
    if channel_height == channel_width:
        width = max(long_edge, short_edge) * channel_width
        height = min(long_edge, short_edge) * channel_height
    elif channel_height > channel_width:
        height = short_edge * channel_height
        width = long_edge * channel_width
    else:
        width = short_edge * channel_width
        height = long_edge * channel_height

    return (height, width)


def min_max_normalization(x, min: float, max: float):
    return ((x - min) / (max - min)).clamp_(0, 1)


def fwd_uniform_quant(x, bitdepth: int = 10):
    max_num_bins = 2**bitdepth
    return clamp((x * max_num_bins).floor(), max=max_num_bins - 1)


def tensor_to_tiled(x: Tensor, tiled_frame_resolution):
    r"""Codes below referred to `"CompressAI-Vision"
    <https://github.com/InterDigitalInc/CompressAI-Vision>`,
    which is licensed under BSD-3-Clause-Clear.

    Full lincense statement can be found at
    <https://github.com/InterDigitalInc/CompressAI-Vision/blob/main/LICENSE>
    """

    assert x.dim() == 3 and isinstance(x, Tensor)
    _, H, W = x.size()

    num_channels_in_height = tiled_frame_resolution[0] // H
    num_channels_in_width = tiled_frame_resolution[1] // W

    x = x[None, :, :, :]
    A = x.reshape(num_channels_in_height, num_channels_in_width, H, W)
    B = A.swapaxes(1, 2)
    tiled = B.reshape(tiled_frame_resolution[0], tiled_frame_resolution[1])

    return tiled


def tiled_to_tensor(x: Tensor, ch_height, ch_width, num_ch_rows, num_ch_colums):
    r"""Codes below referred to `"CompressAI-Vision"
    <https://github.com/InterDigitalInc/CompressAI-Vision>`,
    which is licensed under BSD-3-Clause-Clear.

    Full lincense statement can be found at
    <https://github.com/InterDigitalInc/CompressAI-Vision/blob/main/LICENSE>
    """

    assert x.dim() == 2 and isinstance(x, Tensor)

    A = x.reshape(
        num_ch_rows,
        ch_height,
        num_ch_colums,
        ch_width,
    )
    B = A.swapaxes(1, 2)
    num_channels = num_ch_rows * num_ch_colums

    feature_tensor = B.reshape(1, num_channels, ch_height, ch_width)

    return feature_tensor


def inv_uniform_quant(x, bitdepth: int = 10):
    return x / ((2**bitdepth) - 1)



N_BIT = 10

def quantize_feature(y, n_bit=N_BIT):
    """FENet 출력 y (C,H,W) -> 정수 프레임 (numpy, 예: 320x640)"""
    assert y.dim() == 3
    C, H, W = y.shape
    fh, fw = compute_frame_resolution(C, H, W)
    x = min_max_normalization(y, y.min(), y.max())
    q = fwd_uniform_quant(x, bitdepth=n_bit)
    return tensor_to_tiled(q, (fh, fw)).detach().cpu().numpy().astype(int)

def dequantize_frame(frame, C, H, W, std, mean, n_bit=N_BIT):
    """정수 프레임 -> DRNet 입력 (1,C,H,W). 학습 때와 같이 std/mean 으로 스케일"""
    fh, fw = compute_frame_resolution(C, H, W)
    x = inv_uniform_quant(torch.as_tensor(frame, dtype=torch.float32), n_bit)
    t = tiled_to_tensor(x, H, W, fh // H, fw // W)
    return (t - t.mean()) / t.std() * std + mean
