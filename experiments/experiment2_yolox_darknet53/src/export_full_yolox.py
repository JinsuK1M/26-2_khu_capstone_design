"""Export official YOLOX-Darknet53 whole detector; no FCM or source modification."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
source = Path.home() / 'yolox_project/darknet53'
repo = source / 'YOLOX'
sys.path.insert(0, str(repo))
import ast
import importlib.util
import types

# Load only the official network modules, without exp/utils package initializers.
package = types.ModuleType('isolated_yolox_models')
package.__path__ = [str(repo / 'yolox/models')]
sys.modules[package.__name__] = package

def training_only(*args, **kwargs):
    raise RuntimeError('Training utilities are disabled in this inference-only exporter')

for name in ('network_blocks', 'darknet', 'losses', 'yolo_fpn', 'yolo_head'):
    path = repo / 'yolox/models' / (name + '.py')
    fullname = package.__name__ + '.' + name
    module = types.ModuleType(fullname)
    module.__file__ = str(path)
    module.__package__ = package.__name__
    sys.modules[fullname] = module
    tree = ast.parse(path.read_text(), filename=str(path))
    # These head imports serve training/assignment or decoded inference, neither
    # of which is invoked when eval() and decode_in_inference=False are used.
    removed = []
    body = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == 'yolox.utils':
            for item in node.names:
                if item.name not in ('bboxes_iou','cxcywh2xyxy','meshgrid','visualize_assign'):
                    raise RuntimeError(f'Unreviewed utility dependency: {item.name}')
                module.__dict__[item.asname or item.name] = training_only
                removed.append(item.name)
        else:
            body.append(node)
    tree.body = body
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    if removed:
        print('Excluded unused utility imports:', removed, flush=True)

import onnxruntime as ort

torch.set_num_threads(4)
models = root / 'models'
runs = root / 'runs/export_check'
models.mkdir(parents=True, exist_ok=True)
runs.mkdir(parents=True, exist_ok=True)
checkpoint = source / 'yolox_darknet.pth'
sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
expected = 'b5905e9faf500a2608c93991f91a41a6150bcd2dd30986865a73becd94542fa1'
if sha != expected:
    raise RuntimeError(f'Checkpoint mismatch: {sha}')
# Official Darknet53 experiment uses YOLOFPN and a LeakyReLU head.
class WholeDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = sys.modules[package.__name__ + '.yolo_fpn'].YOLOFPN()
        self.head = sys.modules[package.__name__ + '.yolo_head'].YOLOXHead(
            80, 1.0, in_channels=[128,256,512], act='lrelu')
    def forward(self, images):
        if self.training or self.head.decode_in_inference:
            raise RuntimeError('Exporter requires eval mode and external decode')
        return self.head(self.backbone(images))
model = WholeDetector().eval()
for layer in model.modules():
    if isinstance(layer, torch.nn.BatchNorm2d):
        layer.eps = 1e-3
        layer.momentum = 0.03
state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model']
model.load_state_dict(state, strict=True)
model.head.decode_in_inference = False
print('WHOLE MODEL weights loaded strictly; decode/NMS remains outside ONNX.', flush=True)
# Deterministic synthetic tensor verifies export arithmetic only; not accuracy.
rng = np.random.default_rng(20261111)
x = torch.from_numpy(rng.integers(0, 256, (1,3,640,640), dtype=np.uint8).astype(np.float32))
with torch.inference_mode():
    ref = model(x).numpy()
if ref.shape != (1, 8400, 85) or not np.isfinite(ref).all():
    raise RuntimeError(f'Unexpected whole detector output: {ref.shape}')
output = models / 'yolox_darknet53_full.onnx'
torch.onnx.export(model, x, str(output), input_names=['images'], output_names=['predictions'],
                  opset_version=12, do_constant_folding=True)
opt = ort.SessionOptions()
opt.intra_op_num_threads = 4
session = ort.InferenceSession(str(output), opt, providers=['CPUExecutionProvider'])
actual = session.run(None, {'images':x.numpy()})[0]
np.testing.assert_allclose(actual, ref, rtol=1e-3, atol=1e-3)
np.save(runs/'input_nchw.npy',x.numpy())
np.save(runs/'reference_raw.npy',ref)
report = dict(checkpoint_sha256=sha,
              source_revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
              onnx_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
              output_shape=list(ref.shape), max_abs=float(np.abs(actual-ref).max()),
              scope='stem through head; raw predictions; decode and NMS external',
              input='synthetic BGR-channel tensor 0..255; fixed seed; export check only',
              note='ONNX validation only. No NPU execution or detection mAP yet.')
(runs/'export_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
print('FULL DETECTOR EXPORT CHECK PASSED',flush=True)
