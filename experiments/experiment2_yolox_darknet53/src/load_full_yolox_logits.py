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
package = types.ModuleType('isolated_yolox_logits')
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
    if name == 'yolo_head':
        class ExternalSigmoid(ast.NodeTransformer):
            def __init__(self): self.count = 0
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == 'sigmoid' and not node.args and not node.keywords:
                    self.count += 1
                    return ast.copy_location(node.func.value, node)
                return node
        transform = ExternalSigmoid()
        tree = transform.visit(tree)
        if transform.count != 2:
            raise RuntimeError(f'Unexpected head sigmoid count: {transform.count}')
        ast.fix_missing_locations(tree)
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
