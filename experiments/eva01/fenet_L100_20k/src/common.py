"""EVA FENet L100 20k 번들 검증. 원본 번들을 수정하지 않는다."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundle"
INPUT = (1, 1408, 22, 22)
OUTPUT = (1, 256, 12, 12)
ORIGINAL_SHA = "e8ac1c4f9efa2051f2202784abe16d5d2ccc4eadc9402562133f62ea1bfa11cd"
IDS_SHA = "b104c25b842dd754cc5b669f737e195e86811f8f1bc7fd8f58ac33587f979706"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def metrics(output, reference):
    if output.shape != reference.shape or not np.isfinite(output).all() or not np.isfinite(reference).all():
        raise RuntimeError("출력 형상 또는 유한값 검사 실패")
    a, b = output.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    return dict(max_abs=float(np.max(np.abs(a-b))), mean_abs=float(np.mean(np.abs(a-b))),
                relative_l2=float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30)),
                cosine=float(np.dot(a,b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30)))


def load_sample(index):
    x = np.load(BUNDLE / f"samples/input_{index}.npy", allow_pickle=False)
    y = np.load(BUNDLE / f"samples/output_torch_{index}.npy", allow_pickle=False)
    if x.shape != INPUT or y.shape != OUTPUT or x.dtype != np.float32 or y.dtype != np.float32:
        raise RuntimeError("샘플 형상/dtype 불일치")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError("샘플에 비유한값 포함")
    return np.ascontiguousarray(x), y


def verify_bundle():
    manifest = json.loads((ROOT / "configs/bundle_manifest.json").read_text())
    for name, value in manifest["files"].items():
        path = BUNDLE / name
        if not path.is_file() or path.stat().st_size != value["bytes"] or sha(path) != value["sha256"]:
            raise RuntimeError("번들 파일 무결성 불일치: " + name)
    spec = json.loads((BUNDLE / "spec.json").read_text())
    if sha(BUNDLE / "fenet_eva_k4.onnx") != ORIGINAL_SHA or spec["onnx_sha256"] != ORIGINAL_SHA:
        raise RuntimeError("팀원 원본 ONNX 해시 불일치")
    if tuple(spec["input"]["shape"]) != INPUT or tuple(spec["output"]["shape"]) != OUTPUT:
        raise RuntimeError("FENet 입출력 규격 불일치")
    if sha(BUNDLE / "coco500_ids.txt") != IDS_SHA:
        raise RuntimeError("COCO500 ID 파일 해시 불일치")
    ids = [int(line) for line in (BUNDLE / "coco500_ids.txt").read_text().splitlines()]
    if len(ids) != 500 or len(set(ids)) != 500 or ids[:5] != [304545,60886,106389,239347,269121]:
        raise RuntimeError("COCO500 ID 개수/중복/첫5개 불일치")
    for i in range(3):
        load_sample(i)
    original = Path.home() / "yolox_project/evaluation/coco2017/subset_500_seed20261106/manifest.json"
    comparison = dict(status="not_checked", reason="기존 보드 COCO500 manifest가 이 장비에 없음")
    if original.is_file():
        prior = json.loads(original.read_text())
        previous_ids = prior.get("image_ids")
        if previous_ids is None:
            previous_ids = [row["image_id"] for row in prior["frames"]]
        if ids != previous_ids:
            raise RuntimeError("기존 보드 COCO500의 전체 ID/순서와 다릅니다.")
        comparison = dict(status="matched", count=500, order_matched=True)
    return dict(spec=spec, ids_sha256=IDS_SHA, full_coco500_comparison=comparison)


def select_onnx(variant):
    if variant == "original":
        return BUNDLE / "fenet_eva_k4.onnx", ORIGINAL_SHA
    meta = json.loads((ROOT / "configs/fixed_model.json").read_text())
    path = ROOT / "models/fenet_eva_k4_fixed.onnx"
    if meta["parent_onnx_sha256"] != ORIGINAL_SHA or sha(path) != meta["onnx_sha256"]:
        raise RuntimeError("정적 모델 해시 불일치")
    return path, meta["onnx_sha256"]
