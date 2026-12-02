"""기존 공식 ZIP에서 첫 영상 외 6개를 별도 묶음으로 준비."""
from pathlib import Path
from collections import defaultdict
import hashlib
import io
import json
import zipfile
from PIL import Image

root = Path(__file__).resolve().parent
data = root/"datasets/visdrone2019_vid"
source = data/"VisDrone2019-VID-val.zip"
inspection = json.loads((data/"verified/inspection.json").read_text())
expected = inspection["archive_sha256"]
with source.open("rb") as stream:
    if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
        raise ValueError("공식 원본 ZIP 해시 불일치")
destination = data/"visdrone2019_remaining6.zip"
if destination.exists():
    raise FileExistsError(destination)
partial = destination.with_suffix(".zip.part")
pilot = data/"verified/pilot"
pilot_manifest = pilot/"manifest.json"
pilot_meta = json.loads(pilot_manifest.read_text())
index = dict(dataset="VisDrone2019-VID-val",source_archive_sha256=expected,
             selection="첫 영상 제외 나머지 6개 전체. 성능에 따라 영상이나 프레임을 선택하지 않음.",
             native_fps=None,clips=[],
             prior_clip=pilot_meta["clip"],prior_frames=len(pilot_meta["frames"]),
             prior_manifest_sha256=hashlib.sha256(pilot_manifest.read_bytes()).hexdigest(),
             prior_annotation_sha256=hashlib.sha256((pilot/"annotations"/(pilot_meta["clip"]+".txt")).read_bytes()).hexdigest())
with zipfile.ZipFile(source) as src,zipfile.ZipFile(partial,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as dest:
    sequences = defaultdict(list)
    annotations = {}
    for name in src.namelist():
        if "/sequences/" in name and name.endswith(".jpg"):
            sequences[Path(name).parent.name].append(name)
        if "/annotations/" in name and name.endswith(".txt"):
            annotations[Path(name).stem] = name
    for clip in sorted(sequences):
        if clip==pilot_meta["clip"]:
            continue
        prefix = "visdrone2019_remaining6/"+clip
        manifest = dict(dataset="VisDrone2019-VID-val",clip=clip,frames=[],native_fps=None,
                        source_archive_sha256=expected,note="영상 전체 프레임. 추가 학습 없이 고정 모델 평가. 원본 FPS는 확인되지 않음.")
        dimensions = set()
        for name in sorted(sequences[clip]):
            image = src.read(name)
            with Image.open(io.BytesIO(image)) as obj:
                width,height = obj.size
            dimensions.add((width,height))
            rel = "sequences/"+clip+"/"+Path(name).name
            dest.writestr(prefix+"/"+rel,image)
            manifest["frames"].append(dict(frame_id=int(Path(name).stem),file=rel,width=width,height=height,
                                           sha256=hashlib.sha256(image).hexdigest()))
        ids = [f["frame_id"] for f in manifest["frames"]]
        if ids!=list(range(1,len(ids)+1)):
            raise ValueError(f"프레임 순서 확인 필요: {clip}")
        annotation = src.read(annotations[clip])
        manifest["annotation_sha256"] = hashlib.sha256(annotation).hexdigest()
        dest.writestr(prefix+"/annotations/"+clip+".txt",annotation)
        encoded = json.dumps(manifest,ensure_ascii=False,indent=2).encode()
        dest.writestr(prefix+"/manifest.json",encoded)
        index["clips"].append(dict(clip=clip,directory=clip,frames=len(ids),dimensions=[list(d) for d in sorted(dimensions)],
                                  manifest_sha256=hashlib.sha256(encoded).hexdigest(),annotation_sha256=manifest["annotation_sha256"]))
        print(clip,"준비 완료:",len(ids),"장",sorted(dimensions),flush=True)
    if len(index["clips"])!=6:
        raise ValueError("추가 영상 6개 확인 필요")
    index["total_frames"] = sum(c["frames"] for c in index["clips"])
    dest.writestr("visdrone2019_remaining6/index.json",json.dumps(index,ensure_ascii=False,indent=2))
with zipfile.ZipFile(partial) as check:
    if check.testzip() is not None:
        raise ValueError("생성 ZIP 손상")
partial.rename(destination)
(data/"remaining6_index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2))
with destination.open("rb") as stream:
    checksum = hashlib.file_digest(stream,"sha256").hexdigest()
(data/"remaining6_archive_info.json").write_text(json.dumps(dict(file=str(destination.resolve()),bytes=destination.stat().st_size,sha256=checksum),indent=2))
print("완료:",destination,flush=True)
print("추가 프레임:",index["total_frames"],"크기:",destination.stat().st_size,"SHA256:",checksum,flush=True)
