"""영상 비교 경로에서 공유할 COCO 클래스 대응 및 제외 영역 처리."""
import json
from pathlib import Path

VIS_TO_COCO = {1: 1, 2: 1, 3: 2, 4: 3, 6: 8, 9: 6, 10: 4}
COCO_NAMES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
CLASS_INDEX_TO_COCO = {0: 1, 1: 2, 2: 3, 3: 4, 5: 6, 7: 8}


def union_area(rectangles):
    """겹치는 사각형도 한 번만 세는 연속 좌표계 면적."""
    if not rectangles:
        return 0.0
    xs = sorted({r[0] for r in rectangles} | {r[2] for r in rectangles})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rectangles if r[0] < right and r[2] > left)
        if not spans:
            continue
        low, high = spans[0]
        height = 0.0
        for a, b in spans[1:]:
            if a > high:
                height += high-low
                low, high = a, b
            else:
                high = max(high, b)
        area += (right-left)*(height+high-low)
    return area


def ignored_fraction(box, ignored_boxes):
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return 1.0
    intersections = []
    for ix, iy, iw, ih in ignored_boxes:
        a, b = max(x, ix), max(y, iy)
        c, d = min(x+w, ix+iw), min(y+h, iy+ih)
        if c > a and d > b:
            intersections.append((a,b,c,d))
    return union_area(intersections)/(w*h)


def clip_box(box, width, height):
    x, y, w, h = box
    a, b = max(0.0, min(width, x)), max(0.0, min(height, y))
    c, d = max(0.0, min(width, x+w)), max(0.0, min(height, y+h))
    return [a,b,max(0.0,c-a),max(0.0,d-b)]


def ground_truth(source, manifest, frames):
    import numpy as np
    table = np.loadtxt(source/"annotations"/(manifest["clip"]+".txt"), delimiter=",", ndmin=2)
    if table.shape[1] != 10 or not np.isfinite(table).all():
        raise ValueError("정답의 열 수 또는 값 확인 필요")
    frame_map = {int(f["frame_id"]): f for f in frames}
    rows = {fid: [] for fid in frame_map}
    ignores = {fid: [] for fid in frame_map}
    counters = dict(selected_gt_before_region_filter=0, selected_gt_removed_by_region=0,
                    excluded_or_invalid_gt_rows=0)
    for row in table:
        fid, category = int(row[0]), int(row[7])
        if fid not in frame_map:
            continue
        f = frame_map[fid]
        box = clip_box(row[2:6].tolist(), f["width"], f["height"])
        if category not in VIS_TO_COCO or row[6] != 1:
            counters["excluded_or_invalid_gt_rows"] += 1
            if box[2] > 0 and box[3] > 0:
                ignores[fid].append(box)
        elif box[2] > 0 and box[3] > 0:
            rows[fid].append((VIS_TO_COCO[category], box))
            counters["selected_gt_before_region_filter"] += 1
    images = [dict(id=int(f["frame_id"]), file_name=f["file"], width=f["width"], height=f["height"]) for f in frames]
    annotations = []
    for fid, objects in rows.items():
        for category, box in objects:
            if ignored_fraction(box, ignores[fid]) >= .5:
                counters["selected_gt_removed_by_region"] += 1
                continue
            annotations.append(dict(id=len(annotations)+1, image_id=fid, category_id=category,
                                    bbox=box, area=box[2]*box[3], iscrowd=0))
    active = sorted({a["category_id"] for a in annotations})
    if not active:
        raise ValueError("선택 범위에 평가할 정답이 없습니다")
    dataset = dict(info={"description":"VisDrone COCO-overlapping subset"}, licenses=[], images=images,
                   annotations=annotations, categories=[dict(id=c,name=COCO_NAMES[c]) for c in active])
    return dataset, ignores, counters


def predictions(detections, frame, ignored_boxes):
    accepted = []
    removed = dict(outside_class_subset=0, ignored_or_invalid_box=0)
    for detection in detections:
        category = CLASS_INDEX_TO_COCO.get(detection["class_id"])
        if category is None:
            removed["outside_class_subset"] += 1
            continue
        x1,y1,x2,y2 = detection["box"]
        box = clip_box([x1,y1,x2-x1,y2-y1],frame["width"],frame["height"])
        if box[2] <= 0 or box[3] <= 0 or ignored_fraction(box, ignored_boxes) >= .5:
            removed["ignored_or_invalid_box"] += 1
            continue
        accepted.append(dict(image_id=int(frame["frame_id"]),category_id=category,
                             bbox=box,score=detection["score"]))
    return accepted, removed


def score(dataset, predictions_file):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import numpy as np
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    items = json.loads(Path(predictions_file).read_text())
    if items:
        result = coco.loadRes(items)
    else:
        result = COCO()
        result.dataset = dict(images=dataset["images"],categories=dataset["categories"],annotations=[])
        result.createIndex()
    evaluator = COCOeval(coco,result,"bbox")
    evaluator.params.imgIds = [im["id"] for im in dataset["images"]]
    evaluator.params.catIds = [c["id"] for c in dataset["categories"]]
    evaluator.params.maxDets = [1,10,100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = ["AP","AP50","AP75","AP_small","AP_medium","AP_large"]
    summary = {name:float(evaluator.stats[i]) for i,name in enumerate(names)}
    summary["per_class_AP"] = {}
    for index, category in enumerate(dataset["categories"]):
        values = evaluator.eval["precision"][:,:,index,0,-1]
        values = values[values >= 0]
        summary["per_class_AP"][category["name"]] = float(np.mean(values)) if values.size else None
    return summary
