"""HEVC 평가 전 COCO 입력 크기·원래 순서의 해상도 변경 확인. 이미지/정답 수정 없음."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--dataset',type=Path,required=True)
a=p.parse_args();root=a.dataset.expanduser().resolve();path=root/'manifest.json'
m=json.loads(path.read_text());frames=m['frames']
sizes=Counter((f['width'],f['height']) for f in frames)
even=Counter(((f['width']+1)//2*2,(f['height']+1)//2*2) for f in frames)
changes=sum((a['width'],a['height'])!=(b['width'],b['height']) for a,b in zip(frames,frames[1:]))
print(json.dumps(dict(images=len(frames),manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
 unique_sizes=len(sizes),unique_even_padded_sizes=len(even),resolution_changes_in_manifest=changes,
 odd_size_images=sum(f['width']%2!=0 or f['height']%2!=0 for f in frames),
 min_width=min(f['width'] for f in frames),min_height=min(f['height'] for f in frames),
 max_width=max(f['width'] for f in frames),max_height=max(f['height'] for f in frames),
 top_sizes=[dict(width=w,height=h,count=count) for (w,h),count in sizes.most_common(15)]),ensure_ascii=False,indent=2))
