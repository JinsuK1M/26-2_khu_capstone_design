"""가중치 데이터 없이 공식 체크포인트의 앞부분에서 텐서 메타데이터만 해석합니다."""
from collections import OrderedDict, Counter
from datetime import datetime
from io import BytesIO
import json
import math
from pathlib import Path
import pickle
import struct

ROOT=Path(__file__).resolve().parents[1]


def tensor_metadata(storage, offset, size, stride, *args):
    return dict(storage=storage,offset=offset,shape=list(size),stride=list(stride),numel=math.prod(size))


class MetadataOnly(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('collections','OrderedDict'):OrderedDict,
                 ('torch','FloatStorage'):'float32',('torch','HalfStorage'):'float16',
                 ('torch._utils','_rebuild_tensor_v2'):tensor_metadata}
        if (module,name) not in allowed:raise pickle.UnpicklingError('허용하지 않은 정의'+': '+module+'.'+name)
        return allowed[module,name]
    def persistent_load(self,pid):
        if not isinstance(pid,tuple) or len(pid)!=5 or pid[0]!='storage':raise pickle.UnpicklingError('알 수 없는 저장소 형식')
        _,dtype,key,location,numel=pid
        if dtype not in ('float32','float16'):raise pickle.UnpicklingError('자료형 오류')
        return dict(dtype=dtype,key=key,location=location,numel=numel)


def main():
    data=(ROOT/'vendor/checkpoint_prefix.bin').read_bytes()
    header=struct.unpack_from('<IHHHHHIIIHH',data)
    start=30+header[-2]+header[-1]
    assert data[:4]==b'PK\x03\x04' and header[3]==0
    obj=MetadataOnly(BytesIO(data[start:])).load()
    state=obj['state_dict']
    counts=Counter();storage={}
    for name,t in state.items():
        counts[t['storage']['dtype']]+=t['numel']
        storage[t['storage']['key']]=t['storage']
    info=dict(state='completed',checkpoint_bytes=4362821890,prefix_download_bytes=len(data),
              tensor_count=len(state),tensor_elements_by_dtype=dict(counts),
              all_tensor_elements=sum(counts.values()),
              storage_bytes=sum(v['numel']*(2 if v['dtype']=='float16' else 4) for v in storage.values()),
              all_tensors_as_fp32_gib=sum(t['numel']*4 for t in state.values())/1024**3,
              backbone_elements=sum(t['numel'] for k,t in state.items() if k.startswith('backbone.')),
              stage='공식 체크포인트 저장 자료형·실제 텐서 크기 확인',
              scope='파일 앞 1MiB의 pickle 메타데이터만 제한된 해석기로 읽음. 텐서 가중치 미수신·모델 미로딩. CPU/NPU 전체 실행·OOM 검증 아님.')
    folder=ROOT/'reports'/('checkpoint_metadata_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir(parents=True)
    (folder/'report.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    (folder/'tensor_metadata.json').write_text(json.dumps(state,ensure_ascii=False))
    print(json.dumps(info,ensure_ascii=False,indent=2));print('저장:',folder)


if __name__=='__main__':main()
