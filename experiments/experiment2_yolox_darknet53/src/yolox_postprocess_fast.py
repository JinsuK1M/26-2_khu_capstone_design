"""YOLOX 후처리 최적화. 기존 float32 sigmoid 및 float64 좌표 연산 유지."""
import numpy as np

def sigmoid32(z):
    z=np.asarray(z,dtype=np.float32);p=np.empty_like(z);pos=z>=0
    p[pos]=1/(1+np.exp(-z[pos]));e=np.exp(z[~pos]);p[~pos]=e/(1+e)
    return p

def detect_fast(logits,ratio,conf=.25,nms=.45):
    raw=np.asarray(logits,dtype=np.float32)
    if raw.shape!=(1,8400,85) or not np.isfinite(raw).all() or ratio<=0 or not 0<conf<=1:
        raise ValueError('입력 크기·값·설정 오류')
    raw=raw[0];obj=sigmoid32(raw[:,4]).astype(np.float64)
    ids=np.flatnonzero(obj>=conf)
    if not ids.size:return []
    cls_prob=sigmoid32(raw[ids,5:]).astype(np.float64)
    classes=cls_prob.argmax(1);scores=obj[ids]*cls_prob.max(1)
    keep=scores>=conf;ids=ids[keep];classes=classes[keep];scores=scores[keep]
    if not ids.size:return []
    # 원본 순서: 80x80 -> 40x40 -> 20x20, 각 스케일에서 행 우선.
    stride=np.where(ids<6400,8,np.where(ids<8000,16,32))
    local=ids-np.where(ids<6400,0,np.where(ids<8000,6400,8000))
    size=640//stride;grid=np.stack((local%size,local//size),1)
    xy=(raw[ids,:2].astype(np.float64)+grid)*stride[:,None]
    with np.errstate(over='raise',invalid='raise'):
        wh=np.exp(raw[ids,2:4].astype(np.float64))*stride[:,None]
    boxes=np.concatenate((xy-wh/2,xy+wh/2),1)/ratio
    area=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1);result=[]
    for c in np.unique(classes):
        order=np.flatnonzero(classes==c);order=order[np.argsort(-scores[order],kind='stable')]
        while order.size:
            j=order[0];result.append(dict(class_id=int(c),score=float(scores[j]),box=boxes[j].tolist()));order=order[1:]
            if not order.size:break
            inter=np.maximum(np.minimum(boxes[j,2:],boxes[order,2:])-np.maximum(boxes[j,:2],boxes[order,:2]),0).prod(1)
            iou=inter/np.maximum(area[j]+area[order]-inter,1e-12);order=order[iou<=nms]
    return sorted(result,key=lambda d:-d['score'])
