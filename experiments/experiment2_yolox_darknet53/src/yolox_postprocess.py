"""CPU sigmoid, YOLOX grid decode, class-aware NMS. No torchvision dependency."""
import numpy as np


def sigmoid_predictions(logits):
    p=np.asarray(logits,dtype=np.float32).copy()
    if p.shape!=(1,8400,85) or not np.isfinite(p).all():
        raise ValueError(f'Invalid logits: {p.shape}')
    z=p[...,4:];v=np.empty_like(z);pos=z>=0
    v[pos]=1/(1+np.exp(-z[pos]))
    e=np.exp(z[~pos]);v[~pos]=e/(1+e)
    p[...,4:]=v
    return p


def postprocess(predictions,ratio,conf=.25,nms=.45):
    p=np.asarray(predictions,dtype=np.float64)[0].copy()
    if p.shape!=(8400,85) or not np.isfinite(p).all() or ratio<=0:
        raise ValueError('Invalid predictions or ratio')
    grids=[];strides=[]
    for s in (8,16,32):
        y,x=np.meshgrid(np.arange(640//s),np.arange(640//s),indexing='ij')
        grids.append(np.stack((x,y),-1).reshape(-1,2))
        strides.append(np.full((x.size,1),s))
    stride=np.concatenate(strides)
    p[:,:2]=(p[:,:2]+np.concatenate(grids))*stride
    with np.errstate(over='raise',invalid='raise'):
        p[:,2:4]=np.exp(p[:,2:4])*stride
    cls=np.argmax(p[:,5:],axis=1);scores=p[:,4]*np.max(p[:,5:],axis=1)
    keep=scores>=conf;p=p[keep];cls=cls[keep];scores=scores[keep]
    boxes=np.concatenate((p[:,:2]-p[:,2:4]/2,p[:,:2]+p[:,2:4]/2),axis=1)/ratio
    areas=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1)
    dets=[]
    for c in np.unique(cls):
        ids=np.flatnonzero(cls==c);ids=ids[np.argsort(-scores[ids],kind='stable')]
        while ids.size:
            i=ids[0];dets.append({'class_id':int(c),'score':float(scores[i]),'box':boxes[i].tolist()})
            ids=ids[1:]
            if not ids.size:break
            lo=np.maximum(boxes[i,:2],boxes[ids,:2]);hi=np.minimum(boxes[i,2:],boxes[ids,2:])
            inter=np.maximum(hi-lo,0).prod(1)
            iou=inter/np.maximum(areas[i]+areas[ids]-inter,1e-12)
            ids=ids[iou<=nms]
    return sorted(dets,key=lambda d:-d['score'])


def match_detections(actual,reference,iou_threshold=.5):
    used=set();matches=[]
    for d in actual:
        a=np.asarray(d['box']);best=None;best_iou=-1
        for i,r in enumerate(reference):
            if i in used or r['class_id']!=d['class_id']:continue
            b=np.asarray(r['box']);inter=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
            union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter
            iou=float(inter/max(union,1e-12))
            if iou>best_iou:best=i;best_iou=iou
        if best is not None and best_iou>=iou_threshold:
            used.add(best);matches.append({'reference_index':best,'iou':best_iou,
                'score_abs_difference':abs(d['score']-reference[best]['score'])})
    return {'matched':len(matches),'unmatched_npu':len(actual)-len(matches),
            'unmatched_reference':len(reference)-len(matches),'matches':matches}
