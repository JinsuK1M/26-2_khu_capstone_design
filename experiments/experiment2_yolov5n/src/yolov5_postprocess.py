"""YOLOv5n의 CPU 확률·좌표 복원과 클래스별 NMS."""
import numpy as np

def decode_logits(outputs,anchors,strides):
    if len(outputs)!=3:raise ValueError('출력은 3개여야 합니다')
    decoded=[]
    for i,z in enumerate(outputs):
        expected=640//int(strides[i]);z=np.asarray(z)
        if z.shape!=(1,255,expected,expected) or not np.isfinite(z).all():raise ValueError(f'출력 크기/값 오류: {z.shape}')
        b,_,h,w=z.shape;z=z.reshape(b,3,85,h,w).transpose(0,1,3,4,2).astype(np.float64)
        p=np.empty_like(z);pos=z>=0;p[pos]=1/(1+np.exp(-z[pos]));e=np.exp(z[~pos]);p[~pos]=e/(1+e)
        yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing='ij')
        grid=np.stack((xx,yy),-1)[None,None]-.5
        p[...,:2]=(p[...,:2]*2+grid)*strides[i]
        p[...,2:4]=(p[...,2:4]*2)**2*np.asarray(anchors[i]).reshape(1,3,1,1,2)
        decoded.append(p.reshape(1,-1,85))
    return np.concatenate(decoded,axis=1)

def postprocess(decoded,ratio,pad,conf=.25,nms=.45):
    p=np.asarray(decoded)[0]
    if p.shape!=(25200,85) or not np.isfinite(p).all():raise ValueError('복원 출력 오류')
    cls=p[:,5:].argmax(1);score=p[:,4]*p[:,5:].max(1);keep=score>=conf
    p=p[keep];cls=cls[keep];score=score[keep]
    boxes=np.concatenate((p[:,:2]-p[:,2:4]/2,p[:,:2]+p[:,2:4]/2),axis=1)
    area=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1);selected=[]
    for c in np.unique(cls):
        ids=np.flatnonzero(cls==c);ids=ids[np.argsort(-score[ids],kind='stable')]
        while len(ids):
            i=ids[0];selected.append(i);ids=ids[1:]
            if not len(ids):break
            inter=np.maximum(np.minimum(boxes[i,2:],boxes[ids,2:])-np.maximum(boxes[i,:2],boxes[ids,:2]),0).prod(1)
            iou=inter/np.maximum(area[i]+area[ids]-inter,1e-12);ids=ids[iou<=nms]
    result=[]
    for i in selected:
        b=(boxes[i]-np.array([pad[0],pad[1],pad[0],pad[1]]))/ratio
        result.append(dict(class_id=int(cls[i]),score=float(score[i]),box=b.tolist()))
    return sorted(result,key=lambda d:-d['score'])
