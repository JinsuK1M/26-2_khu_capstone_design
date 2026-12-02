"""기존 float64 계산을 유지하고 낮은 점수 후보의 불필요한 연산을 생략한다."""
import numpy as np

def sigmoid(x):
    x=np.asarray(x,dtype=np.float64);p=np.empty_like(x);pos=x>=0
    p[pos]=1/(1+np.exp(-x[pos]));e=np.exp(x[~pos]);p[~pos]=e/(1+e)
    return p

def detect_fast(outputs,anchors,strides,ratio,pad,conf=.25,nms=.45):
    if len(outputs)!=3 or ratio<=0 or not 0<conf<=1:raise ValueError('입력 설정 오류')
    all_boxes=[];all_scores=[];all_classes=[]
    for i,raw in enumerate(outputs):
        raw=np.asarray(raw);size=640//int(strides[i])
        if raw.shape!=(1,255,size,size) or not np.isfinite(raw).all():raise ValueError('NPU 출력 오류')
        # 전치 결과는 뷰로 사용하며 전체 텐서를 float64로 복사하지 않는다.
        z=raw.reshape(3,85,size,size).transpose(0,2,3,1)
        obj=sigmoid(z[...,4].reshape(-1))
        ids=np.flatnonzero(obj>=conf)
        if not ids.size:continue
        ai=ids//(size*size);yy=(ids%(size*size))//size;xx=ids%size
        # score=obj*class <= obj. obj<conf 후보 제거는 기존 기준과 동일하다.
        cls_prob=sigmoid(z[ai,yy,xx,5:])
        classes=cls_prob.argmax(1);scores=obj[ids]*cls_prob.max(1)
        keep=scores>=conf
        if not keep.any():continue
        ai,yy,xx=ai[keep],yy[keep],xx[keep]
        scores,classes=scores[keep],classes[keep]
        xywh=sigmoid(z[ai,yy,xx,:4])
        xy=(xywh[:,:2]*2+np.stack((xx,yy),1)-.5)*strides[i]
        wh=(xywh[:,2:4]*2)**2*np.asarray(anchors[i],dtype=np.float64)[ai]
        all_boxes.append(np.concatenate((xy-wh/2,xy+wh/2),axis=1))
        all_scores.append(scores);all_classes.append(classes)
    if not all_boxes:return []
    boxes=np.concatenate(all_boxes);scores=np.concatenate(all_scores);classes=np.concatenate(all_classes)
    area=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1);selected=[]
    for c in np.unique(classes):
        ids=np.flatnonzero(classes==c);ids=ids[np.argsort(-scores[ids],kind='stable')]
        while len(ids):
            j=ids[0];selected.append(j);ids=ids[1:]
            if not len(ids):break
            inter=np.maximum(np.minimum(boxes[j,2:],boxes[ids,2:])-np.maximum(boxes[j,:2],boxes[ids,:2]),0).prod(1)
            iou=inter/np.maximum(area[j]+area[ids]-inter,1e-12);ids=ids[iou<=nms]
    result=[]
    for j in selected:
        box=(boxes[j]-np.asarray([pad[0],pad[1],pad[0],pad[1]]))/ratio
        result.append(dict(class_id=int(classes[j]),score=float(scores[j]),box=box.tolist()))
    return sorted(result,key=lambda d:-d['score'])
