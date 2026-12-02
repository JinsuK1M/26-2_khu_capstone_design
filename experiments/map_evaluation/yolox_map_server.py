"""평가 전용 진입점. 기존 서버와 같은 폴더. conf=.001, NMS=.45, 반올림 없음."""
import math
import torch
import yolox_server as base
import yolox_hw_server as hardware
from yolox_split import COCO_CLASSES, postprocess


def precise_detections(pred, r, conf=.001, nms=.45):
    if not math.isfinite(r) or r<=0:raise ValueError('ratio 오류')
    output=postprocess(pred.clone(),80,conf,nms,class_agnostic=False)[0]
    if output is None:return []
    return [dict(box=[float(v/r) for v in (x1,y1,x2,y2)],
                 conf=float(obj*cls_conf),cls=COCO_CLASSES[int(c)])
            for x1,y1,x2,y2,obj,cls_conf,c in output.tolist()]


class EvaluationServer(hardware.HardwareServer):
    def __init__(self,weights,conf):
        if abs(conf-.001)>1e-12:
            raise ValueError('평가 서버는 --conf 0.001로 실행해야 합니다')
        super().__init__(weights,conf)
    @torch.no_grad()
    def handle(self,hdr,payload,state=None):
        result=super().handle(hdr,payload,state)
        result['evaluation']=dict(conf=.001,nms=.45,rounded=False,
                                  class_agnostic=False,version='coco_eval_v1')
        return result


if __name__=='__main__':
    base.to_detections=precise_detections
    hardware.to_detections=precise_detections
    base.Server=EvaluationServer
    base.main()
