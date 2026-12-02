"""COCO HEVC 평가 서버: 640x640 코덱 캔버스 복원→원본 크기 crop→기존 YOLOX 전처리.
기존 yolox_map_server.py와 같은 폴더. 다른 평가 모드는 그대로 위임.
"""
import time
import numpy as np
import torch
import yolox_server as base
import yolox_hw_server as hardware
from yolox_map_server import EvaluationServer, precise_detections
from yolox_split import preprocess


class HevcEvaluationServer(EvaluationServer):
    @torch.no_grad()
    def handle_hevc(self,hdr,payload,state):
        if 'original_hw' not in hdr:
            return super().handle_hevc(hdr,payload,state)
        dimensions=hdr['original_hw']
        if not isinstance(dimensions,list) or len(dimensions)!=2 or any(type(v) is not int for v in dimensions):
            raise ValueError('original_hw=[height,width] 정수 필요')
        h,w=dimensions
        if not (1<=h<=640 and 1<=w<=640):
            raise ValueError('원본 크기는 640x640 이하여야 합니다')
        if hdr.get('reset') or 'hevc' not in state:
            state['hevc']=base.HevcStream()
        hs=state['hevc'];tick=time.perf_counter()
        try:
            frames=hs.decode(payload)
        except Exception as error:
            raise ValueError('HEVC 평가 복원 오류: '+str(error)) from error
        decoded=time.perf_counter()
        if len(frames)!=1:raise ValueError('AU 하나에 복원 프레임 하나 필요')
        canvas,ptype=frames[0]
        if canvas.shape!=(640,640,3):raise ValueError('코덱 캔버스는 640x640 BGR이어야 합니다')
        # 원본 이미지는 좌상단에 위치. 원본 좌표계 유지, 이미지 확대/축소 없음.
        image=np.ascontiguousarray(canvas[:h,:w])
        x,ratio=preprocess(image,640);prepared=time.perf_counter()
        pred=self.model(x);inferred=time.perf_counter()
        dets=precise_detections(pred,ratio,conf=self.conf,nms=.45);end=time.perf_counter()
        timings=dict(decode_ms=(decoded-tick)*1000,preprocess_ms=(prepared-decoded)*1000,
                     infer_ms=(inferred-prepared)*1000,post_ms=(end-inferred)*1000)
        return dets,timings,dict(image_hw=[h,w],ratio=ratio,frame_type=ptype,decoded_index=hs.decoded-1,
            hevc_evaluation=dict(version='pad640_crop_original_v1',original_hw=[h,w],canvas_hw=[640,640]))


if __name__=='__main__':
    base.to_detections=precise_detections
    hardware.to_detections=precise_detections
    base.Server=HevcEvaluationServer
    base.main()
