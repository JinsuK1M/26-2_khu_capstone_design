# 평가 전용 서버 준비

기존 yolox_server.py / yolox_hw_server.py / yolox_split.py와 같은 폴더에 yolox_map_server.py를 둡니다. 모델과 FCM_BUNDLE_DIR는 기존 검증 경로를 사용합니다. 기존 파일은 수정하지 않습니다.

```bash
export FCM_BUNDLE_DIR="/actual/path/fcm_bundle"
python yolox_map_server.py --weights /actual/path/yolox_darknet.pth --port 9997 --conf 0.001
```

기존 서버를 종료한 뒤 시작합니다. 평가 전용 conf=.001, NMS=.45, class-aware, 박스/점수 반올림 없음입니다. 모든 응답에 evaluation 설정을 포함하여 보드가 검사할 수 있습니다.

모드 jpeg는 JPEG뿐 아니라 cv2가 읽을 수 있는 PNG도 받으므로 무손실 PNG 전송을 전체 모델 기준으로 사용할 수 있습니다. tensor 모드는 NPU dark3 무압축 기준, fcm은 SW, fcm_hw_v1은 HW 후보입니다. HEVC는 별도 시퀀스 규격 확정 후 평가합니다.
