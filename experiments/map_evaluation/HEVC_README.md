# COCO HEVC 평가 추가

현재 COCO 500장은 크기117종, 홀수 크기202장이다. 기존 영상용1280x960 runner는 사용하지 않는다.

보드에서 원본 JPEG를 BGR로 읽고 원본 확대/축소 없이 640x640의 좌상단에 배치, 오른쪽/아래114 패딩. mpph265enc 1Mbps/GOP30/1fps메타데이터로 manifest 순서의 고정 시퀀스를 부호화한다. 서버가640x640을 복원한 뒤 original_hw로 잘라 원본 크기의 기존640 전처리를 적용한다. 정답 박스는 변경하지 않는다. 패딩영역도 부호화·비트배분에 영향을 주므로 실제 카메라 영상과 같은 압축 조건이라고 표현하면 안 된다.

서버: 기존 평가 서버와 같은 폴더에 yolox_hevc_map_server.py를 추가한다. yolox_map_server.py, yolox_hw_server.py, yolox_server.py, yolox_split.py와 기존 FCM 환경이 필요하다. 원래 파일은 수정하지 않는다.

```bash
python yolox_hevc_map_server.py --weights /actual/path/yolox_darknet.pth --port 9997 --conf 0.001
```

이전 평가 서버를 중지한 뒤 새 진입점을 실행. 나머지 평가 모드는 그대로 위임한다. PyAV가 필요하며 모델·번들은 기존 경로를 사용한다.

보드: board_hevc_coco_eval.py와 갱신된 score_coco.py를 기존darknet53폴더에 둔다. 기존 hevc_send.py와 GI/GStreamer를 사용한다.

```bash
python -u board_hevc_coco_eval.py --dataset "$HOME/yolox_project/evaluation/coco2017/subset_500_seed20261106" --host SERVER_IP --port 9997 --limit 20
python score_coco.py RESULT_FOLDER --modes hevc
```

20장 동작·채점 확인 뒤 --limit 0으로 전체500장을 평가. 새 인코더/서버연결을 워밍업 전용과 실제측정용으로 각각 만들며, 실제 세트는 image_id목록 첫 이미지부터 새스트림으로 시작한다. GOP및입력순서 고정. 원본좌표 crop과낮은confidence/반올림제거 설정을 응답에서확인한다.

이번 HEVC는640x640 코덱 캔버스, 기존 지연실험은1280x960 코덱 입력이다. 이 mAP와 이전 지연값을 동일조건의 속도-정확도 한 점으로 묶지 않는다. 해당 용도라면 동일 해상도 정책으로 지연을 추가 측정한다. COCO의 비연속 사진을 이어붙인 시퀀스 평가이며 실제 영상 품질·압축률의 대체 검증이 아니다.

로컬 문법 및 코덱없는6종 패딩/crop/전처리 일치만 검사. 보드GStreamer→서버PyAV실행은 사용자검증 필요.
