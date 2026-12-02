# 보드 실험 코드

실험에 실제 사용한 코드와 작은 설정, 검증 요약을 보존한다. 모델과 데이터, 바이너리, 원본 로그는 별도 준비한다. 업로드 과정에서 기존 보드의 코드나 모델을 교체하지 않았다.

| 코드 | 원래 사용 위치와 목적 |
|---|---|
| `experiment2_yolox_darknet53/` | `~/yolox_project/experiments/experiment2_yolox_darknet53`, 전체 YOLOX 내보내기와 보드 정확도, 60장 재생 및 후처리 비교 |
| `experiment2_yolov5n/` | 같은 이름의 보드 실험 폴더, YOLOv5n 내보내기와 CPU 기준, 보드 정확도 및 후처리 비교 |
| `run_alternating_models.py` | 보드 `experiments/`에서 두 모델 각각 3회 교대 측정 |
| `run_three_way.py` | 같은 위치에서 두 보드 모델과 HW FCM 각각 3회 교대 측정 |
| `map_evaluation/` | 영상 전송과 무압축 특징, FCM의 COCO 평가 도구와 서버 어댑터 |
| `video_validation/` | `~/yolox_project/experiments/video_validation`, 연속 이미지 입력과 실제 카메라 경로 |
| `large_model_yolov5x6/` | 전체 모델 CPU, ONNX와 NPU 실행 가능성 검사 |
| `model_compatibility/internimage_cpu/` | CB-InternImage 사전 검사와 보드 전체 모델 CPU 검사 |
| `eva01/` | EVA 앞 4블록, 특징 수집, 20k 및 최종 87k FCM, 통신과 카메라 |

원래 보드 배치를 전제로 `Path.home()/yolox_project`와 폴더 이름, 모델 해시를 검사하는 코드가 있다. 파일을 임의로 이동하고 실행하면 경로 또는 무결성 검사에서 중단될 수 있다. `run_three_way.py`는 보드의 `darknet53` 코드와 저장 60장, 기존 모델, 서버, `tc` 명령이 필요하다. 로컬 PC에서 실행하는 단위 테스트와 실제 보드 실험은 구분한다.

`video_validation`의 VisDrone 코드는 입력 및 평가를 확인했던 별도 실험이다. 최종 COCO500 결과나 EVA 카메라 결과를 대체하지 않는다. `model_compatibility`에서 필요한 공식 외부 코드와 체크포인트는 포함하지 않는다.

[실험 비교와 결과 범위](../docs/experiment_code_index.md), [최종 EVA 실행 전제](../docs/eva01_full87k.md)를 먼저 확인한다.
