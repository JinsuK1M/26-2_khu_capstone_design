EVA FENet RMS16 ONNX 변환 스크립트

용도
학습을 다시 하지 않고, 추론용 별도 ONNX에서 RMS 제곱 중간값의 FP16 범위 초과를 줄인다.
mean(x^2) 대신 mean((x/16)^2)*256을 계산한다. 분자와 epsilon 위치/값은 바꾸지 않는다.
고정 입출력은 features float32[1,1408,22,22] → y float32[1,256,12,12]이다.
기존과 같은 Pow→ReduceMean RMS6개를 검사한다. 다른 구조는 자동 추측하지 않고 중단한다.

필요 환경
Python3.8 이상 문법, numpy/onnx/onnxruntime. PyTorch는 이 도구 자체에는 필요하지 않다.
실제 도구 실행 검증은 Mac Python3.12/ONNX1.16.1/ORT1.23.2에서 수행했다.
Python3.8은 문법 호환만 확인했으며 moana 런타임을 직접 시험한 것은 아니다.

권장 실행 예
먼저 새 학습 가중치로 내보낸 원본 ONNX가 새 PyTorch 기준과 일치하는지 확인한다.
그 다음 새 출력 파일 이름으로:

python convert_fenet_rms.py \
  --input-model bundle_final/fenet_eva_k4.onnx \
  --output-model fenet_eva_k4_rms16.onnx \
  --samples-dir bundle_final/samples \
  --fold-static \
  --report final_rms16_validation.json

입력 특징은 input_*.npy 최소3개이며 각각 float32[1,1408,22,22]여야 한다.
golden_eva_fenet.zip의 y_0~2.npy는 코덱 입력용 FENet 출력이므로 이 도구의 입력이 아니다.
동일 모델 앞4블록 출력의 기존 input_*.npy를 재사용해 CPU 동치를 비교할 수 있다.
출력 기준은 항상 --input-model의 새 원본 ONNX에서 다시 계산한다.
예전20k output_torch_*.npy를87k 모델의 정답으로 대입하지 않는다.

--fold-static
RMS 변경 전에 ORT BASIC 최적화/상수 접기를 적용한다. Shape/Gather/Mod 등 고정크기 연산
정리를 위해 권장한다. 현재 모델은 기존 검사에서283노드가100노드로 정리됐다.
상수 접기는 initializer 이름/형상/표현을 바꿀 수 있으므로 원본 전체 출력과도 비교한다.
이미 상수 접기를 마친 모델이면 이 옵션 없이도 사용할 수 있다.
RMS 변경 자체는 그 단계 입력인 working 모델의 모든 기존 initializer를 그대로 보존한다.
재학습하거나 손실함수/입력 해상도를 바꾸는 도구가 아니다.

검사 및 보존
- 원본/기존 출력 모델 및 샘플을 덮어쓰지 않는다.
- RMS 변화만으로 기존 working initializer가 달라지면 중단한다.
- 중복 적용, 잘못된 입력, 내용이 같은 중복 입력을 거부한다.
- CPU 출력의 상대L2가 새 원본 ONNX 대비1e-5 이하여야 한다.
- 검사 샘플의 조정된 제곱값과 복원된 평균 제곱값이 FP16 유한 범위 안에 있어야 한다.
- 모두 통과한 뒤에만 별도 ONNX를 저장한다. 실패 시 보고서에 원인/범위를 남긴다.
- scale 기본값은16이며2의 거듭제곱만 허용한다. 자동으로 값을 키워 합격시키지 않는다.

현재2만 장 모델 검증 결과
원본 ONNX에 RMS만 적용: 샘플3개 CPU 상대L2=0.
상수 접기 후 RMS 적용: 원본 ONNX 대비 CPU 상대L2 최대2.18e-7.
상수 접기 경로 산출물과 기존 보드 검증 후보의 CPU 출력은 샘플3개 모두 차이0.
검사한 RMS 중간값 최대는 약27598로65504 미만이었다.
기존 보드 후보는 실제 NPU에서 상대L2 약0.06%를 확인했다.
이 새 CLI 산출물 자체의 NPU 실행이나8.7만 장 최종 가중치는 아직 검증하지 않았다.

최종본 전달 때
변환 전 원본 ONNX, 변환 ONNX, 보고서, 같은 모델의 CPU 검증 입력/출력을 함께 전달한다.
입출력 규격이 같아도 새 가중치는 중간값 범위가 달라질 수 있다.
최종 모델은 대표 입력으로 CPU/실제 RKNN/NPU 비교를 다시 확인해야 한다.
현재 샘플의 CPU 통과만으로 모든 입력의 FP16 안전성이나 최종 탐지/mAP를 보장하지 않는다.
FENet과 DRNet은 같은 학습 버전으로 맞춰야 한다.

포함된 validation 자료
현재20k 모델의 raw/folded CPU 검사, 실패 제어 검사, 기존 보드 후보와의 CPU 비교,
golden3샘플의 양자화/YUV/제공된 복호 프레임 역양자화 비교 결과.
실제 ONNX 모델/학습 가중치/입력 배열은 이 작은 도구 ZIP에 포함하지 않는다.
