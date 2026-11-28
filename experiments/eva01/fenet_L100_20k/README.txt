EVA-01 FENet L100 20k 보드 변환 검사

팀원 제공: 2만 장, L100, 22 epoch 최종 FENet. 8.7만 장 최종본과 별도 보존한다.
이 폴더의 원본 번들/샘플은 수정하지 않는다. 기존 EVA 앞4블록과 YOLOX 파일도 변경하지 않는다.

입력: float32 NCHW (1,1408,22,22), 이미 계산한 raw EVA k4 특징.
출력: float32 NCHW (1,256,12,12), 코덱에 넣기 전 학습 압축 특징 y.
이미지 RGB/mean/std 정규화를 FENet 입력에 다시 적용하지 않는다.
출력 y 자체는 HEVC/HM 비트스트림이 아니며 아직10비트 양자화하지 않았다.
후속 CPU10비트 양자화와192x192 타일링/HM, DRNet/서버 연결은 이번 코드 범위 밖이다.

원본 ONNX SHA256:
e8ac1c4f9efa2051f2202784abe16d5d2ccc4eadc9402562133f62ea1bfa11cd
COCO500 ID 파일 SHA256:
b104c25b842dd754cc5b669f737e195e86811f8f1bc7fd8f58ac33587f979706
팀원 안내의 원래 tar.gz SHA256:
b7190eb235d7ea3920228b7da7e6a01e54ff38c4addfa5ef856f4cf86f51821e
실제 받은 것은 ZIP이므로 이 tar.gz 전체 해시는 원본 tar.gz 부재로 확인하지 못했다.
받은 ZIP과 풀린 파일들은 파일별로 일치하며 모델은 spec.json 해시와 일치한다.
받은 ZIP SHA256: ad4af63fac4fc0250ab4436ab79e1f35705cfafa8000576dcaefe127e4bd2be9

Mac 확인: 원본 ONNX/PyTorch CPU 샘플3개 상대L2 약3.0e-7, 정적 후보 약3.1~3.2e-7.
ONNX Runtime1.23.2 BASIC 상수 접기/최적화 후보는 표준 ONNX 연산만 포함하며
283노드가100노드로 줄고 Shape/Gather/Cast/Mod가 제거됐다.
원본 모델과 정적 후보의 차이는 상대L2 약2.1~2.2e-7. 재학습한 것이 아니다.
이 검사는 NPU 변환/실행 성공이나 탐지 정확도/mAP 검증이 아니다.

보드 위치:
  ~/yolox_project/experiments/eva01_fenet_L100_20k
기존 보드 가상환경:
  ~/yolox_project/.venv
보드 실행:
  source ~/yolox_project/.venv/bin/activate
  bash run_board.sh

기본 fixed 검사 순서:
1. 번들 무결성/샘플 및 기존 보드 COCO500 전체 ID 순서 비교(manifest가 있을 때).
2. 보드 ONNX Runtime으로 정적 후보 생성 및 PyTorch CPU 샘플과 재검증.
3. RKNN2.3.2, target rk3588, INT8 양자화 없이 빌드.
4. 실제 RKNNLite CORE0, 특징 입력 data_format=nchw로 실행.
5. 워밍업3회 후 샘플당5회 측정. 출력 변환/비교는 API 시간 밖에서 수행.
6. 기존 EVA 보드 특징 파일이 있으면 같은 특징의 FENet ONNX CPU 출력과 추가 비교.

원본 그래프를 직접 시험하려면:
  bash run_board.sh original
수정 전/정적 변환물과 빌드/실행 결과는 별도 variant·새 runs 폴더로 보존한다.
기존 결과를 삭제하지 않고 configs/build_result_<variant>.json만 최신 빌드를 가리킨다.

결과가 completed여도 확인한 것은 FENet 특징의 잠정 수치 기준(relativeL2<=0.02,
cosine>=0.999)뿐이다. 이후 코덱 복원/최종 탐지/mAP는 실제 경로에서 별도 확인한다.
컴파일러에 CPU 연산 배치가 있으면 혼합 실행이며 NPU 전용 실행으로 표현하지 않는다.
새 Python 패키지는 설치하지 않는다. 기존 numpy/onnx/onnxruntime/RKNN 환경을 사용한다.

출력: runs/board_check_<시각>.log, runs/build_<variant>_<시각>/report.json,
runs/npu_<variant>_<시각>/report.json 및 npu_y_sample_*.npy.
저장된 이전 보드 특징으로 연결한 경우 npu_y_saved_board_feature.npy와
cpu_y_saved_board_feature.npy도 저장한다. 실제 prefix와 FENet의 연속 호출을
측정한 것이 아니라 이미 저장된 prefix 출력 파일을 입력한 추가 검사다.

팀원 본 학습 최종본이 오면 새 버전 폴더/해시/CPU 기준 샘플로 검사한다.
파일 이름만 같다고 이20k 번들의 해시 검사나 샘플 비교를 생략하지 않는다.

진단 보강: FENet 실행기 진단 보강 패치

사용자 보고: board_check_20261129_000108.log 0바이트, 검사 프로세스와 report.json 없음.
기존 작업은 진행 중이 아니며 종료 원인은 미확정이다. OOM 또는 NPU 미지원으로 단정하지 않는다.

수정 범위: 실행기 전체 stdout/stderr, 부모 셸 종료 정보, import 전 시작 로그,
단계별 report.json, time -v 계측, Python faulthandler를 추가한다.
원본 ONNX·샘플·학습 가중치·텐서 계산·허용오차·NPU 코어·양자화 설정은 변경하지 않는다.
원본 로그는 새 파일 이름으로 보존한다. 기존 모델을 다시 전송하지 않는다.

실행: 기존 eva01_fenet_L100_20k 폴더에 이 압축파일을 풀고 bash run_board.sh
진단 import 단계는120초, CPU 검사는300초 제한이며 이 한도는 정상 소요시간이 아니다.
RKNN 빌드는 기존1200초, 실행 검사는300초 한도를 유지한다.
커널 OOM 기록을 읽을 수 없으면 OOM을 배제하지 않는다. 종료 코드137만으로도 OOM을 확정하지 않는다.

로컬 검증: Python import, 셸 정상/오류/상태137/CPU오류 제어, 테스트 자식 SIGKILL의
부모 메시지 기록, CPU 샘플 재검증 통과. 정적 ONNX SHA256 동일.
실제 보드 중단 원인의 재현·해결을 확인한 것은 아니다.

설정 JSON 파싱 실패 복구:
진단 보강 후 보드 라이브러리 import는 정상이고 configs/bundle_manifest.json을 읽는
단계에서 JSONDecodeError로 중단된 기록을 받았다. 로컬 원본과 준비한 전체tar의
manifest는 정상이다. 보드 파일 내용이 달라진 경위는 미확정이다.

  python -u src/repair_bundle_manifest.py --run

이 도구는 정상20k 번들의 기대 해시를 내장하며, 모델/샘플10개를 먼저 모두 검사한다.
모두 정상이면 기존 비정상 manifest를 백업하고 정상 설정을 복구한 뒤 실행기를 호출한다.
누락/크기/해시 불일치가 있으면 전체 목록을 출력하고 모델을 건드리지 않은 채 중단한다.
복구 보고서의 completed는 무결성/설정 확인 완료이며 FENet NPU 성공을 의미하지 않는다.

번들 데이터 재전송 복구 (2026-11-29)
보드 보고: 10개 파일 모두 size_mismatch. 실제 크기는 아직 미확인이다.
보드 여유 공간은 사용자 확인 기준 8.5GB이며, 현재 공간 부족 상태는 아니다.
이 결과만으로 불일치가 발생한 원인이나 NPU 호환성을 판단하지 않는다.
Mac의 원본 파일 및 기존 전달 압축파일 내부 10개 파일은 모두 기준 크기/해시와 일치했다.

새 전달 파일: eva01_fenet_L100_20k_bundle_data.tar.gz
크기: 80435326 bytes (내부 원본 합계 86603395 bytes)
SHA256: efa0c817f5f1ee15e4b11c625dcb4cb0aec8a88b4cf8096053432f0bdbb8b3c9
이는 데이터 복구용으로 새로 만든 압축파일의 해시다. 팀원 원본 tar.gz 해시와 구분한다.
기존 로그/실행기/검사 설정을 덮지 않도록 bundle/ 안의 원본 10개 파일만 포함했다.

새 repair_bundle_manifest.py를 src/에 복사한 뒤 보드에서:
  python -u src/repair_bundle_manifest.py --restore-archive ../eva01_fenet_L100_20k_bundle_data.tar.gz --run

압축파일 해시/여유 공간을 확인하고 임시 폴더에 풀어 10개 파일의 크기/해시를 검사한다.
검증이 끝난 후에만 기존 bundle을 bundle_before_restore_<시각>에 보관하고 교체한다.
기존 파생 fixed ONNX도 .before_restore_<시각>.bak으로 보관하여 CPU 단계에서 다시 만든다.
잘못된 기존 manifest도 별도 .bak으로 보관한 뒤 복구한다. 기존 runs는 그대로 유지한다.
그 후 CPU 비교 → RKNN 변환 → 실제 보드 샘플 비교를 실행한다.
이 도구의 Mac 파일 복구 검사는 통과했다. 보드 복구 및 NPU 검사는 아직 미실행이다.


맥북 로그를 남기는 CPU 재시험:
Mac에서 bash run_cpu_check_from_mac.sh 실행. 보드 접속 비밀번호가 필요하다.
전원 연결 교체 후 재시험(01:12)은 파일10개 size_mismatch로 중단됐다.
이 시도에서는 CPU 추론/RKNN 변환이 시작되지 않았다. 파일 실제 크기는 미확인이다.
전원 문제나 저장장치 고장을 확정하지 않는다. 전원 교체는 기존 불일치 파일을 복구하지 않는다.

Mac에서 bash run_cpu_check_from_mac.sh --repair 실행하면:
- Mac 원본 압축파일/복구 도구 해시 확인 후 정상 파일 재전송(약77MiB).
- 보드 복구 전 파일별 실제 크기/기대 크기/할당블록, 마운트/공간/부팅 ID 기록.
- 검증된 번들 복구(기존 파일 보관), sync, 전체 무결성 재확인, CPU 검사 코드 해시 확인.
- 모두 통과할 때만 기존4스레드 CPU 비교 실행(300초 제한). RKNN은 자동 시작하지 않는다.
- 출력과 전송/원격 명령 종료 코드는 Mac runs/mac_cpu_check_<시각>_<PID>.log에 남긴다.
SCP와 SSH 접속에 비밀번호 입력이 각각 필요할 수 있다.
sync 후 무결성 통과도 향후 재부팅 후 데이터 보존이나 전원 원인을 입증하는 검사는 아니다.
Mac 셸/원격 셸 문법 및 모의 전송 실패/SSH 종료 코드/로그 보존 검사는 통과했다.
실제 보드에서 이 보강 실행기의 복구와 CPU 검사는 아직 미실행이다.


실제 보드 CPU 검사 통과 (2026-11-29 01:16):
복구 전 번들10개는 모두 0바이트/할당블록0으로 확인됐다. 원인은 미확정이다.
재전송/복구/sync/전체 무결성 재확인 후 원본 및 정적 ONNX 각각 샘플3개 비교 통과.
CPU 검사는 time-v 기준5.04초, 최대 RSS340660KiB, 종료 코드0.
원본 상대L2 약3.02~3.08e-7, 정적 약3.15~3.22e-7, COCO500 전체ID와 순서 일치.
보드 생성 정적 ONNX SHA256: de3f3e35a89bdf3998ca158b92c007d096d0d5431d93fd01ff4943d7e4055ba2
Mac 생성 파일과 직렬화 해시가 다르므로 Mac 해시로 보드 파일을 차단하지 않는다.
이 결과는 보드 정적 파일 자체의 CPU 수치 검증이며 구조/가중치의 바이트 동일성 주장은 아니다.
기록: results/board_cpu_pass_20261129.json. RKNN/NPU는 아직 미검증.

다음 단계(Mac에서 실행): bash run_npu_check_from_mac.sh
현재 보드의 정적 ONNX 해시와 일치하는 CPU 검사 완료 기록을 먼저 확인한다.
검사 코드 해시 확인 → RKNN 변환(최대1200초) → sync → 실제 CORE0 비교(최대300초).
샘플3개 및 기존 실제 보드 특징 파일이 있을 때 추가1개를 비교한다.
빌드가 성공한 뒤 실행 검사만 다시 하려면: bash run_npu_check_from_mac.sh test
출력은 Mac runs/mac_npu_check_<시각>_<PID>.log에 저장한다.
Mac 셸/원격 셸 문법, 완료 기록 누락/현재 모델 변경 시 차단, 모의 SSH 상태 전달 검사 통과.
이 실행기의 실제 보드 변환/NPU 결과는 사용자 실행 이후 확인해야 한다.


보드 RKNN 결과 (2026-11-29 01:19):
빌드19.83초 완료, RKNN c9accaff..., 실제 CORE0 실행도 완료됐다.
샘플3개 API 중앙값 약56.2ms, 상대L2 약16.87~17.81%, cosine 약0.986~0.988.
저장된 보드 특징은56.17ms, 상대L2 약15.59%. 잠정 수치 기준 미통과로 needs_review.
컴파일 배치표80행 중 경계 Input/OutputOperator만 CPU이고 나머지78행은 NPU/FLOAT16.
이 결과는 형식 변환 경고가 원인임을 입증하지 않으며 FENet 통합 합격으로 사용하지 않는다.

CPU 내부값 조사에서 정규화 제곱 결과의 FP16 범위 초과를 발견했다.
CPU 제곱값을65504로 제한한 진단이 NPU 오차와 근접했으나 NPU 중간값 직접 확인은 아니다.
기존 결과를 보존하고 별도 experiments/eva01/fenet_scaled_rms_v1 후보를 준비했다.
수식 mean(x^2)를 mean((x/16)^2)*256으로 계산하며 가중치/분자/epsilon은 유지한다.
후보는 Mac CPU 샘플3개에서 기존 정적 ONNX 출력과 차이0. 실제 NPU 후보 결과는 미확인.
