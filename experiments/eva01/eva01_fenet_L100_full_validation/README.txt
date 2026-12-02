EVA-01 L100 full87k 최종 FENet 보드 재검증

현재 상태
- 실제 받은 ZIP은 FENet+DRNet 합본이며 314847274 bytes입니다.
  SHA256 39bd233edf1b46e8e9c939849f543dc30ab3db53e6b0a4079a92c4e544d7c715
  메시지의78MB FENet 단독 ZIP 해시와는 다릅니다. 사용자는 합본으로 추정했습니다.
  원본 ZIP 발신자 해시 확인은 별도이며, 내부 spec의 모델 해시는 일치합니다.
- 원본 최종 ONNX와 제공된 새 PyTorch 샘플3개 CPU 상대L2 최대3.272e-7.
- 기존20k용 mean((x/16)^2)*256 복원은 최종 가중치에서 FP16 범위를 넘습니다.
  원본 제곱값 최대25,099,576, 평균제곱값 최대125,453.2(샘플3개 기준).
- 새 후보는 분모를32*sqrt(mean((x/32)^2)+eps/1024)로 계산합니다.
  기존 분자/학습 가중치를 유지하고 배율 복원을 sqrt 뒤로 이동합니다.
  원본 대비 CPU 상대L2 최대2.183e-7, 검사한 RMS 중간값 최대24,511.3.
  scaled epsilon과 원래 epsilon은 FP16 최소값보다 작습니다.
  CPU 동등성·선택 중간값 범위 통과는 실제 RKNN/FP16 동작 보장이 아닙니다.
  실제 빌드/NPU 수치 비교가 다음 단계입니다. 임의 입력 전체의 안전성 증명도 아닙니다.
- 최종golden3개의 양자화 프레임/YUV/통계가 기존 보드 함수와 정확히 일치합니다.
  제공된 복호 프레임6개의 통계 복원값도 정확히 일치합니다.
  Mac에서 HM 바이너리를 다시 실행한 결과는 아닙니다.

맥북에서 실행
bash "/Users/jinsukim/Documents/Codex/2026-10-17/referenced-chatgpt-conversation-this-is-an-2/work/experiments/eva01_fenet_L100_full_validation/run_from_mac.sh"

서버는 켜지 않아도 됩니다. SSH/SCP 비밀번호를 요청할 때 입력합니다.
새 패키지를 보드~/yolox_project/experiments/eva01_fenet_L100_full_validation에 설치합니다.
기존20k 폴더·모델·카메라/통신 코드는 변경하지 않습니다.
약80MB 도구 전송, 별도 RKNN 빌드, FENet 샘플3개 검사, 고정사진 k4→FENet 연속 검사,
golden3개×QP20/25의 실제 HM 부호화/복호화 비교를 순서대로 수행합니다.
빌드와 Lite 실행은 프로세스를 분리합니다. CORE0, 비양자화 RKNN입니다.
새 RKNN은 이번 runs/board_full_... 폴더에만 생성됩니다.
검사 종료 후 결과 ZIP을 맥북 같은 runs 폴더로 내려받고 내부 해시를 확인합니다.
수치 실패 또는 golden 불일치면 중단합니다. 모델을 자동 교체하지 않습니다.
부팅이 끊기면 검사 종료/복구로 간주하지 말고 로그와 부팅 ID를 확인하세요.

다음 단계
1. 실제 보드의 NPU 상대L2/코사인, 연속 경로 수치, HM6개 일치를 확인합니다.
2. 서버 담당자와 full87k DRNet 사용 버전/가중치 해시를 확인합니다.
3. 보드FENet/서버DRNet을 한 쌍으로 설정한 새 통신 도구로 고정사진부터 검증합니다.
4. 같은 버전으로 카메라 연속 동작을 재확인합니다.
현재2만 장 FENet을 최종 DRNet에 또는 반대로 연결하지 않습니다.

서버 전달/확인 정보
FENet 원본 ONNX: bd27eb403556bb0f4adfa1aecf31265a19ab1c4f0d5a0ef8e6fc8f31aecb93d1
FENet 보드 후보: 5dd556fb2dcea9fe2889a3aceb4fa576bd4ce0ed5df8df55879b0131d5f78f27
DRNet ONNX: 426de18adf86a435c957816da9bb0c07d9c27e3904d6281ad07ee7bbf962d560
DRNet TorchScript: c4bad0d56ade1a576c0c6aa653922219e009fd03fdc856fa76bba82d77ce4ead
입출력 규격은20k와 같습니다. 새 가중치 성능은 별도 확인해야 합니다.
QP20 제공 샘플 payload: 6807/7654/7793B. QP25:3447/4231/4254B.
이 값은3개 CPU golden의 비트스트림 크기이며, COCO평균·새 NPU·카메라 평균은 아닙니다.
