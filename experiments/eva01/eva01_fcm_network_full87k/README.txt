EVA-01 최종 L100 full87k 고정 사진 연결 검사

맥북 실행
bash "/Users/jinsukim/Documents/Codex/2026-10-17/referenced-chatgpt-conversation-this-is-an-2/work/experiments/eva01_fcm_network_full87k/run_from_mac.sh"

서버:100.90.83.29:9997, eva_fcm, 최종87k DRNet이어야 합니다.
프로토콜에는 필수 모델 해시 응답이 없어서 서버의 학습 버전은 팀원의 확인에 따릅니다.
기대 서버 TorchScript SHA256:
c4bad0d56ade1a576c0c6aa653922219e009fd03fdc856fa76bba82d77ce4ead
기대 서버 ONNX SHA256:
426de18adf86a435c957816da9bb0c07d9c27e3904d6281ad07ee7bbf962d560

이 도구는 별도 폴더에 작은 통신 코드만 설치합니다.
검증이 끝난 최종87k RKNN을 기존 검증 실행 폴더에서 읽습니다.
모델을 다시 변환하지 않고, 기존20k 모델·카메라·통신 코드를 수정하지 않습니다.
보드 검증 기록과 RKNN/고정 입력/양자화/HM 해시가 다르면 중단합니다.

검사 경로
정규화된 고정336/352 입력 → 보드 EVA 앞4블록 → 최종87k FENet
→10비트 양자화·192x192타일 → HM QP20 → TCP 송신
→서버 HM복호·통계복원·최종87k DRNet·남은 모델 → 검출 응답
같은 사진3회, 연결1개 재사용, 워밍업0회(첫 호출 포함).
검사한 응답은 프레임ID, 오류, 검출목록·좌표·점수, 유한한 시간 값입니다.
실제 카메라 실험·mAP·장시간 안정성 검사는 아닙니다.

시간과 크기
encode_ms: 정규화 입력부터 k4/FENet/검사/양자화/HM/파일I/O를 포함한 보드 부호화.
normalized_input_to_response_ms: 위 입력부터 서버 응답 수신까지. 초기화/이미지전처리 제외.
rtt_ms: 요청 헤더 송신 시작부터 응답 수신까지.
transport_and_unmeasured_ms: RTT-server_ms. 순수 네트워크 시간으로 단정하지 않습니다.
payload_bytes: HM 비트스트림만. request_application_bytes는 JSON/길이필드8B 포함.
결과저장/최종배열저장/로그는 해당 프레임 계측 종료 뒤에 수행합니다.

결과
보드 runs/network_full_...에 report.json,응답3개,metadata,마지막비트스트림/특징을 저장합니다.
실행 후 같은 ID로 맥북 runs/.../board_results에 결과를 내려받고 해시를 확인합니다.
실패하면 실패 단계와 오류를 저장하고 다음 프레임을 보내지 않습니다.
서버가 준비되지 않았으면 서버를 재시작하기 전에 클라이언트 종료 로그를 확인합니다.

다음 단계
고정사진 응답3회 통과 후 같은 최종본으로 카메라60초 연결을 검증합니다.
구버전 카메라 실행기는20k 모델을 사용하므로 이 고정사진 도구와 혼용하지 않습니다.
