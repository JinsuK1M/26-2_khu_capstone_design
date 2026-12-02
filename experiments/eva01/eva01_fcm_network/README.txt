EVA-01 FCM 보드→서버 고정 사진 TCP 연결 시험 (2026-11-29)

기존 실험/모델은 유지하고 새 eva01_fcm_network 폴더에만 결과를 저장한다.
서버 담당자가 보내 준 EvaLink.infer_fcm을 원본 그대로 보관하고 사용한다.
응답 길이는 런타임 어댑터로64MiB 이하로 제한하며 frame_id/오류/검출값을 검사한다.

전제:
- 서버100.90.83.29:9997에 eva_fcm + L100 2만 장 DRNet이 실행 중이어야 한다.
- 보드100.106.42.54에 이전 검증 모델/입력/HM 및 보고서가 있어야 한다.
- 최종87k 가중치를 이 코드의2만 장 DRNet에 섞어 쓰지 않는다.
- 서버 기능/가중치/정확한 server_ms 측정 경계는 클라이언트 응답만으로 증명하지 않는다.

맥북 실행:
bash run_from_mac.sh
기본은 saved 성공 후 board를 실행한다. 둘 중 실패하면 중단한다.
동일한1장, 각3요청, 각단계 하나의 TCP 연결 재사용. 워밍업 없이 첫호출 포함.
saved만 실행: bash run_from_mac.sh saved
board만 실행: bash run_from_mac.sh board

saved:
기존 board_encode_20261129_015932_330399의검증 stream.bin(10385B)과 metadata를 사용한다.
파일을 다시 압축하지 않고 실제 보드에서 서버로 보내 최종검출 응답을 확인한다.
이 구간 시간은 RTT이며 앞4블록/FENet/HM시간을 포함하지 않는다.

board:
이전 정상 입력버퍼→실제k4 RKNN→실제RMS수정FENet RKNN→양자화→HM QP20→TCP→검출응답.
모델/양자화/HM/기준 입력의 해시를 검사하고 재변환하지 않는다.
전체 normalized_input_to_response_ms는 한 번의 연속 구간을 실제 계측한다.
별도로 encode_ms, rtt_ms, server_ms를 기록한다. 중앙값을 더해 전체값을 만들지 않는다.
파일읽기/촬영/전처리/초기화/결과저장 제외. 센서E2E, 카메라연속동작, mAP가 아니다.

좌표:
시험 사진은336x336 직접리사이즈→RGB정규화→오른쪽/아래16px정규화0패딩.
헤더input_hw=[336,336], orig_hw=[336,336]로 보내검출도336좌표로 받는다.
이것은 카메라1280x960이 아니다. 실제 카메라 통합 때 해당프레임orig_hw를 보내야 한다.
mean/std는기존torch계산 결과의Python float를JSON으로전송하며소수자리수를자르지않는다.

시간/바이트:
RTT-server_ms는 transport_and_unmeasured_ms로저장한다.
응답직렬화/서버계측밖처리도포함할수있어순수네트워크시간으로부르지않는다.
서버측계측시작/끝과MPS동기화여부는서버담당자에게확인필요.
payload_bytes=HM비트스트림만. request_application_bytes=JSON+비트스트림+길이필드8B.
TCP/VPN헤더와응답바이트는그값에포함하지않는다.

결과:
보드 ~/yolox_project/experiments/eva01_fcm_network/runs/{saved,board}_<시각>/report.json
각응답response_000.json, metadata_000.json 등. board는마지막stream.bin과HM로그도저장.
맥북 runs/mac_network_<시각>_<PID>.log에원격출력저장.
기존파일재전송/검증,연결/초기화단계마다즉시진행로그를출력한다.

범위:
현재 로컬제어흐름/모의TCP서버검사는아래tests로실시한다.
실제보드/실제서버와의새통신결과는사용자실행후확인해야한다.
카메라연속입력은이번도구범위밖이며고정사진연결통과후진행한다.
