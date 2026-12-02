# EVA 최종 87k 보드 경로

## 구현 범위

```text
1280×960 NV12 카메라
  → BGR, 336×336 직접 리사이즈, RGB 정규화
  → 오른쪽과 아래 정규화 값 0 패딩, 352×352
  → EVA PatchEmbed와 위치 정보, blocks[0:4]
  → NCHW (1,1408,22,22)
  → 최종 87k FENet, (1,256,12,12)
  → 10비트 양자화와 16×16 타일, 192×192
  → HM QP20
  → TCP 요청과 서버 복원, DRNet, blocks[4:]와 최종 검출
  → 같은 입력 프레임의 원본 좌표로 박스 표시
```

보드는 RK3588 NPU CORE0과 CPU를 함께 사용한다. FENet의 RMS 정규화는 학습 가중치를 유지하면서 계산 순서를 바꿔 FP16 범위를 안정화했다. 최종판은 `32*sqrt(mean((x/32)^2)+epsilon/1024)`를 분모로 사용한다. 20k에서 사용한 중간 배율 복원을 최종 가중치에 그대로 적용하지 않는다.

## 실제 검증 결과

| 검사 | 결과와 범위 |
|---|---|
| CPU 원본과 안정화 ONNX | 상대 L2 최대 약 `2.18e-7`인 비율 값, 제공 샘플 3개 |
| FENet 실제 NPU | CPU 기준 상대 L2 약 0.0597~0.0631%, 샘플 3개 |
| 앞 4블록과 FENet | 예열 3회 후 5회 API 중앙값 1,473.05ms, 고정 사진 누적 상대 L2 0.5940% |
| 골든 코덱 | CPU 기준 샘플 3개 × QP20/25의 양자화, HM 비트스트림, 복호와 통계 복원 일치 |
| 고정 사진 연결 | TCP 연결 하나로 3회 완료, HM 7,578B, 입력 버퍼부터 응답 중앙값 3,207.39ms |
| 카메라 | 60초 설정, 19프레임, 전처리부터 응답 중앙값 3,097.20ms, HM 중앙값 7,827B |

고정 사진은 정규화된 버퍼부터, 카메라는 전처리 시작부터 계측했다. 카메라 루프는 904프레임을 읽고 19프레임을 선택했으며 마지막 처리와 종료를 포함해 약 62.02초였다. 최신 대기 입력 한 장만 유지하므로 모든 카메라 프레임의 검출을 의미하지 않는다. 서버 처리 시간은 응답값이며 RTT와의 차이도 순수 네트워크 시간으로 단정하지 않는다. 최종 학습판의 mAP, 소비 전력과 장시간 안정성은 미측정이다.

## 코드 위치

| 원래 실험 폴더 | Git 위치 |
|---|---|
| `eva01_board_k4_layout_v2` | `experiments/eva01/eva01_board_k4_layout_v2` |
| `eva01_fenet_L100_full_validation` | `experiments/eva01/eva01_fenet_L100_full_validation` |
| `eva01_fcm_network_full87k` | `experiments/eva01/eva01_fcm_network_full87k` |
| `eva01_fcm_camera_full87k` | `experiments/eva01/eva01_fcm_camera_full87k` |

최종 FENet 변환과 수치 검사는 `src/convert_stable_rms.py`, `src/verify_local.py`, `src/build_rknn.py`, `src/test_board.py`에 있다. 통신은 `src/check_network.py`, 보드 부호화는 `src/board_encoder.py`, 카메라는 `src/live_camera.py`, 미리보기는 `src/preview.py`에 있다.

작은 `vendor/eva_send_test.py`와 `eva_protocol.md`는 서버 담당자가 제공한 프로젝트 연결 소스이다. 카메라의 `vendor/check_network.py`는 통신 코드의 검증 당시 복사본이다. 공식 EVA와 Detectron2 등 외부 저장소 전체는 포함하지 않는다.

## 실행 전제와 별도 파일

기존 검증 장비와 파일을 재사용하는 도구이며 새 장비의 설치를 자동화한 배포본이 아니다.

- 보드 Python: `~/yolox_project/.venv/bin/python`, Python 3.10, PyTorch 2.2.0, NumPy 1.26.4, RKNN Toolkit2/Lite2 2.3.2.
- 원래 보드 경로는 `~/yolox_project/experiments/<원래 실험 폴더>`이다. Git의 중첩된 디렉터리를 그대로 새 위치에서 실행하는 방식이 아니다.
- 앞 4블록 RKNN과 기준 입력, `contract.json`, 최종 검증 실행의 `report.json`과 `build_report.json`, 최종 FENet RKNN이 필요하다. 통신 도구는 기록된 해시와 성공 상태를 검사한다.
- 최종 FENet 번들과 골든 샘플은 팀원 전달본을 별도 준비한다. FENet과 DRNet은 같은 학습의 쌍이어야 한다.
- HM-18.0 인코더와 디코더, 설정 파일도 기존 검증 위치에서 준비한다.
- 맥북의 `run_from_mac.sh`는 기존 설치용 `*_tools.tar.gz`를 요구한다. 압축파일과 모델은 Git에 포함하지 않았다. `configs/delivery.json`과 `package_files.json`은 당시 묶음의 크기와 해시 기록이며, 소스 폴더를 임의로 압축하면 같은 파일로 간주되지 않는다.
- 로컬 단위 테스트 일부는 제외된 골든 배열, 원래 설치 묶음 또는 이전 실행의 작은 바이너리 샘플이 필요하다. Python 구문 검사를 통과한 것과 실제 NPU 또는 서버 검증을 구분한다.

최종 FENet RKNN SHA256은 `a8074a39bb01eb12c480e40c14b2109add7aaf5e6927ac5414ca945577bc2e54`이며, prefix RKNN은 `b6d833638fe9e99e54b1fa8dd5fa13cb611c8216ae50965c8e27b302e531ebb6`이다. 서버 DRNet 버전은 담당자가 확인했으며 현재 프로토콜은 필수 모델 해시 응답을 제공하지 않는다.

20k 폴더와 최종 87k 폴더를 혼용하지 않는다. 이 문서의 최신 성공 상태와 각 폴더에 보존한 개발 당시 README의 다음 단계 안내를 구분한다. 실제 결과 요약은 각 폴더의 `results/board_final87k_pass_20261130.json`, `configs/board_network_success_20261130.json`, `configs/board_camera_success_20261130.json`에 보존했다.
