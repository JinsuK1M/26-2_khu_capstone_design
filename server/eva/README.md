# Server: EVA-01 k=4 분할 + FCM 복원 → 검출

보드가 EVA-01 검출기의 앞 4블록과 FENet, HM 압축을 실행해 보내면, 서버가 HM 복호 → 역양자화·통계 복원 → DRNet → blocks[4..39] → SimpleFeaturePyramid → Cascade R-CNN을 실행해 검출 결과를 돌려준다. 실행 환경은 MacBook Pro M3 Pro (MPS GPU)이다.

```text
보드: 336 리사이즈 → 352 패딩 → patch embed + 위치 정보 → blocks[0..3] → FENet (1,256,12,12)
      → 10비트 양자화 · 12×12 타일 16×16 (192×192) → HM-18.0 QP20  ≈ 8~10 KB
 → [TCP 9997] JSON 헤더(mode eva_fcm, mean, std, input_hw, orig_hw) + HM 비트스트림
서버: HM 복호 → /1023 · 타일 해제 · mean/std 복원 → DRNet (1,1408,22,22)
      → blocks[4..39] → FPN → RPN → Cascade ROI → 원본 좌표 박스
 → [TCP] JSON {frame_id, dets, server_ms, t}
```

패치 임베딩·위치 정보·앞 4블록은 서버에서 다시 계산하지 않는다. 무압축 특징(mode `eva_raw`, float32 (1,1408,22,22))도 같은 포트로 받는다.
수신 형식은 [EVA 서버 통신 규격](../../docs/eva_server_protocol.md), 환경 준비는 [EVA Mac 서버 환경](../../docs/eva_server_setup_mac.md), 결과는 [EVA 서버 실험 기록](../../docs/experiments_eva_2026-11.md)에 있다.

## 파일

| 파일 | 실행 위치 | 역할 |
| --- | --- | --- |
| `eva_server.py` | 서버 | TCP 서버. `eva_raw`·`eva_fcm` 수신, blocks[4]부터 검출, 단계별 시간, 프레임별 CSV 기록, `--selftest` |
| `eva_send_test.py` | 서버·**보드** | 테스트 클라이언트. 보드 송신용 `EvaLink` (`infer`, `infer_fcm`) |
| `eva_split_check.py` | 서버 | 무압축 분할 연결 확인. blocks[4] 입력을 reference / NPU 특징으로 바꿔 최종 검출 비교 |
| `eva_fcm_check.py` | 서버 | 보드 FCM 묶음 확인. HM 복호·복원 대조 → DRNet → 검출을 무압축 경로와 비교 |
| `eva_coco_eval.py` | 서버 | 전체 모델 COCO mAP 기준값. 리사이즈(`keep`/`stretch`), 해상도, 목록(`sorted`/`shuffle` 팀 목록) 선택 |
| `eva_log_summary.py` | 서버 | 서버 CSV 기록의 단계별 중앙값·p95 |

## 빠른 실행 (EVA-01/det 폴더에서)

```bash
# 서버 (최종 8.7만 장 DRNet, MPS)
python eva_server.py --ckpt ~/eva/eva_coco_det.pth --device mps \
  --drnet ~/eva/drnet_full/bundle_drnet_L100_full/drnet_eva_k4.pt \
  --hm-decoder ~/fcm_bundle/hm/bin/TAppDecoderStatic --tag final

# 같은 Mac에서 연결 시험
python eva_send_test.py --stream handoff/payload/stream.bin --meta handoff/payload/metadata.json --repeat 3

# 측정 후 단계별 시간
python eva_log_summary.py ~/eva/server_logs/server_<날짜>_final.csv --skip 3 --mode eva_fcm

# 정확도 기준값 (팀 COCO 500장 목록)
python eva_coco_eval.py --ckpt ~/eva/eva_coco_det.pth --coco ~/eva/coco --order shuffle
```

FENet과 DRNet은 같은 학습의 짝끼리만 쓴다. 2만 장 FENet 비트스트림을 최종 DRNet에 넣으면 상대 L2가 0.345에서 0.679로 나빠졌다.
