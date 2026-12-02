# EVA-01 k=4 서버 통신 규격 (무압축 1차)

`eva_server.py`가 구현한 형식이다. 연결·메시지 틀은 YOLOX 서버와 같고, 헤더와 payload만 EVA용이다.

## 연결

- TCP, 기본 포트 `9997`, 연결 하나에서 프레임을 계속 주고받는다.
- 한 프레임 = 요청 메시지 2개(헤더, payload) + 응답 메시지 1개.
- 모든 메시지는 `[4바이트 길이, big-endian uint32][내용]`이다. 최대 64MB.

## 요청

```text
[len][JSON 헤더 UTF-8]
[len][특징 바이트]
```

| 키 | 예 | 설명 |
| --- | --- | --- |
| `mode` | `"eva_raw"` | 무압축 특징. FCM을 붙이면 새 mode를 추가한다 |
| `frame_id` | `70` | 결과에 그대로 돌려줌 |
| `split_k` | `4` | 보드가 계산한 블록 수. 서버 설정과 다르면 오류 |
| `dtype` | `"float32"` | `float32` 또는 `float16` (little-endian) |
| `shape` | `[1, 1408, 22, 22]` | NCHW. blocks[3]의 완전한 residual 출력 |
| `input_hw` | `[336, 336]` | 패딩 전 리사이즈 크기 (오른쪽·아래 패딩으로 352 캔버스) |
| `orig_hw` | `[960, 1280]` | 원본 사진 크기. 박스를 이 좌표로 돌려줌. 없으면 `input_hw` |

payload: `shape` 순서(C-order)의 원시 바이트. 길이 = 1408×22×22×4 = 2,725,888바이트 (float16이면 절반).

서버 검사: mode, split_k, dtype, shape, 길이, NaN/Inf. 실패하면 오류 응답을 보내고 연결은 유지한다.

## 응답

```json
{
  "frame_id": 70,
  "dets": [{"box": [x1, y1, x2, y2], "conf": 0.92, "cls": "person"}],
  "server_ms": 4200.0,
  "t": {"parse_ms": 3.0, "backbone_ms": 3900.0, "heads_ms": 290.0, "post_ms": 1.0}
}
```

- `box`: `orig_hw` 좌표, `conf`: 최종 점수, 기본 0.25 이상 (서버 `--conf`로 변경), 기본 NMS.
- `backbone_ms`: blocks[4..39] + 특징 피라미드, `heads_ms`: RPN + Cascade ROI, `post_ms`: 좌표 변환.
- 오류: `{"frame_id": 70, "error": "shape 불일치: ...", "dets": [], "server_ms": 0.0}`

## 시간 측정

YOLOX 실험과 같다. 보드가 왕복 시간 `rtt_ms`를 재고, 응답의 `server_ms`를 빼서 `net_ms`를 구한다.

## 보드 쪽 참고 구현

`eva_send_test.py`의 `EvaLink` 클래스를 그대로 쓰면 된다.

```python
from eva_send_test import EvaLink
link = EvaLink("100.90.83.29", 9997)
resp = link.infer(feat_nchw, frame_id, input_hw=[336, 336], orig_hw=[960, 1280])
```

## FCM 압축 전송 (mode `eva_fcm`)

서버를 `--drnet drnet_eva_k4.pt --hm-decoder <TAppDecoderStatic>`로 켜면 받을 수 있다.

| 키 | 예 | 설명 |
| --- | --- | --- |
| `mode` | `"eva_fcm"` | |
| `frame_id`, `split_k`, `input_hw`, `orig_hw` | | 무압축과 같음 |
| `latent_shape` | `[1, 256, 12, 12]` | FENet 출력 크기 |
| `mean`, `std` | `-0.0687`, `4.0600` | FENet 출력 y의 평균과 표본 표준편차 (metadata.json 값) |
| `qp` | `20` | 기록용 |

payload: HM 비트스트림(`stream.bin`) 그대로. 10비트 4:0:0, 192×192 한 장.

서버 처리: HM 복호 → `/1023` 역양자화 → 12×12 타일 16×16 해제 → mean·std 복원 → DRNet → (1,1408,22,22) → blocks[4]부터 검출.
응답의 `t`에 `hm_decode_ms`, `dequant_ms`, `drnet_ms`가 추가된다.

FENet과 DRNet은 같은 학습의 짝끼리만 쓴다 (현재: L100 2만 장).

```python
link.infer_fcm(stream_bytes, mean, std, frame_id, input_hw=[336, 336], orig_hw=[336, 336], qp=20)
```
