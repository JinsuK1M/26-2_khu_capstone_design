# EVA Mac 서버 환경

MacBook Pro M3 Pro, YOLOX 서버와 분리한 전용 가상환경(Python 3.12)에서 확인했다.

## 1. 폴더

```text
~/eva/EVA/                 baaivision/EVA 공식 저장소, 커밋 5623d08 (EVA-01/det = detectron2 포크)
~/eva/venv/                전용 가상환경
~/eva/eva_coco_det.pth     공식 EVA-01 COCO 검출 체크포인트 (약 4.3GB)
~/eva/drnet_full/          FCM 팀 최종(8.7만 장) DRNet 번들 (drnet_eva_k4.pt)
~/eva/drnet/               FCM 팀 2만 장 DRNet 번들 (이전 확인용)
~/eva/coco -> ~/datasets/coco   annotations/, val2017/ 링크
~/fcm_bundle/hm/bin/TAppDecoderStatic   YOLOX 때 빌드한 HM-18.0 디코더 (그대로 사용)
~/eva/server_logs/         eva_server.py 프레임별 CSV
```

서버 코드(`server/eva/*.py`)는 `~/eva/`에 두고, `~/eva/EVA/EVA-01/det` 폴더에서 실행한다 (config 상대 경로 기준).

## 2. 설치

```bash
xcode-select --install          # 없을 때만
mkdir -p ~/eva && cd ~/eva
git clone https://github.com/baaivision/EVA.git
cd EVA && git checkout 5623d08bb08a8268c7bc18e1d9b8b4bd651fe4d9
python3 -m venv ~/eva/venv && source ~/eva/venv/bin/activate
pip install torch torchvision
pip install timm fairscale fvcore pycocotools opencv-python scipy shapely "setuptools<81"
cd EVA-01/det
CC=clang CXX=clang++ pip install --no-build-isolation -e .
curl -L -o ~/eva/eva_coco_det.pth https://huggingface.co/BAAI/EVA/resolve/main/eva_coco_det.pth
```

| 설치 중 오류 | 원인 · 조치 |
| --- | --- |
| `No module named 'pkg_resources'` | 최신 setuptools에서 빠짐 → `setuptools<81` |
| `No module named 'scipy'` | EVA detectron2 backbone이 사용 → `scipy` 설치 |
| `Image.LINEAR`, `wandb`, `mmcv` 관련 | 2022년 코드와 최신 패키지 차이. 서버 스크립트가 별칭·빈 모듈로 처리 (추론 결과 영향 없음) |

체크포인트 SHA256은 보드 contract.json의 `2cbbd462…0650`과 같고, 스크립트가 strict 로딩으로 키·형상을 확인한다.

## 3. 설정

- config: `projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py` (체크포인트 그대로)
- 바꾼 값: `square_pad = 352` (336 입력, 32 배수), `use_act_checkpoint = False`, `drop_path_rate = 0`, `use_soft_nms = False`
- 서버 응답은 박스만 사용해 mask head를 끈다 (박스·점수는 동일).
- MPS 실행 시 `PYTORCH_ENABLE_MPS_FALLBACK=1`을 스크립트가 설정한다. 시간 측정 전후 `torch.mps.synchronize()`.

## 4. 운영

- 서버는 노트북에서 동작하므로 측정 중 충전기 연결, 덮개 열기, `caffeinate -d`.
- Tailscale 주소 100.90.83.29, 포트 9997, `0.0.0.0` 바인딩.
- FENet·DRNet을 바꿀 때는 보드와 같은 시각에 교체한다.
