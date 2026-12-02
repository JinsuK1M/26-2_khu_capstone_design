# EVA-01 FCM (edge-server split)

EVA-01 ViTDet(block 3 분할) feature를 FCM으로 압축해 전송하고 서버에서 탐지를 이어가는 코드.

## 전제
- MPEG FCTM v12.0 (fctm-training) 코드 기반. 해당 레포는 MPEG 내부 자료라 여기에 포함하지 않음.
  (원 코드 수정 내역은 별도 공유)
- 환경: py3.8, torch 2.0.0, detectron2 0.6, HM-18.0
- 경로(`/data/jin1625/...`)는 각자 환경에 맞게 수정

## 구성
- codec/    : 양자화/타일링/HM 인코딩·디코딩
- training/ : 학습 설정 생성·실행 스크립트
- configs/  : λ별 학습 설정 (L100, L100full, L300, L1000)
- export/   : FENet/DRNet ONNX 변환, 검증, golden 생성
- eval/     : FCM 평가, 탐지/mAP 준비
- eva_front/: EVA 앞단(block 0-3) 추출 (EVA/detectron2 기반)
- eva_det/  : 서버 탐지 평가
- jobs/     : Slurm 실행 스크립트

## 순서
학습 → export → 평가 (가중치·데이터는 레포에 없음)
