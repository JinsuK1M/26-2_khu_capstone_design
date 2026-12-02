"""서버 프레임 기록 CSV(eva_server.py --log-dir)에서 단계별 중앙값·p95를 계산한다.

예:  python eva_log_summary.py ~/eva/server_logs/server_20261130_101500_final.csv
     python eva_log_summary.py 파일.csv --skip 3      # 앞 3프레임(워밍업) 제외
"""
import argparse
import csv

import numpy as np

COLS = [("payload_bytes", "payload (바이트)"), ("server_ms", "서버 전체"), ("hm_decode_ms", "HM 복호"),
        ("dequant_ms", "역양자화·통계 복원"), ("drnet_ms", "DRNet"), ("backbone_ms", "blocks[4..39]+FPN"),
        ("heads_ms", "RPN+Cascade 헤드"), ("post_ms", "좌표 변환"), ("n_dets", "검출 개수")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--skip", type=int, default=0, help="앞에서 버릴 프레임 수")
    ap.add_argument("--mode", default=None, help="eva_fcm 또는 eva_raw만 보기")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, newline="")))
    if args.mode:
        rows = [r for r in rows if r["mode"] == args.mode]
    rows = rows[args.skip:]
    if not rows:
        raise SystemExit("기록된 프레임이 없습니다")
    modes = sorted({r["mode"] for r in rows})
    print(f"프레임 {len(rows)}개 (mode: {', '.join(modes)}, 앞 {args.skip}개 제외)\n")
    print(f"| 단계 | 중앙값 | p95 | 평균 |\n| --- | --- | --- | --- |")
    for key, label in COLS:
        v = np.array([float(r[key]) for r in rows if r.get(key) not in (None, "")])
        if v.size:
            print(f"| {label} | {np.median(v):.1f} | {np.percentile(v, 95):.1f} | {v.mean():.1f} |")


if __name__ == "__main__":
    main()
