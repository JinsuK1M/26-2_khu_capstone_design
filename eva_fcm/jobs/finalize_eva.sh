#!/bin/bash
cd /data/jin1625/fctm-training
if [ ! -f save/eva_img_L100full/eva_k4_enc.pth ]; then echo "※ 본 학습이 아직 안 끝났습니다 (save/eva_img_L100full/eva_k4_enc.pth 없음). 끝난 뒤 다시 실행하세요."; exit 1; fi
OUT=/data/jin1625/eva_k4/bundle_fenet_L100_full
PYTHONPATH=/data/jin1625/CompressAI-Vision:/data/jin1625/fctm /data/jin1625/envs/fe1_env_new/bin/python export_fenet_onnx.py \
  --cfg_dir configs_eva_img_L100full --ckpt_dir save/eva_img_L100full --out $OUT 2>&1 | grep -v -E "WARNING|^\*\*|Warning"
if [ ! -f $OUT/fenet_eva_k4.onnx ]; then echo "※ ONNX 만들기 실패. 위 에러를 확인하세요."; exit 1; fi
python - << PYEOF
import json
p = "$OUT/spec.json"; s = json.load(open(p)); s["weights"]["note"] = "8.7만 장 본 학습(L100, 22 에폭 최종), M=256 P=512 블록 2개"
json.dump(s, open(p, "w"), ensure_ascii=False, indent=2); print("spec.json 설명 갱신")
PYEOF
cp /data/jin1625/eva_k4/bundle_fenet_L100_20k/verify_onnx.py $OUT/
PYB=/data/opt/anaconda3/bin/python; [ -x "$PYB" ] || PYB=python
$PYB $OUT/verify_onnx.py --bundle $OUT 2>&1 | grep -v -i warn
cp save/eva_img_L100full/eva_k4_dec.pth save/eva_img_L100full/eva_k4_enc.pth $OUT/
cp /data/jin1625/eva_k4/coco500_ids.txt $OUT/ 2>/dev/null
tar czf ${OUT}.tar.gz -C /data/jin1625/eva_k4 $(basename $OUT); ls -lh ${OUT}.tar.gz; sha256sum ${OUT}.tar.gz
sed "s#@TAG@#L100full#g; s#@CFG@#configs_eva_img_L100full#g; s#@CK@#/data/jin1625/fctm-training/save/eva_img_L100full#g" run_eva_mapprep_final_tpl.sh > run_eva_mapprep_L100full.sh
J1=$(sbatch --parsable run_eva_mapprep_L100full.sh)
cd /data/jin1625/eva_det && sed 's/eva_map_run.py/eva_map_run.py --no_native/' run_eva_map.sh > run_eva_map_nonative.sh
J2=$(sbatch --parsable --dependency=afterok:$J1 run_eva_map_nonative.sh)
echo "제출 완료: 준비 $J1 → mAP $J2"
echo "약 1시간 뒤 결과: grep 'KiB | mAP' /data/jin1625/eva_det/map_$J2.out"
