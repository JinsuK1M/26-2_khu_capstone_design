#!/bin/bash
#SBATCH --job-name=evai_@TAG@
#SBATCH --partition=batch_ce_ugrad
#SBATCH --nodelist=moana-u1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=@HOURS@:00:00
#SBATCH --output=/data/jin1625/fctm-training/log/evai_@TAG@_%j.out
#SBATCH --error=/data/jin1625/fctm-training/log/evai_@TAG@_%j.err
export MAMBA_ROOT_PREFIX=/data/jin1625
export PATH=/data/jin1625/micromamba-bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_DETERMINISTIC=0
export PYTHONPATH=/data/jin1625/CompressAI-Vision:/data/jin1625/fctm:$PYTHONPATH
export EPOCH_MAX_ITEMS=@ITEMS@
export EVA_VAL_MAX=100
cd /data/jin1625/fctm-training
eval "$(/data/jin1625/micromamba-bin/micromamba shell hook -s bash)"
micromamba activate fe1_env_new
SAVE=save/eva_img_@TAG@
LATEST=$(ls -t $SAVE/epoch*_checkpoint.pth 2>/dev/null | head -1)
if [ -z "$LATEST" ]; then echo "처음부터 학습"; CK=""; else echo "이어서 학습: $LATEST"; CK="--checkpoint $LATEST"; fi
python train_first_stage_img.py -t eva_k4 --setting single_layer -c configs_eva_img_@TAG@ \
  --lmdb_path data/fcm_traindata_fe1 --dataset openImage --batch_size 1 --no_full_save \
  -savedir $SAVE -logdir logs/eva_img_@TAG@ $CK
