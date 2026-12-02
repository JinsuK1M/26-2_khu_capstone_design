#!/bin/bash
#SBATCH --job-name=mapprepF_@TAG@
#SBATCH --partition=batch_ce_ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=/data/jin1625/fctm-training/log/mapprepF_@TAG@_%j.out
#SBATCH --error=/data/jin1625/fctm-training/log/mapprepF_@TAG@_%j.err
export MAMBA_ROOT_PREFIX=/data/jin1625
export PYTHONPATH=/data/jin1625/CompressAI-Vision:/data/jin1625/fctm
cd /data/jin1625/fctm-training
/data/jin1625/envs/fe1_env_new/bin/python eva_map_prep.py --models "@TAG@=@CFG@,@CK@" --qps 20,25 --n 500
