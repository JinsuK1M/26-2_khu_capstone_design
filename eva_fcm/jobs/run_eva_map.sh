#!/bin/bash
#SBATCH --job-name=eva_map
#SBATCH --partition=batch_ce_ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/data/jin1625/eva_det/map_%j.out
#SBATCH --error=/data/jin1625/eva_det/map_%j.err
cd /data/jin1625/eva_det
/data/jin1625/envs/fe1_env_new/bin/python eva_map_run.py
