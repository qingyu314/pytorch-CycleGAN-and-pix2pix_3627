#!/bin/bash
set -ex

# 限制程序只能看到第 6 和第 7 张显卡
export CUDA_VISIBLE_DEVICES=0

# 执行训练指令
python train.py \
    --dataroot ./datasets/multi_us_speckle \
    --name multi_us_speckle_physical \
    --model cycle_gan \
    --dataset_mode ultrasound \
    --pool_size 50 \
    --batch_size 4 \
    --no_dropout \
    --use_wandb