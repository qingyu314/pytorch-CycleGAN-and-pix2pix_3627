#!/bin/bash
set -ex

# 限制程序只能看到第 6 和第 7 张显卡
export CUDA_VISIBLE_DEVICES=6,7

# 执行训练指令
python train.py \
    --dataroot ./datasets/ultrasound \
    --name ultrasound_cyclegan \
    --model cycle_gan \
    --dataset_mode ultrasound \
    --pool_size 50 \
    --no_dropout \
    --use_wandb