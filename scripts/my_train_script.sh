#!/bin/bash
set -ex

# 限制程序只能看到第 6 和第 7 张显卡
export CUDA_VISIBLE_DEVICES=7

# 执行训练指令
python train.py \
    --dataroot ./datasets/ultrasound_head \
    --name ultrasound_head \
    --model cycle_gan \
    --dataset_mode ultrasound \
    --pool_size 50 \
    --batch_size 4 \
    --no_dropout \
    --use_wandb