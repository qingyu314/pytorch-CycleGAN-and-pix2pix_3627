#!/bin/bash
set -ex

# 限制程序只能看到第 6 和第 7 张显卡
export CUDA_VISIBLE_DEVICES=0

# 执行训练指令
python train.py \
    --dataroot ./datasets/multi_usdata2 \
    --name multi_usdata2 \
    --model cycle_gan \
    --input_nc 1 \
    --output_nc 1 \
    --dataset_mode ultrasound2 \
    --pool_size 50 \
    --batch_size 2 \
    --no_dropout \
    --continue_train \
    --epoch_count 121 \
    --use_wandb