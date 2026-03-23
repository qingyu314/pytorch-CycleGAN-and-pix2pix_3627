#!/bin/bash
set -ex

# 限制程序只能看到第 6 和第 7 张显卡
export CUDA_VISIBLE_DEVICES=4

# 执行训练指令
python train.py \
    --dataroot ./datasets/my_us_datasets \
    --name us_speckle_crop \
    --model cycle_gan \
    --dataset_mode ultrasound \
    --pool_size 50 \
    --batch_size 2 \
    --no_dropout \
    --use_wandb