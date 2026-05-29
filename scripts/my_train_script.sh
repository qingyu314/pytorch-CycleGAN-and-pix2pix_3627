#!/bin/bash

set -ex

export CUDA_VISIBLE_DEVICES=2

# 执行训练指令
python train.py \
    --dataroot ./datasets/EyeQ \
    --name eyeq \
    --model cycle_gan \
    --input_nc 3 \
    --output_nc 3 \
    --dataset_mode ultrasound2 \
    --pool_size 50 \
    --batch_size 8 \
    --no_dropout \
    --continue_train \
    --epoch_count 131 \
    --use_wandb

