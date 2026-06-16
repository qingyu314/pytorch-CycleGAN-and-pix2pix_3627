#!/bin/bash

set -ex

export CUDA_VISIBLE_DEVICES=2

# 执行训练指令
python train.py \
    --dataroot ./datasets/us_bibm_3type \
    --name bibm3type \
    --model cycle_gan \
    --input_nc 1 \
    --output_nc 1 \
    --dataset_mode ultrasound2 \
    --pool_size 50 \
    --batch_size 8 \
    --no_dropout \
    --use_wandb

    # --continue_train \
    # --epoch_count 131 \