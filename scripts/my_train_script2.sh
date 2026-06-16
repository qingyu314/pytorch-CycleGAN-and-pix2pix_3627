#!/bin/bash

set -ex


# 执行训练指令
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 train.py \
    --dataroot ./datasets/EyeQ \
    --name eyeq_nc3 \
    --model cycle_gan \
    --input_nc 3 \
    --output_nc 3 \
    --dataset_mode ultrasound2 \
    --pool_size 50 \
    --batch_size 6 \
    --no_dropout \
    --use_wandb

    # --continue_train \
    # --epoch_count 121 \