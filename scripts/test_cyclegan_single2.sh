set -ex
export CUDA_VISIBLE_DEVICES=2

python test.py \
  --dataroot /data0/users/xiazhendong/LQW/pytorch-CycleGAN-and-pix2pix/datasets/horse2zebra/testB \
  --name horse2zebra \
  --model test \
  --model_suffix _A \
  --no_dropout 