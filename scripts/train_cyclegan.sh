set -ex

export CUDA_VISIBLE_DEVICES=2
python train.py --dataroot ./datasets/koniq --name koniq_speckle --model cycle_gan --pool_size 50 --batch_size 4 --no_dropout  --use_wandb
```
