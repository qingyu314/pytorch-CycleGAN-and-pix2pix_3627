set -ex

export CUDA_VISIBLE_DEVICES=5
python train.py --dataroot ./datasets/face_deconvolution --name face_deconvolution --model cycle_gan --pool_size 50 --batch_size 2 --no_dropout  --use_wandb
```
