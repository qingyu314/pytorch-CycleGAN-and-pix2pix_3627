set -ex
export CUDA_VISIBLE_DEVICES=0
python test.py     --dataroot ./datasets/multi_usdata --name multi_usdata --model cycle_gan --phase test --no_dropout --input_nc 1 --output_nc 1