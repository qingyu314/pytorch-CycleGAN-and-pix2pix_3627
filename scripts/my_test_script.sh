set -ex
export CUDA_VISIBLE_DEVICES=4
python test.py --dataroot ./datasets/my_us_datasets --name us_speckle_crop --model cycle_gan --phase test --no_dropout --input_nc 1 --output_nc 1