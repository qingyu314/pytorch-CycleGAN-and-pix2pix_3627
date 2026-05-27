set -ex
export CUDA_VISIBLE_DEVICES=3

python test.py \
  --dataroot /data0/users/xiazhendong/LQW/preprocessor_cyclegan/bibm26_test \
  --name us_bibm \
  --model test \
  --model_suffix _B \
  --input_nc 1 \
  --output_nc 1 \
  --no_dropout \
  --results_dir ../preprocessor_cyclegan/bibm26_test \
  --num_test 5 