set -ex
mkdir -p ~/LQW/my_temp
export TMPDIR=~/LQW/my_temp
export CUDA_VISIBLE_DEVICES=1

python test.py \
  --dataroot ./datasets/EyeQ \
  --name eyeq_nc1 \
  --model test \
  --model_suffix _B \
  --input_nc 1 \
  --output_nc 1 \
  --no_dropout \
  --num_test 5 