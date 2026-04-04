set -ex
export CUDA_VISIBLE_DEVICES=2
python test.py --dataroot /data0/users/xiazhendong/LQW/preprocessor_cyclegan/crl_artifact --name multi_usdata --model test --model_suffix _B --no_dropout --input_nc 1 --output_nc 1 --results_dir ../preprocessor_cyclegan/crl_restore_2 --num_test 200