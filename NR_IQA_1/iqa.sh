# python NR_IQA_1/main_iqa.py \
#   --checkpoints_dir ./checkpoints/multi_us_speckle_physical \
#   --test_dir /data0/users/xiazhendong/LQW/preprocessor_cyclegan/multi_class_us_img_speckle \
#   --model_type_A speckle_physical \
#   --eval_mode global_mean \
#   -r ./NR_IQA_1/extreme_speckle_reference.png \
#   --input_nc 1 \
#   --project_name speckle_physical_iqa
set -ex
mkdir -p ~/LQW/my_temp
export TMPDIR=~/LQW/my_temp
export CUDA_VISIBLE_DEVICES=3
python NR_IQA_1/main_iqa.py \
  --checkpoints_dir ./checkpoints/multi_usdata2 \
  --test_dir /data0/users/xiazhendong/BIBM_26/NRiqa/dataset/multi_usdata_test_binary_lq_midq_bad/good \
  --ref_img_path ./NR_IQA_1/extreme_artifact_reference.png \
  --input_nc 1 \
  --project_name 2Types_IQA
