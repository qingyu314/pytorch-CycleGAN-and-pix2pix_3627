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
export CUDA_VISIBLE_DEVICES=2
python NR_IQA/main_iqa.py \
  --checkpoints_dir ./checkpoints/multi_usdata2 \
  --test_dir /data0/users/xiazhendong/LQW/preprocessor_cyclegan/multi_usdata_bibm/us_IQA_good \
  --input_nc 1 \
  --project_name IQA_3type_testA_all

  # --ref_dir_res ./NR_IQA/hq_ref \
  # --ref_dir_deg ./NR_IQA/lq_ref \