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
export CUDA_VISIBLE_DEVICES=1
python NR_IQA/main_iqa.py \
  --checkpoints_dir ./checkpoints/eyeq_nc1 \
  --test_dir /data0/users/xiazhendong/LQW/pytorch-CycleGAN-and-pix2pix/datasets/EyeQ/testB \
  --input_nc 1 \
  --project_name eyeq_iqa_nc1 \
  --wandb_group test \
  --run_name bad

  # --ref_dir_res ./NR_IQA/hq_ref \
  # --ref_dir_deg ./NR_IQA/lq_ref \