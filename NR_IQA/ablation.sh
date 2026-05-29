set -ex
mkdir -p ~/LQW/my_temp
export TMPDIR=~/LQW/my_temp
export CUDA_VISIBLE_DEVICES=2
python NR_IQA/main_iqa.py \
  --checkpoints_dir ./checkpoints/us_bibm2 \
  --test_dir /data0/users/xiazhendong/LQW/preprocessor_cyclegan/multi_usdata_bibm/us_IQA_good \
  --metric_strategy residual \
  --input_nc 1 \
  --project_name ablation_study_iqa \
  --wandb_group Residual_Test \
  --run_name Good_Quality_Residual


