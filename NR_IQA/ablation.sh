set -ex
mkdir -p ~/LQW/my_temp
export TMPDIR=~/LQW/my_temp
export CUDA_VISIBLE_DEVICES=2

python NR_IQA/main_iqa.py \
  --checkpoints_dir ./checkpoints/bibm3type \
  --test_dir /data0/users/xiazhendong/LQW/preprocessor_cyclegan/FetalVQA_process/unpaired_random_artifact_testset/$2 \
  --metric_strategy $1 \
  --input_nc 1 \
  --project_name ablation_study_iqa \
  --wandb_group $1_test \
  --run_name $2_quality_$1

  # bash NR_IQA/ablation.sh global_mean good
  # Artifact_flat 或 Origin_no_doppler_flat