#!/bin/bash
#SBATCH --job-name=eval_xception
#SBATCH --output=logs/eval_xception_%j.out
#SBATCH --error=logs/eval_xception_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=V100-32GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G

PROJECT_DIR="$HOME/projet_integrateur_IA"
cd "$PROJECT_DIR" || exit 1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate stelar

export PYTHONPATH="$PROJECT_DIR/AV-Deepfake1M-master/examples/xception:$PYTHONPATH"

python evaluate_xception_metrics.py \
  --data_root my_dataset_folder \
  --ckpt "ckpt/xception_subset5000/last.ckpt" \
  --out_dir results/xception_subset5000_maxscore \
  --batch_size 16 \
  --num_workers 4 
