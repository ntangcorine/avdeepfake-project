#!/bin/bash
#SBATCH --job-name=eval_batfd
#SBATCH --output=logs/eval_batfd_%j.out
#SBATCH --error=logs/eval_batfd_%j.err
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

export PYTHONPATH="$PROJECT_DIR/AV-Deepfake1M-master/examples/batfd:$PYTHONPATH"

python evaluate_batfd_as_paper.py \
  --config AV-Deepfake1M-master/examples/batfd/batfd_subset5000.toml \
  --data_root my_dataset_folder \
  --ckpt ckpt/batfd_subset5000/batfd_subset5000-epoch=39-val_loss=0.109.ckpt \
  --out_dir results/batfd_subset5000_epoch39_paper \
  --subset val \
  --num_workers 4 \
  --gpus 1
