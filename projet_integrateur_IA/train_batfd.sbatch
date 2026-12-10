#!/bin/bash
#SBATCH --job-name=batfd_avdf
#SBATCH --output=logs/batfd_%j.out
#SBATCH --error=logs/batfd_%j.err
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=V100-32GB
#SBATCH --mem=32G

# ── Répertoire projet ──────────────────────────────────────────────────────────
PROJECT_DIR="$HOME/projet_integrateur_IA"
BATFD_DIR="$PROJECT_DIR/AV-Deepfake1M-master/examples/batfd"
cd "$PROJECT_DIR" || exit 1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate stelar
# ── Dépendances ────────────────────────────────────────────────────────────────
pip install --quiet avdeepfake1m lightning timm toml 2>/dev/null

# ── PYTHONPATH ─────────────────────────────────────────────────────────────────
export PYTHONPATH="$PROJECT_DIR/AV-Deepfake1M-master/examples:$PYTHONPATH"

mkdir -p logs ckpt/batfd

echo "=== Job info ==="
echo "  Node       : $(hostname)"
echo "  Job ID     : $SLURM_JOB_ID"
echo "  Start      : $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "Python : $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA ok: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "================"

# ── Lancer BA-TFD ──────────────────────────────────────────────────────────────
python "$BATFD_DIR/train.py" \
    --config      "$BATFD_DIR/batfd_subset5000.toml" \
    --data_root   "$PROJECT_DIR/my_dataset_folder" \
    --batch_size  16 \
    --num_workers 4 \
    --gpus        1 \
    --precision   16 \
    --num_train   4000 \
    --num_val     1000 \
    --max_epochs  40 \
    --resume      "$PROJECT_DIR/ckpt/batfd_subset5000/batfd_subset5000-epoch=19-val_loss=0.120.ckpt"
echo "=== Done : $(date) ==="
