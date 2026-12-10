#!/bin/bash
#SBATCH --job-name=xception_avdf
#SBATCH --output=logs/xception_%j.out
#SBATCH --error=logs/xception_%j.err
#SBATCH --time=12:00:00          # adjust: 4h is usually enough for a test run
#SBATCH --partition=V100-32GB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4        # DataLoader workers
#SBATCH --gres=gpu:1             # request 1 GPU — change to gpu:a100:1 etc. if needed
#SBATCH --mem=32G

# ── Adjust these to match your school cluster ─────────────────────────────────
# Common module names (uncomment / edit the ones that apply):
# module load python/3.10
# module load cuda/12.1
# module load pytorch/2.1

# ── Activate your virtual environment ────────────────────────────────────────
# Option A: venv
# source ~/envs/avdf/bin/activate
# Option B: conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate stelar

# ── Project root (where you rsync'd your files) ──────────────────────────────
PROJECT_DIR="$HOME/projet_integrateur_IA"   # <-- change if you put it elsewhere
cd "$PROJECT_DIR" || exit 1

# Install dependencies if first run (comment out after first submit)
# Install from PyPI — uses pre-built wheels, no Rust compiler required
 pip install --quiet avdeepfake1m torch torchvision torchaudio lightning timm

# ── Make log directory ────────────────────────────────────────────────────────
mkdir -p logs ckpt/xception

echo "=== Job info ==="
echo "  Node       : $(hostname)"
echo "  Job ID     : $SLURM_JOB_ID"
echo "  Start      : $(date)"
echo "  GPU(s)     : $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "================"

# ── Run training ──────────────────────────────────────────────────────────────
python train_xception.py \
    --data_root  "$PROJECT_DIR/my_dataset_folder" \
    --ckpt_dir   "$PROJECT_DIR/ckpt/xception_subset5000" \
    --n_train    4000 \
    --n_val      1000 \
    --batch_size 32 \
    --max_epochs 60 \
    --num_workers 0
    --resume "$PROJECT_DIR/ckpt/xception_subset5000/last.ckpt"
echo "=== Done : $(date) ==="
