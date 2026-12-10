# Audiovisual DeepFake Detection & Temporal Localization

End-to-end deepfake detection and segment-level temporal localization project built on **AV-Deepfake1M / AV-Deepfake1M++**, comparing frame-level visual classification (**Xception**) against multimodal audiovisual boundary detection (**BATFD**).

## Project Highlights

- **Balanced Subset Pipeline**: Stratified sampling (`stratified_sample.py`), direct metadata-filtered dataset construction (`build_subset_by_direct_download.py`), and BATFD sidecar generation (`create_batfd_sidecars.py`).
- **Models & Training**:
  - **Xception** (`train_xception.py`): Frame-level CNN baseline trained via PyTorch Lightning + `timm`.
  - **BATFD** (`AV-Deepfake1M-master/examples/batfd/`): Multimodal 3D-CNN video + spectrogram audio encoder with boundary matching and contrastive alignment.
- **Evaluation & Analysis**: Reproducible metric pipelines (`evaluate_xception_metrics.py`, `evaluate_batfd_metrics.py`, `evaluate_batfd_as_paper.py`) generating ROC/PR curves, confusion matrices, and proposal AP/AR summaries in `projet_integrateur_IA/results/`.
- **Technical Report**: Full methodology, experimental setup, and results documented in [AV DeepFake Detection-report.pdf](AV%20DeepFake%20Detection-report.pdf).

## Repository Layout

- `AV DeepFake Detection-report.pdf` — Final engineering project report.
- `projet_integrateur_IA/` — Subset builders, SLURM scripts (`.sbatch`), training/evaluation pipelines, guided walkthrough (`mynotebook.ipynb`), and saved result summaries (`results/`).
- `projet_integrateur_IA/AV-Deepfake1M-master/` — Upstream `avdeepfake1m` package and BATFD/Xception model implementations (derived from [ControlNet/AV-Deepfake1M](https://github.com/ControlNet/AV-Deepfake1M)).
- `tests/` & `run_cpu_checks.py` — CPU-only verification suite covering Python AST syntax integrity, stratified sampling CLI (`plan`), and saved evaluation summary consistency.

## CPU Verification

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -I -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B run_cpu_checks.py --output outputs/cpu-check
```

- `4/4` tests pass (`tests/test_avdeepfake_smoke.py` + `tests/test_cli_plan.py`): validates all Python modules, exercises `stratified_sample.py plan` on synthetic metadata with `-X utf8`, and checks consistency of saved `results/xception_subset5000_maxscore/metrics_summary.json` and `results/batfd_subset5000_epoch39_paper/metrics_summary.json` (`official_score: 0.1337`, `clip_level_diagnostics.roc_auc: 0.7380`).

## Requirements & Scope Notes

- These CPU checks verify source syntax, CLI planning, and saved evaluation summaries; they do not run full dataset training, model inference, or Rust `_evaluation` extension builds (`maturin`).
- Full training and evaluation require access to `ControlNet/AV-Deepfake1M-PlusPlus` (gated dataset on Hugging Face) and GPU compute (`numpy<2`, `pandas~=2.0` per `AV-Deepfake1M-master/pyproject.toml`). Raw video media, checkpoints, and large `predictions.csv` files are excluded from Git.
- Upstream `AV-Deepfake1M-master/` components remain attributed under `projet_integrateur_IA/AV-Deepfake1M-master/LICENSE` and `CITATION.cff`.
