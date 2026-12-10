# AV DeepFake Detection and Localization (`avdeepfake-project`)

Audiovisual deepfake detection and temporal localization coursework project built on `AV-Deepfake1M` / `AV-Deepfake1M++` (BATFD and Xception pipelines), with submission report, evaluation metrics, and SLURM training scripts.

## Status and provenance

- **Status:** Curated with full Desktop submission code, report (`AV DeepFake Detection-report.pdf`), and saved evaluation summaries (`projet_integrateur_IA/results/`). Full training and dataset evaluation require external `AV-Deepfake1M++` access (requested via `ControlNet/AV-Deepfake1M-PlusPlus` on Hugging Face) and a GPU environment.
- **Provenance:** Curated from `C:\Users\ntang\Desktop\Corine NTANG Projet_integrateur 2A\ntang_corine_avdeepfake_code_submission` (intake `a22fe5846443`, with Desktop `.7z`/`.zip` submission archives hashed in `REPORTS/intake-a22fe5846443.json`). The earlier Downloads snapshot (`C:\Users\ntang\Downloads\projet_integrateur_IA`) is preserved separately in `STAGING/intake/51b3a0882744`.
- **Upstream attribution:** `projet_integrateur_IA/AV-Deepfake1M-master/` is derived from [ControlNet/AV-Deepfake1M](https://github.com/ControlNet/AV-Deepfake1M) (retain upstream `LICENSE` and `CITATION.cff`).

## Repository contents

- `AV DeepFake Detection-report.pdf` — Final 2A project report.
- `projet_integrateur_IA/README_SUBMISSION.md` — Original submission runbook (`build_subset_by_direct_download.py`, `create_batfd_sidecars.py`, `evaluate_batfd_as_paper.py`).
- `projet_integrateur_IA/train_xception.py`, `evaluate_xception_metrics.py`, `evaluate_batfd_metrics.py`, `evaluate_batfd_as_paper.py`, `stratified_sample.py`, `build_subset_by_direct_download.py`, `build_train_val_from_upload.py` — Project dataset, training, and evaluation scripts.
- `projet_integrateur_IA/AV-Deepfake1M-master/` — Upstream `avdeepfake1m` package, BATFD / Xception examples, and Rust evaluation sources.
- `projet_integrateur_IA/results/` — Saved Xception and BATFD evaluation plots and JSON summaries (`batfd_subset5000_epoch39_paper/metrics_summary.json` reports `official_score: 0.1337`, `clip_level_diagnostics.roc_auc: 0.7380`; large `predictions.csv` excluded from Git via `.gitignore`).
- `tests/test_avdeepfake_smoke.py` — CPU-only syntax check across all `.py` files plus `avdeepfake1m.utils` and saved metric-summary integrity checks.

## CPU Verification (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest tests\test_avdeepfake_smoke.py -v
```

## Curated repairs & known limitations

- Repaired mixed tab/space indentation (`TabError` at line 109) in the root `projet_integrateur_IA/AV-Deepfake1M-master/loader.py` scratch copy (the packaged module lives at `AV-Deepfake1M-master/python/avdeepfake1m/loader.py`).
- Excluded `AV-Deepfake1M-master/target/` (160 MiB Rust build artifacts), `*_Zone.Identifier` NTFS metadata files, Linux `.venv/`, and 22.5 MiB `predictions.csv` from Git tracking.
- Full model training (`train_xception.py`, `train_batfd.sbatch`) and Rust `_evaluation` extension builds (`maturin`) were not executed in this local CPU environment; no dataset downloads or GPU runs were performed.
- No overarching project license is assigned beyond the upstream `AV-Deepfake1M-master/LICENSE`. Keep repository **PRIVATE**.
