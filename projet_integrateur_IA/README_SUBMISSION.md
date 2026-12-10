# AV DeepFake Detection and Localization — Code Submission

This archive contains the code used for the AV-Deepfake1M / AV-Deepfake1M++ project.

The submitted code includes:
- dataset subset construction from metadata,
- BATFD sidecar JSON generation,
- Xception training/evaluation scripts,
- BATFD training/evaluation scripts,
- SLURM job launch scripts,
- result metrics and report figures.

Large files such as the data used for the training and evaluation are excluded. Access to the data must be requested to the authors of the dataset: https://huggingface.co/datasets/ControlNet/AV-Deepfake1M-PlusPlus

The dataset used in this project was rebuilt from the complete dataset using the provided scripts and the metadata.

Main commands:

Build subset:
python build_subset_by_direct_download.py \
  --data_root my_dataset_folder \
  --repo_id path/to/datarepo \
  --total_size 5000 \
  --real_ratio 0.25 \
  --train_ratio 0.8 \
  --seed 42

Create BATFD sidecar files:
python create_batfd_sidecars.py --data_root my_dataset_folder

Evaluate BATFD:
python evaluate_batfd_as_paper.py \
  --config AV-Deepfake1M-master/examples/batfd/batfd_subset5000.toml \
  --data_root my_dataset_folder \
  --ckpt ckpt/batfd_subset5000/batfd_subset5000-epoch=39-val_loss=0.109.ckpt \
  --out_dir results/batfd_subset5000_epoch39_paper \
  --subset val \
  --num_workers 2 \
  --gpus 1
