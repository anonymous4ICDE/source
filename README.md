# Beyond Imputation: A Semantic Unification Framework for Data and Its Missingness in Multimodal Healthcare Analytics

This repository contains the code and artifacts accompanying our ICDE submission. It implements a semantic unification framework that learns from both observed multimodal clinical data and their missingness patterns, moving beyond conventional imputation.

## Repository Layout

- `config.yaml`: Central configuration with multiple model families and ablation settings.
- `environment.yml`: Conda environment with exact versions for reproducibility.
- `run.sh`: Ready-to-use command snippets for single- and multi-GPU runs.
- `main.py`: Training and evaluation entrypoint for most models.
- `main_drfuse.py`: Entrypoint for the DrFuse variant.
- `dataset/`: Dataset loading and preprocessing code.
- `model/`: Model implementations (unified fusion model, baselines, and LLM adapters).
- `utils/`: Training utilities and evaluation metrics.
- `data/mimic4/`: Notebooks and processed artifacts (paths only; raw data not included).
- `export/`: Outputs (logs, plots, checkpoints). Auto-created during runs. （The experiment results and logs are also uploaded here）

## Requirements

- Linux/macOS; CUDA-enabled GPUs recommended (tested with multi-GPU setups).
- Conda/Mamba recommended.

Create the environment:

```bash
mamba env create -f environment.yml || conda env create -f environment.yml
conda activate multimodal-missing
```

## Data Preparation (MIMIC-IV)

This project targets MIMIC-IV (v3.1) and MIMIC-IV-Note (v2.2). Due to licensing, we cannot distribute raw data. Please obtain credentialed access from PhysioNet, then follow the data preprocessing notebooks:

- `data/mimic4/0.mimic-iv_washer.ipynb`
- `data/mimic4/1.0ehr_data.ipynb`
- `data/mimic4/1.1note_data.ipynb`
- `data/mimic4/2.process_multimodal_data.ipynb`

Expected processed layout (example):

```
data/mimic4/processed_mimic4_data_hour/
  scalers.pkl
  split_indices.pkl
  ...
```

You can customize the root via `data.data_dir` in `config.yaml`.

## Quick Start

Single GPU example:

```bash
python main.py --mode train_test --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix
```

Multi-GPU (DDP) example:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  torchrun --nproc_per_node=2 --master_port 29500 \
  main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix
```

You can find more variants in `run.sh`.

## Configuration

`config.yaml` defines multiple experiment families. Proposed method: `Newmodel_lami_contrastive_simple_semantic_fix` （$Sigma$-Care）.

Important fields:

- `data`: dataset name, path, batch size, optional missingness simulation settings.
- `model`: architecture name, hidden sizes, dropout, masking, fusion layers, and (optional) MoE/LLM configuration.
- `run`: epochs, optimizer/scheduler, evaluation cadence, metrics, mixed precision, torch.compile options.

LLM/backbone notes:

- If using the LLM-enhanced settings, ensure the local model exists, e.g. `model/medgemma-4b-pt`. Set paths via `model.llm_model_path`. No weights are distributed here.

## Reproducing Paper Results

- Use `--config_name Newmodel_lami_contrastive_simple_semantic_fix`.
- Adjust `data_amount_percentage`, `data_feature_missing_percentage`, and `data_modality_missing_percentage` as needed for the reported scenarios.
- Set `run.seed` for determinism. Metrics and plots are written into `export/<auto-named-experiment>/`.
- Logs: `export/.../training.log` contain AUROC/AUPRC and other summaries per epoch. Best checkpoints are saved automatically and referenced by the chosen `metric_for_best` (default `avg_auroc`).

Example with explicit missingness control:

```bash
python main.py \
  --mode train_test \
  --config config.yaml \
  --config_name Newmodel_lami_contrastive_simple_semantic_fix \
  --data_amount_percentage 1.0 \
  --data_feature_missing_percentage 0.0 \
  --data_modality_missing_percentage 0.3
```

## Artifact Checklist (ICDE)

- Determinism: seeded runs via `run.seed`; dataloaders configured accordingly.
- Environment: exact packages pinned in `environment.yml`.
- Data: users must obtain MIMIC-IV access; we provide processing notebooks and expected directory structure.
- Compute: results obtained on multi-GPU nodes; single-GPU runs are supported with longer training time.

## License

This code is released for non-commercial research purposes. Please consult dataset licenses (e.g., MIMIC-IV) separately.
