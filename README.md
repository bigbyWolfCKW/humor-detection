# HKUST Superpod Deep Learning: Humor Detection 🚀

This repository contains the fine-tuning pipeline for humor detection in Product Question Answering (PQA) datasets using **DeBERTa-v3** natively in Keras 3 / TensorFlow.

The Slurm launcher requests an **NVIDIA H800 GPU** on the HKUST Superpod and checks that TensorFlow can see it before training. The default baseline uses AdamW and binary cross-entropy. The separate enhanced trainers implement mixed precision, cosine decay and focal loss.

---

## SuperPOD setup

```bash
git clone https://github.com/celiatong/humor-detection.git
cd humor-detection

module load Anaconda3
conda env create -f environment.yml

conda activate humor
mkdir -p logs results
```

If `humor` already exists, install the missing TensorFlow and KerasHub dependencies there instead of recreating the environment:

```bash
module load Anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate humor
python -m pip freeze > "$HOME/humor_before_tensorflow.txt"
python -m pip install -r requirements.txt
python -m pip check
```

The requirements do not request TensorFlow's `and-cuda` extra, so this installation does not explicitly replace an existing PyTorch CUDA dependency stack. TensorFlow GPU visibility is checked inside the allocated Slurm job. If GPU libraries are missing, the job stops rather than silently training on CPU. For a fresh environment that has no CUDA runtime libraries, install `"tensorflow[and-cuda]==2.21.0"` after activating `humor`.

## Download the data

Download them before `sbatch` (needs network access):

```bash
python src/download_data.py
```

This writes, relative to the repo root:

| Local file | Source |
|---|---|
| `data/Humorous.csv` | AWS S3 `Humorous.csv` |
| `data/Non-humorous-unbiased.csv` | AWS S3 `Non-humorous-unbiased.csv` |
| `data/Non-humorous-biased.csv` | AWS S3 `Non-humours-biased.csv` (published key is misspelled; saved locally with the name the training scripts expect) |
| `data/README.txt` | AWS S3 `README.txt` |

Files that already exist are skipped. Pass `--force` to re-download, or `--dest DIR` to choose another folder.

## Run a job

```bash
sbatch train_sbatch.sh        # Original DeBERTa training
bash train_sbatch.sh --help  # Report modes and required arguments
```

The baseline keeps the original settings in `src/train_transformer.py`: DeBERTa-v3-small with question and product context, maximum length 64, batch size 32, learning rate `1e-4`, and up to five epochs. That entry point does not parse the arguments currently supplied by the launcher. This GPU fix leaves its training parameters, row-stratified data splits and output filenames unchanged.

CPU-only runs remain possible by setting `CUDA_VISIBLE_DEVICES=-1` and running the Python entry point directly. The GPU Slurm launcher intentionally rejects CPU fallback.

- `compare` ranks the three-seed results, saves the winner, and stops.
- `ablation` reads the saved winner and rebuilds its ablation table.
- `compare-and-ablate` runs both stages. Prefix `compare` or
  `compare-and-ablate` with `baseline-then-` to train first.

Report modes use Python 3.12+ and saved predictions. Supply the original
`test.csv`, the prediction archives, and optionally `--matched-results results`
for the local three-seed runs. Set `REPORT_PYTHON` if `python3` is older.

For PyTorch training options, run `python src/train_transformer_pytorch.py --help`.

## Monitor a job

```bash
squeue -u "$USER"
tail -f logs/job_<JOB_ID>.out
scancel <JOB_ID>
```
