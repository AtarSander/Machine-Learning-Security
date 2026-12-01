#!/bin/bash
#SBATCH --job-name=p3-photo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=p3-photo-%j.log
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
#
# P3 photo signals + evaluation, optionally also the text features for the pooled step.
# Run from p3_mia/:
#   bash hpc_run.sh setup      # once, on a login node with internet: Python env + base model
#   sbatch hpc_run.sh          # photo signals (cache/photo_signals.json), then photo evaluation
#   TEXT=1 sbatch hpc_run.sh   # also the team's text features (cache/text_features.json) and the pooled evaluation
# Needs here (not in git): data/known.jsonl, data/test.jsonl, images/, model/. Copy back cache/ and results/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
RUN="uv run --with scikit-learn python"

if [[ "${1:-}" == setup ]]; then
  uv sync
  $RUN -c "import sklearn"  # caches the analysis package for offline compute nodes
  [[ -f data/Qwen3-0.6B-Base/model.safetensors ]] || uv run hf download Qwen/Qwen3-0.6B-Base \
    --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --local-dir data/Qwen3-0.6B-Base
  exit
fi

for f in data/known.jsonl data/test.jsonl images model/llm model/vision model/connector.pt \
         data/Qwen3-0.6B-Base/model.safetensors; do
  [[ -e $f ]] || { echo "missing $f: copy the task data here and run 'bash hpc_run.sh setup'"; exit 1; }
done
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
mkdir -p cache results
nvidia-smi --query-gpu=name,memory.total --format=csv

$RUN photo_signals.py
$RUN photo_eval.py | tee results/photo_eval.txt
if [[ "${TEXT:-0}" == 1 ]]; then
  $RUN text_cache.py
  $RUN pooled_eval.py | tee results/pooled_eval.txt
fi
