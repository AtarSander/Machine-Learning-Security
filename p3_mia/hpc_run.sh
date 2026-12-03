#!/bin/bash
#SBATCH --job-name=p3-reference
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=p3-reference-%j.log
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
#
# Watson et al. 2022 difficulty calibration for photos: train the reference connector, score all photos, evaluate on known.
# Run from p3_mia/:
#   bash hpc_run.sh setup   # once, on a login node with internet: Python env, base model, COCO (19 GB download, 40 GB peak)
#   sbatch hpc_run.sh       # the whole experiment on one GPU
# Copy here first (not in git): data/known.jsonl, data/test.jsonl, images/, model/llm/, model/vision/, model/connector.pt.
# Copy back: results/ (connector weights, loss log, tables) and cache/photo_ref.json.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
RUN="uv run --with scikit-learn python"
COCO=data/coco

if [[ "${1:-}" == setup ]]; then
  uv sync
  $RUN -c "import sklearn"  # caches the analysis package for offline compute nodes
  [[ -f data/Qwen3-0.6B-Base/model.safetensors ]] || uv run hf download Qwen/Qwen3-0.6B-Base \
    --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --local-dir data/Qwen3-0.6B-Base
  if [[ ! -d $COCO/train2017 || -f $COCO/train2017.zip ]]; then  # the zips are removed once everything is unpacked
    wget -nv -c -P $COCO http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
      http://images.cocodataset.org/zips/train2017.zip  # -c resumes when setup is rerun
    unzip -qo $COCO/annotations_trainval2017.zip annotations/captions_train2017.json -d $COCO
    unzip -qo $COCO/train2017.zip -d $COCO
    rm $COCO/annotations_trainval2017.zip $COCO/train2017.zip
  fi
  echo "COCO images: $(find $COCO/train2017 -name '*.jpg' | wc -l) (expected 118287)"
  exit
fi

for f in data/known.jsonl data/test.jsonl images model/llm model/vision model/connector.pt \
         data/Qwen3-0.6B-Base/model.safetensors $COCO/annotations/captions_train2017.json $COCO/train2017; do
  [[ -e $f ]] || { echo "missing $f: copy the task data here and run 'bash hpc_run.sh setup'"; exit 1; }
done
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p cache results
nvidia-smi --query-gpu=name,memory.total --format=csv

$RUN train_reference.py --coco $COCO --out results/reference.pt | tee results/train_reference.txt
$RUN photo_signals.py cache/photo_ref.json --reference results/reference.pt
$RUN photo_eval.py | tee results/photo_eval.txt
