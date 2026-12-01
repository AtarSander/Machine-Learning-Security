"""Cache the team's text features for all known + test texts in cache/text_features.json.

Uses the submission's own extraction (run.extract_features with config.yaml) unchanged, so the
features are computed exactly as for the submission. Override settings like Hydra: device=mps
"""

import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from run import extract_features

CACHE = Path("cache/text_features.json")

if __name__ == "__main__":
    cfg = OmegaConf.merge(OmegaConf.load("config.yaml"), OmegaConf.from_cli())
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # as in run.py
    rows = [json.loads(line) for split in ["known", "test"] for line in open(f"data/{split}.jsonl")]
    texts = [r for r in rows if r["kind"] == "text"]
    features = extract_features(texts, cfg)
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(features, allow_nan=False))
    print(f"cached text features for {len(features)} texts")
