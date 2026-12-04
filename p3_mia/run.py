"""Run the frozen text/photo membership solution without experiment infrastructure."""

import csv
import gc
import json
from pathlib import Path
from typing import Dict, List

import hydra
import torch
from omegaconf import DictConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import calibrated
from features import photo_features, text_features, join_text
from model.openbumas import BUMASMini, text_example


def extract_features(rows: List[Dict], cfg: DictConfig) -> List[Dict]:
    model = (
        BUMASMini.load(cfg.model_dir, dtype=torch.float32)
        .eval()
        .requires_grad_(False)
        .to(cfg.device)
    )
    model.llm.set_attn_implementation("eager")
    photo_rows = [r for r in rows if r["kind"] == "photo"]
    photos = photo_features(model, photo_rows, cfg)
    texts = [r for r in rows if r["kind"] == "text"]
    base_tok = AutoTokenizer.from_pretrained(
        cfg.base_dir, local_files_only=True, trust_remote_code=False
    )
    if model.tok.get_vocab() != base_tok.get_vocab():
        raise ValueError("Target and reference tokenizers must match")
    tokens = [
        text_example(model.tok, r["text"], max_len=cfg.text_max_len)[0] for r in texts
    ]
    target = text_features(model.llm, tokens, cfg, target=True)
    vision, connector, tok = model.vision, model.connector, model.tok
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base = (
        AutoModelForCausalLM.from_pretrained(
            cfg.base_dir,
            dtype=torch.float32,
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation="eager",
        )
        .to(cfg.device)
        .eval()
        .requires_grad_(False)
    )
    reference = text_features(base, tokens, cfg, target=False)
    if photos:  # R = the target's vision encoder + the connector from train_reference.py + the base LLM
        connector.load_state_dict(torch.load(cfg.reference_path, map_location=cfg.device))
        r = BUMASMini(base, vision, connector, tok)
        for photo, ref in zip(photos, photo_features(r, photo_rows, cfg)):
            photo["reference_nll"] = ref["nll"]
    return join_text(texts, target, reference) + photos


def write_submission(
    predictions: List[Dict], template_path: Path, output: Path
) -> None:
    with template_path.open(newline="") as stream:
        ids = [r["id"] for r in csv.DictReader(stream)]
    by_id = {r["id"]: r["score"] for r in predictions}
    if (
        len(ids) != len(set(ids))
        or len(by_id) != len(predictions)
        or set(ids) != set(by_id)
    ):
        raise ValueError("Prediction IDs must match the submission template exactly")
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "score"])
        writer.writeheader()
        writer.writerows(dict(id=i, score=by_id[i]) for i in ids)


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = [
        json.loads(line)
        for line in Path(cfg.input_path).read_text().splitlines()
        if line.strip()
    ]
    features = extract_features(rows, cfg)
    (output / "features.json").write_text(json.dumps(features, allow_nan=False))
    bundle = json.loads(Path(cfg.calibrator_path).read_text())
    predictions = calibrated(features, bundle)
    write_submission(predictions, Path(cfg.template_path), output / "scores.csv")
    print(f"Wrote {len(predictions)} scores to {output / 'scores.csv'}")


if __name__ == "__main__":
    main()
