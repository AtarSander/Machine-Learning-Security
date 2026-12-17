"""Generate scores in template order from model inputs or cached measurements."""

import csv
import json
from pathlib import Path
from typing import Dict, List
import hydra
import numpy as np
from omegaconf import DictConfig
from threadpoolctl import threadpool_limits

from scoring import score_records

HERE = Path(__file__).resolve().parent


def read_rows(path: Path) -> List[Dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def template_rows(meta: List[Dict], template: Path) -> List[Dict]:
    with template.open(newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    by_id = {r["id"]: r for r in meta}
    if len(set(ids)) != len(ids) or len(by_id) != len(meta) or set(ids) != by_id.keys():
        raise ValueError("Template IDs and input record IDs must match uniquely")
    return [by_id[i] for i in ids]


def cached_signals(files: DictConfig, rows: List[Dict]) -> Dict:
    signals = {}
    for key, path in files.items():
        required = {
            r["id"]
            for r in rows
            if (key == "text" and r["kind"] == "text")
            or (key == "photos" and r["kind"] == "photo")
            or (key == "views" and r["source_type"] == "photographer")
            or (key == "forum" and r["source_type"] == "forum post")
        }
        with Path(path).open() as f:
            data = [v for v in json.load(f) if v["id"] in required]
        indexed = {v["id"]: v for v in data}
        if len(data) != len(indexed) or required != indexed.keys():
            raise ValueError(f"Missing or duplicate {key} measurements")
        signals[key] = indexed
    return signals


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    data = Path(cfg.data_dir)
    test = read_rows(data / "test.jsonl")
    rows = template_rows(test, data / "sample_submission.csv")
    if cfg.cached:
        signals = cached_signals(cfg.cache, rows)
    else:
        from extract import extract_signals

        signals = extract_signals(cfg, test, read_rows(data / "known.jsonl"))
    fitted = json.loads((HERE / "calibration.json").read_text())
    with np.load(HERE / "forum_background.npz") as background, threadpool_limits(
        limits=1
    ):
        scores = score_records(
            rows, signals, fitted, {k: background[k] for k in background.files}
        )
    out = Path(cfg.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("id", "score"))
        writer.writerows((r["id"], str(float(s))) for r, s in zip(rows, scores))
    print(f"Wrote {len(rows)} scores to {out}")


if __name__ == "__main__":
    main()
