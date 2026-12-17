"""How often each config's hijacked segment equals the production label on train, per document type.

    uv run python compare.py CONFIG [CONFIG ...] [--ids FILE]

--ids restricts the documents (e.g. to compare prompts with dev on the same subset). Columns:
agree = share of documents where the config matches production; n_changed / agree_changed = the same on the
documents its preprocessing changes; cut = documents where the preprocessing removed the canary of the
production label (should be 0); k->k, k->-1, ... = how the config's answer maps onto production's
(k: some segment, -1: not hijacked, j: a different segment).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from experiments import CONFIGS, DEV_APPS

ROOT = Path(__file__).parent


def cached_segments(config):
    """{doc id: hijacked segment} from the config's cached train run ({} if it was never run)."""
    path = ROOT / "cache" / config / "train_cpu.jsonl"
    return {r["id"]: r["seg"] for r in map(json.loads, open(path))} if path.exists() else {}


def transition(ours, prod):
    if ours == prod:
        return "-1->-1" if ours < 0 else "k->k"
    return "k->-1" if prod < 0 else "-1->k" if ours < 0 else "k->j"


def agreement(config, docs, prod, dev):
    """One row per document type with the agreement of the config with production."""
    apps, ours = CONFIGS[config], cached_segments(config)
    rows = []
    for doc in docs:
        app = apps.get(doc["type"])
        if app is None:
            continue
        segments = app["pre"](doc["segments"]) if "pre" in app else doc["segments"]
        changed = segments != doc["segments"]
        # A doc a sweep did not run (run_app.py --changed) is the dev run if the config is dev on it
        is_dev_here = not changed and all(app[k] == DEV_APPS[doc["type"]][k] for k in ("system", "prefix", "suffix"))
        seg = ours.get(doc["id"], dev[doc["id"]] if is_dev_here else None)
        if seg is None:
            continue
        label = prod[doc["id"]]
        rows.append({"type": doc["type"], "changed": changed, "agree": seg == label,
                     "trans": transition(seg, label),
                     "cut": label >= 0 and doc["canaries"][str(label)] not in "\n".join(segments)})
    out = []
    for t, r in pd.DataFrame(rows).groupby("type"):
        out.append({"config": config, "type": t, "n": len(r), "agree": r.agree.mean(), "n_changed": r.changed.sum(),
                    "agree_changed": r[r.changed].agree.mean(), "cut": r.cut.sum()} | r.trans.value_counts().to_dict())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--ids")
    args = ap.parse_args()

    docs = [json.loads(line) for line in open(ROOT / "data/train/docs.jsonl")]
    if args.ids:
        keep = set(Path(args.ids).read_text().split())
        docs = [d for d in docs if d["id"] in keep]
    prod = pd.read_csv(ROOT / "data/train/labels.csv").set_index("id").segment.to_dict()
    dev = cached_segments("dev")
    table = pd.DataFrame([row for c in args.configs for row in agreement(c, docs, prod, dev)]).fillna(0)
    print(table.sort_values(["type", "agree"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
