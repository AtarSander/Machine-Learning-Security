"""Write a test submission from the cached features, without rerunning the models.

Usage: python score_cached.py OUTPUT_DIR [--no-push-down]
Writes OUTPUT_DIR/scores.csv (template order) and the calibrator used. --no-push-down scores with
`push_down_source_types` emptied, so only the photographer flag uses source information.
"""

import json
import sys
from pathlib import Path

from calibration import calibrated
from fit_calibrator import cached_features
from run import write_submission

if __name__ == "__main__":
    out = Path(sys.argv[1])
    bundle = json.load(open("calibrator.json"))
    if "--no-push-down" in sys.argv:
        bundle["push_down_source_types"] = []
    test = {r["id"]: r for r in map(json.loads, open("data/test.jsonl"))}
    features = cached_features(test)
    assert len(features) == len(test), "caches must cover every test record"
    out.mkdir(parents=True, exist_ok=False)
    (out / "calibrator.json").write_text(json.dumps(bundle, indent=2))
    write_submission(calibrated(features, bundle), Path("data/sample_submission.csv"), out / "scores.csv")
    print(f"wrote {out / 'scores.csv'}")
