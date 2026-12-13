"""python scripts/run_experiment.py --config configs/default.yaml --out results"""
import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from msp.experiment import run  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--data-dir", default=None)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.data_dir:
        cfg["data_dir"] = a.data_dir
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(json.dumps(run(cfg, a.out), indent=2))
