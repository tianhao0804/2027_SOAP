"""Read the tabular and structure files shipped with this repository."""

import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN = DATA / "training"
EVAL = DATA / "evaluation"
MODELS = ROOT / "models"


def records(path):
    """Stream JSONL or delimited records. Table fields are returned as strings."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        if ".jsonl" in path.suffixes:
            yield from map(json.loads, stream)
        else:
            sep = "\t" if ".tsv" in path.suffixes else ","
            yield from csv.DictReader(stream, delimiter=sep)
