"""Single-point energies from the N=504 models on supplied geometries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from chgnet.model import CHGNet
from pymatgen.core import Structure

from .data import EVAL, MODELS, TRAIN, records


def structure(row):
    return Structure(row["lattice"], row["species"], row["frac_coords"])


def load_model(checkpoint, device="cpu"):
    model = CHGNet.load(model_name="0.3.0", use_device=device, verbose=False)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def energies(model, structures, batch_size=16):
    """Return one energy per atom (eV) for each input structure."""
    output = model.predict_structure(structures, task="e", batch_size=batch_size)
    if isinstance(output, dict):
        output = [output]
    values = np.array([float(np.asarray(item["e"]).item()) for item in output])
    if len(values) != len(structures) or not np.all(np.isfinite(values)):
        raise ValueError("Missing or nonfinite predicted energies")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--structure", type=Path, help="A CIF or POSCAR readable by pymatgen")
    source.add_argument("--set", dest="split", choices="ABCE", default="A")
    parser.add_argument("--limit", type=int, help="Use the first N records of the requested split")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--seed", choices=["all"] + list(map(str, range(10))), default="6")
    weights.add_argument("--checkpoint", type=Path, help="Use a locally trained state dict")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="Write per-model energies to a new CSV")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.structure:
        structures = [Structure.from_file(args.structure)]
        ids = [args.structure.name]
    else:
        data = [r for r in records(EVAL / "structures.jsonl.gz") if r["set"] == args.split][:args.limit]
        structures = [structure(r) for r in data]
        ids = [r["id"] for r in data]
        reference = np.array([r["energy_per_atom"] for r in data])
    if args.checkpoint:
        models = [("local", args.checkpoint)]
    else:
        models = []
        for row in records(MODELS / "manifest.csv"):
            if args.seed in ("all", row["seed"]):
                models.append((row["seed"], MODELS / row["file"]))
    batch = json.loads((TRAIN / "config.json").read_text())["predict_batch_size"]
    columns = {}
    for name, path in models:
        values = energies(load_model(path, args.device), structures, batch)
        columns[f"energy_{name}"] = values
        if args.structure:
            print(f"{name}  {values[0]:.8f} eV/atom")
        else:
            mae = np.mean(np.abs(values - reference)) * 1000
            print(f"{name}  {args.split}  n={len(values)}  MAE={mae:.4f} meV/atom")
    if args.output:
        with args.output.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", *columns])
            writer.writerows(zip(ids, *columns.values(), strict=True))


if __name__ == "__main__":
    main()
