"""Fine-tune the N=504 model. Only set A participates in checkpoint selection."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from chgnet.data.dataset import StructureData, collate_graphs
from chgnet.model import CHGNet
from chgnet.trainer import Trainer
from torch.utils.data import DataLoader

from .data import EVAL, ROOT, TRAIN, records
from .predict import structure


def dataset(rows):
    return StructureData(
        structures=[structure(r) for r in rows],
        energies=[r["energy_per_atom"] for r in rows],
        forces=[r["force"] for r in rows],
        stresses=[r["stress_kB"] for r in rows],
        magmoms=[r["magmom"] for r in rows],
        structure_ids=[r["id"] for r in rows],
        shuffle=False,
    )


class SnapshotTrainer(Trainer):
    """Keep the best validation energy MAE among fixed-interval candidates."""

    def save_checkpoint(self, epoch, mae_error, save_dir):
        if (epoch + 1) % self.interval:
            return
        score = float(mae_error["e"])
        if score < self.best_score:
            self.best_score, self.best_epoch = score, epoch + 1
            torch.save(self.model.state_dict(), Path(save_dir) / "model_best10.pth")


def train(seed, device, out, smoke):
    cfg = json.loads((TRAIN / "config.json").read_text())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    training = list(records(TRAIN / "structures.jsonl.gz"))
    if [r["id"] for r in training] != (TRAIN / "ids.txt").read_text().splitlines():
        raise ValueError("The training structures must be in the archived selection order")
    validation = [r for r in records(EVAL / "structures.jsonl.gz") if r["set"] == "A"]
    if smoke:
        training, validation = training[:10], validation[:20]
    epochs = 2 if smoke else cfg["epochs"]
    train_loader = DataLoader(
        dataset(training), batch_size=cfg["batch_size"], shuffle=True,
        collate_fn=collate_graphs, generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        dataset(validation), batch_size=cfg["val_batch_size"], shuffle=False, collate_fn=collate_graphs,
    )
    model = CHGNet.load(model_name=cfg["pretrained"], use_device=device)
    trainer = SnapshotTrainer(
        model=model, targets=cfg["targets"], criterion=cfg["criterion"], delta=cfg["huber_delta"],
        energy_loss_ratio=cfg["energy_loss_ratio"], force_loss_ratio=cfg["force_loss_ratio"],
        stress_loss_ratio=cfg["stress_loss_ratio"], mag_loss_ratio=cfg["mag_loss_ratio"],
        optimizer=cfg["optimizer"], learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
        scheduler=cfg["scheduler"], scheduler_params={"decay_fraction": cfg["scheduler_decay_fraction"]},
        epochs=epochs, use_device=device, print_freq=1000, torch_seed=seed, data_seed=seed,
    )
    trainer.interval = epochs if smoke else cfg["snapshot_every"]
    trainer.best_score = np.inf
    # CHGNet 0.4.0 steps at distinct positive batch indices floor(i * L / 10).
    steps = min(10, len(train_loader))
    eta_min = cfg["scheduler_decay_fraction"] * cfg["learning_rate"]
    trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer, T_max=epochs * steps, eta_min=eta_min,
    )
    trainer.train(
        train_loader, val_loader, test_loader=None, save_dir=str(out),
        train_composition_model=cfg["train_composition_model"],
    )
    curve = np.asarray(trainer.training_history["e"]["val"], dtype=float)
    if len(curve) != epochs or not np.isfinite(curve).all() or not np.isfinite(trainer.best_score):
        raise RuntimeError("Training did not complete with finite validation errors")
    if not np.isclose(trainer.optimizer.param_groups[0]["lr"], eta_min, rtol=1e-3):
        raise RuntimeError("Unexpected final learning rate")
    report = dict(seed=seed, epoch=trainer.best_epoch, validation_mae_meV_atom=trainer.best_score * 1000)
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(10), default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="New output directory, default runs/seed_<seed>")
    parser.add_argument("--smoke", action="store_true", help="Two small epochs in a temporary directory")
    args = parser.parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory() as tmp:
            train(args.seed, args.device, Path(tmp), True)
    else:
        out = args.output or ROOT / "runs" / f"seed_{args.seed}"
        out.mkdir(parents=True, exist_ok=False)
        train(args.seed, args.device, out, False)


if __name__ == "__main__":
    main()
