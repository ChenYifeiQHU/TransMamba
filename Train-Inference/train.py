"""TransMamba: public ZTF model training and evaluation.

This module preserves the model architecture and training strategy of the
original ZTF experiment. Experiment-specific hyperparameters are supplied
through a user-created JSON configuration (not embedded in this source).

Usage
-----
1. Install the packages listed in requirements.txt.
2. Keep this file alongside ztf_preprocessing.py.
3. Generate a configuration template and fill in the required values:

       python model_training.py --print-config-template > training_config.json

4. Train on a new run directory:

       python model_training.py --config training_config.json \
           --real-fits real.fits --bogus-fits bogus.fits \
           --output-dir runs/ztf_run

The run directory receives best_model.pth (a PyTorch state_dict),
training_history.csv and test_metrics.json. The test set is evaluated
only after the best checkpoint has been selected on validation data.

The complete LSST training protocol is outside the scope of this module.
"""
import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingConfig:
    """User-supplied model and optimization settings."""

    seed: int
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    patch_size: int
    dim: int
    depth: int
    dropout: float
    d_state: int
    d_conv: int
    expand: float
    head_width: int
    augment_probability: float
    max_grad_norm: float
    scheduler_factor: float
    scheduler_patience: int
    early_stopping_patience: int
    # Previously published ZTF partition protocol, not tuned hyperparameters.
    train_ratio: float = 0.81
    val_ratio: float = 0.09

    @classmethod
    def template(cls):
        return {f.name: None for f in fields(cls)} | {
            "train_ratio": 0.81, "val_ratio": 0.09,
        }

    @classmethod
    def from_json(cls, path):
        with Path(path).open(encoding="utf-8") as file:
            values = json.load(file)
        if not isinstance(values, dict):
            raise ValueError("The configuration must be a JSON object.")

        required = cls.template()
        unknown = set(values) - set(required)
        missing = {key for key, default in required.items()
                   if default is None and values.get(key) is None}
        if unknown or missing:
            raise ValueError(
                f"Unknown settings: {sorted(unknown)}; "
                f"missing settings: {sorted(missing)}"
            )
        config = cls(**values)
        config.validate()
        return config

    def validate(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int:
                if type(value) is not int:
                    raise ValueError(f"{field.name} must be an integer.")
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number.")

        positive = (
            self.batch_size, self.epochs, self.patch_size, self.dim, self.depth,
            self.d_state, self.d_conv, self.head_width, self.lr, self.expand,
            self.max_grad_norm, self.early_stopping_patience,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("Model sizes, training limits and step sizes must be positive.")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in the range [0, 2**32).")
        if self.weight_decay < 0 or self.scheduler_patience < 0:
            raise ValueError("Weight decay and scheduler patience cannot be negative.")
        if not 0 <= self.dropout < 1 or not 0 <= self.augment_probability <= 1:
            raise ValueError("Invalid dropout or augmentation probability.")
        if not 0 < self.scheduler_factor < 1:
            raise ValueError("scheduler_factor must be between 0 and 1.")
        if int(self.expand * self.dim) < 1:
            raise ValueError("The expanded feature dimension must be positive.")
        if not (0 < self.train_ratio < 1 and 0 < self.val_ratio < 1
                and self.train_ratio + self.val_ratio < 1):
            raise ValueError("Invalid training and validation proportions.")


def seed_everything(seed, deterministic=False):
    """Seed all random generators used by the training workflow."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


# ---------------------------------------------------------------------------
# TransMamba architecture
# ---------------------------------------------------------------------------

class MambaS6Mechanism(nn.Module):
    """Bidirectional selective state-space modeling with shared parameters."""

    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.d_state = d_state
        self.d_conv = d_conv
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=0, bias=False,
        )
        self.act = nn.SiLU()
        initial_a = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(initial_a.log().repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        bound = self.d_inner ** -0.5 * 0.1
        nn.init.uniform_(self.dt_proj.weight, -bound, bound)
        nn.init.constant_(self.dt_proj.bias, 1.0)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def ssm_step(self, x):
        """Apply the original selective recurrence along the token sequence."""
        batch, length, _ = x.shape
        dt, b, c = self.x_proj(x).split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))
        a = -torch.exp(self.A_log)
        da = torch.exp(torch.einsum("bld,dn->bldn", dt, a))
        db = torch.einsum("bld,bln->bldn", dt, b)

        state = x.new_zeros((batch, self.d_inner, self.d_state))
        outputs = []
        for t in range(length):
            state = da[:, t] * state + db[:, t] * x[:, t].unsqueeze(-1)
            outputs.append((state * c[:, t].unsqueeze(1)).sum(dim=-1))
        return torch.stack(outputs, dim=1)

    def forward(self, x):
        gate, features = self.in_proj(x).chunk(2, dim=-1)

        # Asymmetric zero padding preserves sequence length for even kernels.
        left = (self.d_conv - 1) // 2
        right = self.d_conv - 1 - left
        features = F.pad(features.transpose(1, 2), (left, right))
        features = self.act(self.conv1d(features).transpose(1, 2))

        forward = self.ssm_step(features)
        backward = self.ssm_step(features.flip([1])).flip([1])
        mixed = (forward + backward) / 2
        mixed = mixed + features * self.D.view(1, 1, -1)
        return self.out_proj(mixed * self.act(gate))


class MambaEncoderBlock(nn.Module):
    """Pre-normalized Mamba block with residual connection."""

    def __init__(self, dim, dropout, d_state, d_conv, expand):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = MambaS6Mechanism(dim, d_state, d_conv, expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.mamba(self.norm(x)))


class VisionMambaClassifier(nn.Module):
    """Three-channel image classifier returning one binary logit per image."""

    def __init__(self, image_size, patch_size, in_chans, dim, depth, dropout,
                 d_state, d_conv, expand, head_width):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        num_tokens = (image_size // patch_size) ** 2 + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
        self.pos_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            MambaEncoderBlock(dim, dropout, d_state, d_conv, expand)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Linear(dim, head_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_width, 1),
        )

    def forward(self, images):
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls_token.expand(images.size(0), -1, -1), tokens), dim=1)
        if tokens.size(1) != self.pos_embed.size(1):
            raise ValueError("Unexpected input image size for positional embeddings.")
        tokens = self.pos_drop(tokens + self.pos_embed)
        for layer in self.layers:
            tokens = layer(tokens)
        return self.head(self.norm(tokens)[:, 0])


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

class RandomAugment:
    """Training-only stochastic flips and right-angle rotations."""

    def __init__(self, probability):
        self.probability = probability

    def __call__(self, image):
        if torch.rand(()).item() < self.probability:
            if torch.rand(()).item() < 0.5:
                image = image.flip([-1])
            if torch.rand(()).item() < 0.5:
                image = image.flip([-2])
            angle = torch.randint(0, 4, ()).item()
            if angle:
                image = image.rot90(angle, [-2, -1])
        return image


class IndexedImages(Dataset):
    """Reference a source array by index instead of copying entire partitions."""

    def __init__(self, images, labels, indices, normalize, augment=None):
        self.images = images
        self.labels = labels
        self.indices = indices
        self.normalize = normalize
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        image = self.normalize(self.images[index:index + 1])[0]
        image = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        if self.augment is not None:
            image = self.augment(image)
        label = torch.tensor([self.labels[index]], dtype=torch.float32)
        return image, label


def split_group_indices(groups, train_ratio, val_ratio, seed):
    """Apply the original two-stage, class-wise group split to indices."""
    groups = np.asarray(groups)
    if len(np.unique(groups)) < 3:
        raise ValueError("At least three unique groups per class are required.")
    all_indices = np.arange(len(groups))
    first = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train, remaining = next(first.split(all_indices, groups=groups))
    if len(np.unique(groups[remaining])) < 2:
        raise ValueError("Too few remaining groups for validation and testing.")
    second = GroupShuffleSplit(
        n_splits=1, train_size=val_ratio / (val_ratio + (1.0 - train_ratio - val_ratio)),
        random_state=seed,
    )
    val, test = next(second.split(remaining, groups=groups[remaining]))
    partitions = (train, remaining[val], remaining[test])

    group_sets = [set(groups[part]) for part in partitions]
    if any(left & right for i, left in enumerate(group_sets)
           for right in group_sets[i + 1:]):
        raise ValueError("Group leakage between data partitions.")
    return partitions


def build_dataloaders(real_path, bogus_path, config, device):
    # Reuse the repository's public preprocessing routines.
    from ztf_preprocessing import load_ztf_fits_data, normalize_ztf_images

    real = load_ztf_fits_data(real_path, 1.0, "real")
    bogus = load_ztf_fits_data(bogus_path, 0.0, "bogus")

    images_shape = real[0].shape
    if (len(images_shape) != 4 or images_shape[1] != 3
            or images_shape[2] != images_shape[3]
            or images_shape[1:] != bogus[0].shape[1:]):
        raise ValueError("Both FITS files must contain matching square, three-channel images.")
    image_size = images_shape[-1]
    if config.patch_size > image_size:
        raise ValueError("patch_size must not exceed the image size.")

    parts = [
        split_group_indices(groups, config.train_ratio, config.val_ratio, config.seed)
        for _, _, groups in (real, bogus)
    ]
    loaders = []
    counts = {}
    for i, name in enumerate(("train", "validation", "test")):
        datasets = []
        for (images, labels, _), indices in zip((real, bogus), parts):
            datasets.append(IndexedImages(
                images, labels, indices[i], normalize_ztf_images,
                augment=RandomAugment(config.augment_probability) if i == 0 else None,
            ))
        counts[name] = {"real": len(datasets[0]), "bogus": len(datasets[1])}
        if min(counts[name].values()) == 0:
            raise ValueError(f"{name} must contain both classes.")
        loaders.append(DataLoader(
            ConcatDataset(datasets), batch_size=config.batch_size,
            shuffle=(i == 0), num_workers=0, pin_memory=(device.type == "cuda"),
            generator=torch.Generator().manual_seed(config.seed + i),
        ))
    return tuple(loaders), image_size, counts


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, device, optimizer=None, max_grad_norm=None):
    """Shared loop for training and validation; only training updates weights."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            value = loss.detach().item()
            if not math.isfinite(value):
                raise RuntimeError("Non-finite loss encountered.")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm, error_if_nonfinite=True,
                )
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += value * batch_size
            correct += ((torch.sigmoid(logits.detach()) > 0.5) == labels.bool()).sum().item()
            total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_test_set(model, loader, device):
    """Evaluate the seven research metrics after checkpoint selection."""
    model.eval()
    labels, scores = [], []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        labels.extend(targets.numpy().reshape(-1))
        scores.extend(torch.sigmoid(logits).cpu().numpy().reshape(-1))
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite model predictions encountered.")
    predicted = (scores > 0.5).astype(np.int64)
    return {
        "Accuracy": float(accuracy_score(labels, predicted)),
        "Precision": float(precision_score(labels, predicted, zero_division=0)),
        "Recall": float(recall_score(labels, predicted, zero_division=0)),
        "F1-score": float(f1_score(labels, predicted, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels, predicted)),
        "ROC-AUC": float(roc_auc_score(labels, scores)),
        "AP": float(average_precision_score(labels, scores)),
        "Confusion Matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def fit(model, train_loader, val_loader, criterion, config, device, output_dir):
    """Select the best checkpoint by validation loss, with early stopping."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )
    checkpoint = output_dir / "best_model.pth"
    best_loss, best_epoch, stale_epochs = float("inf"), None, 0

    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss",
                         "val_accuracy", "learning_rate"])
        for epoch in range(1, config.epochs + 1):
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, device, optimizer,
                config.max_grad_norm,
            )
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
            scheduler.step(val_loss)
            lr = optimizer.param_groups[0]["lr"]

            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr])
            file.flush()
            print(f"Epoch {epoch:03d} | Train loss {train_loss:.4f}, acc {train_acc:.4f}"
                  f" | Val loss {val_loss:.4f}, acc {val_acc:.4f} | LR {lr:.6g}",
                  flush=True)

            if val_loss < best_loss:
                best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
                # Complete the new file before replacing the previous best checkpoint.
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(checkpoint)
            else:
                stale_epochs += 1
                if stale_epochs >= config.early_stopping_patience:
                    print("Early stopping triggered.")
                    break

    if best_epoch is None:
        raise RuntimeError("No valid model checkpoint was produced.")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return {"best_epoch": best_epoch, "best_validation_loss": best_loss}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--print-config-template", action="store_true",
                        help="Print a JSON template without experimental settings.")
    parser.add_argument("--config", type=Path, help="User-created JSON configuration.")
    parser.add_argument("--real-fits", type=Path, help="Real-transient FITS file.")
    parser.add_argument("--bogus-fits", type=Path, help="Bogus-detection FITS file.")
    parser.add_argument("--output-dir", type=Path, help="New directory for training outputs.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--deterministic", action="store_true",
                        help="Request deterministic PyTorch operations where supported.")
    args = parser.parse_args(argv)

    if args.print_config_template:
        print(json.dumps(TrainingConfig.template(), indent=2))
        return
    if any(value is None for value in (args.config, args.real_fits,
                                       args.bogus_fits, args.output_dir)):
        parser.error("--config, --real-fits, --bogus-fits and --output-dir are required.")
    if args.real_fits.resolve() == args.bogus_fits.resolve():
        parser.error("Real and bogus FITS paths must differ.")
    if not args.real_fits.is_file() or not args.bogus_fits.is_file():
        parser.error("Both input FITS files must exist.")
    if args.output_dir.exists():
        parser.error("Choose a new output directory to avoid overwriting an existing run.")

    config = TrainingConfig.from_json(args.config)
    seed_everything(config.seed, args.deterministic)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available.")
    (train_loader, val_loader, test_loader), image_size, counts = build_dataloaders(
        args.real_fits, args.bogus_fits, config, device,
    )
    print(f"Device: {device} | Image size: {image_size} | Samples: {counts}")

    model = VisionMambaClassifier(
        image_size=image_size, patch_size=config.patch_size, in_chans=3,
        dim=config.dim, depth=config.depth, dropout=config.dropout,
        d_state=config.d_state, d_conv=config.d_conv, expand=config.expand,
        head_width=config.head_width,
    ).to(device)
    class_weight = counts["train"]["bogus"] / counts["train"]["real"]
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([class_weight], dtype=torch.float32, device=device),
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    selection = fit(model, train_loader, val_loader, criterion, config, device,
                    args.output_dir)
    metrics = evaluate_test_set(model, test_loader, device)
    metrics.update(selection)
    metrics["sample_counts"] = counts
    with (args.output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
