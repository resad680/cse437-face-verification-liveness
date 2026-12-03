"""F4(b) — CNN liveness model: fine-tune a pretrained ResNet18 (default) or
MobileNetV3-Small (ablation / fallback backbone).

PyTorch is imported lazily so the rest of the project (and the unit tests)
run without it.

Full-data training (user decision, 2026-12-04): the CNN trains on the FULL
CelebA-Spoof training list (all 625,537 images, official lists,
subject-disjoint) — there is no subset cap. To make that feasible on a free
Kaggle T4 this module supports, all driven by ``configs/config.yaml``:

- mixed precision (``mixed_precision``) via ``torch.cuda.amp``;
- ``num_workers`` + ``pin_memory`` DataLoaders;
- train-only augmentation (``augmentation``): horizontal flip, colour
  jitter, random resized crop — never applied to validation/test;
- class-balanced sampling (``class_balance``): a weighted random sampler
  over the live/spoof classes;
- per-epoch checkpoints (``checkpoint_file``, default
  ``models/checkpoint_last.pt``) and ``--resume`` (see train_liveness.py),
  so a Kaggle session limit never loses finished epochs;
- early stopping on validation ACER and a wall-clock budget
  (``max_gpu_hours``). NOTE: the configured full-data budget exceeds the
  brief's 1.5 GPU-hour liveness constraint — actual GPU hours must be
  reported honestly in the report.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def build_model(backbone: str = "mobilenet_v3_small", pretrained: bool = True):
    """Return a 2-class (spoof/live) PyTorch model with a replaced head."""
    import torch.nn as nn
    import torchvision

    if backbone == "mobilenet_v3_small":
        weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = torchvision.models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    elif backbone == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        model = torchvision.models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        raise ValueError(f"Unknown backbone '{backbone}' (use mobilenet_v3_small or resnet18).")
    return model


class ListDataset:
    """Dataset over a CelebA-Spoof-style list file.

    Each non-empty line: ``<relative_image_path> <label> [spoof_type]`` where
    label 1 = live, 0 = spoof. Subject-disjointness is guaranteed by building
    the lists with scripts/download_data.py (official lists / seeded subject
    split), never by splitting images of the same subject across train/test.

    ``augment=True`` (training only) adds horizontal flip, colour jitter and
    a random resized crop before the standard resize/normalise; the default
    ``augment=False`` keeps the deterministic evaluation transform.
    """

    def __init__(self, root: str | Path, list_file: str | Path, image_size: int = 224,
                 augment: bool = False):
        self.root = Path(root)
        self.items: list[tuple[Path, int]] = []
        for line in Path(list_file).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                self.items.append((self.root / parts[0], int(parts[1])))
        if not self.items:
            raise ValueError(f"No samples parsed from list file: {list_file}")
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        import torch
        from PIL import Image
        from torchvision import transforms

        path, label = self.items[idx]
        if not path.exists():
            raise FileNotFoundError(f"CelebA-Spoof image missing: {path}")
        img = Image.open(path).convert("RGB")
        steps = []
        if self.augment:
            steps += [
                transforms.RandomResizedCrop(self.image_size, scale=(0.85, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ]
        else:
            steps.append(transforms.Resize((self.image_size, self.image_size)))
        steps += [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        tf = transforms.Compose(steps)
        return tf(img), label


def _amp():
    """Return (autocast, GradScaler) callables across torch versions."""
    import torch

    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        def autocast(enabled):
            return torch.amp.autocast("cuda", enabled=enabled)

        def make_scaler(enabled):
            return torch.amp.GradScaler("cuda", enabled=enabled)
    else:  # older torch: torch.cuda.amp
        def autocast(enabled):
            return torch.cuda.amp.autocast(enabled=enabled)

        def make_scaler(enabled):
            return torch.cuda.amp.GradScaler(enabled=enabled)
    return autocast, make_scaler


def train_cnn(train_list: str | Path, val_list: str | Path, data_root: str | Path,
              cfg: dict, out_path: str | Path, resume: bool = False,
              checkpoint_path: str | Path | None = None) -> dict:
    """Fine-tune with early stopping on validation ACER. Returns a training summary.

    This function genuinely trains; it is only run on a machine with the
    dataset present (Colab/Kaggle T4 per C3). Elapsed-time budget is enforced
    per run — with ``resume=True`` a previous per-epoch checkpoint
    (``checkpoint_path`` or ``cfg['checkpoint_file']``, defaulting to
    ``checkpoint_last.pt`` next to the model file) is loaded and training
    continues from the next epoch, so Kaggle session limits do not lose work.
    The best-validation model is always saved to ``out_path`` as a plain
    state_dict (the format CNNLivePredictor loads).
    """
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    from .metrics import apcer_bpcer_acer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(cfg.get("mixed_precision", False)) and device == "cuda"
    autocast, make_scaler = _amp()
    scaler = make_scaler(use_amp)

    model = build_model(cfg.get("backbone", "mobilenet_v3_small")).to(device)
    train_ds = ListDataset(data_root, train_list, cfg.get("image_size", 224),
                           augment=bool(cfg.get("augmentation", False)))
    val_ds = ListDataset(data_root, val_list, cfg.get("image_size", 224))
    num_workers = int(cfg.get("num_workers", 0))
    pin = device == "cuda"
    batch_size = cfg.get("batch_size", 32)

    sampler = None
    shuffle = True
    if cfg.get("class_balance", False):
        labels = np.array([label for _, label in train_ds.items], dtype=np.int64)
        counts = np.bincount(labels, minlength=2).astype(np.float64)
        class_w = 1.0 / np.maximum(counts, 1.0)
        sample_w = class_w[labels]
        sampler = WeightedRandomSampler(sample_w.tolist(), num_samples=len(sample_w),
                                        replacement=True)
        shuffle = False  # sampler and shuffle are mutually exclusive
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle,
                          sampler=sampler, num_workers=num_workers, pin_memory=pin)
    val_dl = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers,
                        pin_memory=pin)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("learning_rate", 3e-4),
                            weight_decay=cfg.get("weight_decay", 1e-4))
    loss_fn = torch.nn.CrossEntropyLoss()
    patience = cfg.get("early_stopping_patience", 4)
    max_seconds = float(cfg.get("max_gpu_hours", 1.5)) * 3600

    if checkpoint_path is None:
        checkpoint_path = cfg.get("checkpoint_file") or str(
            Path(out_path).with_name("checkpoint_last.pt"))
    checkpoint_path = Path(checkpoint_path)

    best_acer, bad_epochs, start_epoch, history = float("inf"), 0, 0, []
    if resume and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["optimizer_state"])
        if use_amp and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        best_acer = float(ckpt.get("best_acer", best_acer))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        print(f"Resuming from checkpoint {checkpoint_path} at epoch {start_epoch} "
              f"(best val ACER so far: {best_acer:.4f})")

    start = time.time()
    for epoch in range(start_epoch, cfg.get("epochs", 20)):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            with autocast(use_amp):
                loss = loss_fn(model(x.to(device, non_blocking=pin)),
                               y.to(device, non_blocking=pin))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if time.time() - start > max_seconds:
                break
        # Validation ACER
        model.eval()
        scores, labels = [], []
        with torch.no_grad():
            for x, y in val_dl:
                with autocast(use_amp):
                    probs = torch.softmax(model(x.to(device, non_blocking=pin)), dim=1)[:, 1]
                scores.extend(probs.float().cpu().numpy().tolist())
                labels.extend(y.numpy().tolist())
        acer = apcer_bpcer_acer(np.array(scores), np.array(labels))["acer"]
        history.append({"epoch": epoch, "val_acer": acer})
        if acer < best_acer:
            best_acer, bad_epochs = acer, 0
            torch.save(model.state_dict(), out_path)
        else:
            bad_epochs += 1
        # Per-epoch checkpoint: model + optimiser + progress, for --resume.
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": epoch, "model_state": model.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict() if use_amp else None,
                    "best_acer": best_acer, "bad_epochs": bad_epochs,
                    "history": history}, checkpoint_path)
        if bad_epochs >= patience:
            break
        if time.time() - start > max_seconds:
            break
    return {"best_val_acer": best_acer, "epochs_run": len(history),
            "resumed_from_epoch": start_epoch,
            "elapsed_minutes": (time.time() - start) / 60.0, "device": device,
            "mixed_precision": use_amp, "history": history,
            "model_file": str(out_path), "checkpoint_file": str(checkpoint_path)}


class CNNLivePredictor:
    """Loads a fine-tuned checkpoint and returns P(live) for an RGB image."""

    def __init__(self, model_file: str | Path, backbone: str = "mobilenet_v3_small",
                 image_size: int = 224) -> None:
        import torch

        path = Path(model_file)
        if not path.exists():
            raise FileNotFoundError(
                f"CNN liveness model not found at {path}. Train it with:\n"
                "  python train_liveness.py --model cnn")
        self._torch = torch
        self.image_size = image_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_model(backbone, pretrained=False).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()

    def predict_live_prob(self, image_rgb: np.ndarray) -> float:
        from PIL import Image
        from torchvision import transforms

        tf = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        x = tf(Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))).unsqueeze(0)
        with self._torch.no_grad():
            probs = self._torch.softmax(self.model(x.to(self.device)), dim=1)
        return float(probs[0, 1].item())
