"""End-to-end Colab workflows for cat classification and verification notebooks."""

from __future__ import annotations

import csv
import io
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm.auto import tqdm

from .config import PathsConfig
from .evaluation import calibrate_threshold, evaluate_verification_predictions
from .io import ensure_dir, save_csv, save_json


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True


def slugify(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pick_existing_dir(candidates: Sequence[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find {label}. Tried: {[str(path) for path in candidates]}")


def filter_rows_by_fraction(
    rows: Sequence[Dict[str, str]],
    key: str,
    fraction: float,
    seed: int,
) -> List[Dict[str, str]]:
    if fraction >= 1.0:
        return list(rows)
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(dict(row))
    keys = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(keys)
    target = max(1, int(round(len(keys) * fraction)))
    chosen = set(keys[:target])
    output: List[Dict[str, str]] = []
    for group_key in sorted(chosen):
        output.extend(grouped[group_key])
    return output


def build_classification_transforms(input_size: int) -> Dict[str, transforms.Compose]:
    return {
        "train": transforms.Compose(
            [
                transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomRotation(15),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        "eval": transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
    }


def build_verification_transforms(input_size: int) -> Dict[str, transforms.Compose]:
    return {
        "train": transforms.Compose(
            [
                transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        "eval": transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
    }


def _read_image_bytes(path: Path) -> bytes:
    with path.open("rb") as handle:
        return handle.read()


class ClassificationImageDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        image_root: Path,
        label_to_idx: Dict[str, int],
        transform: transforms.Compose,
        cache_images: bool = False,
    ) -> None:
        self.rows = list(rows)
        self.image_root = image_root
        self.label_to_idx = label_to_idx
        self.transform = transform
        self.cache_images = cache_images
        self._cache: Optional[List[Optional[bytes]]] = None
        self._bad_filenames: set[str] = set()
        self._reported_bad_filenames: set[str] = set()
        if cache_images:
            self._cache = []
            for row in self.rows:
                filename = row["filename"]
                try:
                    self._cache.append(_read_image_bytes(self.image_root / filename))
                except Exception as exc:
                    self._cache.append(None)
                    self._bad_filenames.add(filename)
                    if filename not in self._reported_bad_filenames:
                        print(
                            "[veripet] skipping unreadable classification image during cache warmup: "
                            f"{filename} ({exc.__class__.__name__})"
                        )
                        self._reported_bad_filenames.add(filename)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Optional[Tuple[torch.Tensor, int, Dict[str, str]]]:
        row = self.rows[index]
        filename = row["filename"]
        if filename in self._bad_filenames:
            return None
        try:
            if self._cache is not None:
                cached_bytes = self._cache[index]
                if cached_bytes is None:
                    raise OSError("missing_cached_bytes")
                image = Image.open(io.BytesIO(cached_bytes)).convert("RGB")
            else:
                image = Image.open(self.image_root / filename).convert("RGB")
        except Exception as exc:
            self._bad_filenames.add(filename)
            if filename not in self._reported_bad_filenames:
                print(f"[veripet] skipping unreadable classification image: {filename} ({exc.__class__.__name__})")
                self._reported_bad_filenames.add(filename)
            return None
        return self.transform(image), self.label_to_idx[row["breed"]], dict(row)


class VerificationTrainDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        image_root: Path,
        label_to_idx: Dict[str, int],
        transform: transforms.Compose,
        cache_images: bool = False,
    ) -> None:
        self.rows = list(rows)
        self.image_root = image_root
        self.label_to_idx = label_to_idx
        self.transform = transform
        self._cache: Optional[List[bytes]] = None
        self._bad_filenames: set[str] = set()
        self._reported_bad_filenames: set[str] = set()
        if cache_images:
            cache_bytes: List[bytes] = []
            for row in self.rows:
                filename = row["filename"]
                try:
                    cache_bytes.append(_read_image_bytes(self.image_root / filename))
                except Exception as exc:
                    self._bad_filenames.add(filename)
                    cache_bytes.append(b"")
                    if filename not in self._reported_bad_filenames:
                        print(
                            "[veripet] skipping unreadable verification train image during cache warmup: "
                            f"{filename} ({exc.__class__.__name__})"
                        )
                        self._reported_bad_filenames.add(filename)
            self._cache = cache_bytes

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        dataset_size = len(self.rows)
        for attempt in range(dataset_size):
            current_index = (index + attempt) % dataset_size
            row = self.rows[current_index]
            filename = row["filename"]
            if filename in self._bad_filenames:
                continue
            try:
                if self._cache is not None:
                    image = Image.open(io.BytesIO(self._cache[current_index])).convert("RGB")
                else:
                    image = Image.open(self.image_root / filename).convert("RGB")
                return self.transform(image), self.label_to_idx[row["label"]]
            except Exception as exc:
                self._bad_filenames.add(filename)
                if filename not in self._reported_bad_filenames:
                    print(f"[veripet] skipping unreadable verification train image: {filename} ({exc.__class__.__name__})")
                    self._reported_bad_filenames.add(filename)
                continue
        raise RuntimeError("No readable verification training images remain in dataset")


class VerificationPairsDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        image_root: Path,
        transform: transforms.Compose,
        cache_images: bool = False,
    ) -> None:
        self.rows = list(rows)
        self.image_root = image_root
        self.transform = transform
        self._cache: Optional[Dict[str, bytes]] = None
        self._bad_filenames: set[str] = set()
        self._reported_bad_pairs: set[tuple[str, str]] = set()
        self._reported_bad_filenames: set[str] = set()
        if cache_images:
            unique_filenames = sorted(
                set(row["filename1"] for row in self.rows) | set(row["filename2"] for row in self.rows)
            )
            self._cache = {}
            for filename in unique_filenames:
                try:
                    self._cache[filename] = _read_image_bytes(self.image_root / filename)
                except Exception as exc:
                    self._bad_filenames.add(filename)
                    if filename not in self._reported_bad_filenames:
                        print(
                            "[veripet] skipping unreadable verification image during cache warmup: "
                            f"{filename} ({exc.__class__.__name__})"
                        )
                        self._reported_bad_filenames.add(filename)

    def __len__(self) -> int:
        return len(self.rows)

    def _load_image(self, filename: str) -> Image.Image:
        if filename in self._bad_filenames:
            raise OSError("known_bad_image")
        if self._cache is not None:
            if filename not in self._cache:
                raise OSError("missing_cached_bytes")
            return Image.open(io.BytesIO(self._cache[filename])).convert("RGB")
        return Image.open(self.image_root / filename).convert("RGB")

    def __getitem__(self, index: int) -> Optional[Tuple[torch.Tensor, torch.Tensor, int, Dict[str, str]]]:
        row = self.rows[index]
        try:
            image1 = self.transform(self._load_image(row["filename1"]))
            image2 = self.transform(self._load_image(row["filename2"]))
        except Exception as exc:
            pair_key = (row["filename1"], row["filename2"])
            if pair_key not in self._reported_bad_pairs:
                print(
                    "[veripet] skipping unreadable verification pair: "
                    f"{row['filename1']} | {row['filename2']} ({exc.__class__.__name__})"
                )
                self._reported_bad_pairs.add(pair_key)
            return None
        return image1, image2, int(row["label"]), dict(row)


def _collate_verification_pairs(
    batch: Sequence[Optional[Tuple[torch.Tensor, torch.Tensor, int, Dict[str, str]]]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, str]]]]:
    valid_items = [item for item in batch if item is not None]
    if not valid_items:
        return None
    image1 = torch.stack([item[0] for item in valid_items])
    image2 = torch.stack([item[1] for item in valid_items])
    labels = torch.tensor([item[2] for item in valid_items], dtype=torch.long)
    rows = [item[3] for item in valid_items]
    return image1, image2, labels, rows


def _collate_classification_batch(
    batch: Sequence[Optional[Tuple[torch.Tensor, int, Dict[str, str]]]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, List[Dict[str, str]]]]:
    valid_items = [item for item in batch if item is not None]
    if not valid_items:
        return None
    images = torch.stack([item[0] for item in valid_items])
    labels = torch.tensor([item[1] for item in valid_items], dtype=torch.long)
    rows = [item[2] for item in valid_items]
    return images, labels, rows


def _resolve_backbone_model(name: str):
    if name == "convnext_small.fb_in22k_ft_in1k":
        model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.IMAGENET1K_V1)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Identity()
        return model, in_features
    if name == "efficientnet_b3.ra2_in1k":
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Identity()
        return model, in_features
    if name == "swin_tiny_patch4_window7_224":
        model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        in_features = model.head.in_features
        model.head = nn.Identity()
        return model, in_features
    if name == "resnet101.a1_in1k":
        model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
        in_features = model.fc.in_features
        model.fc = nn.Identity()
        return model, in_features
    raise ValueError(f"Unsupported backbone: {name}")


def create_classifier_model(name: str, num_classes: int) -> nn.Module:
    if name == "convnext_small.fb_in22k_ft_in1k":
        model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        return model
    if name == "efficientnet_b3.ra2_in1k":
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if name == "swin_tiny_patch4_window7_224":
        model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model
    if name == "resnet101.a1_in1k":
        model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported backbone: {name}")


class EmbeddingModel(nn.Module):
    def __init__(self, backbone_name: str, embedding_dim: int = 512) -> None:
        super().__init__()
        self.backbone, backbone_dim = _resolve_backbone_model(backbone_name)
        self.embedding = nn.Sequential(
            nn.Linear(backbone_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.backbone(inputs)
        embeddings = self.embedding(features)
        return F.normalize(embeddings, p=2, dim=1)


class SoftmaxHead(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, embeddings: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.classifier(embeddings)


class MarginHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        margin: float = 0.5,
        scale: float = 30.0,
        mode: str = "arcface",
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.margin = margin
        self.scale = scale
        self.mode = mode.lower()

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(embeddings, F.normalize(self.weight, p=2, dim=1)).clamp(-1 + 1e-7, 1 - 1e-7)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        if self.mode == "cosface":
            target_logits = cosine - self.margin
        else:
            dynamic_margin = self.margin
            if self.mode == "adaface":
                norms = embeddings.detach().norm(dim=1, keepdim=True).clamp(min=1e-3)
                scaled = ((norms - norms.mean()) / (norms.std(unbiased=False) + 1e-6)).clamp(-1.0, 1.0)
                dynamic_margin = self.margin * (1.0 - 0.2 * scaled)
            sine = torch.sqrt(1.0 - cosine.pow(2))
            cos_m = torch.cos(torch.as_tensor(dynamic_margin, device=embeddings.device, dtype=embeddings.dtype))
            sin_m = torch.sin(torch.as_tensor(dynamic_margin, device=embeddings.device, dtype=embeddings.dtype))
            target_logits = cosine * cos_m - sine * sin_m

        logits = one_hot * target_logits + (1.0 - one_hot) * cosine
        return logits * self.scale


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    distances = torch.cdist(embeddings, embeddings, p=2)
    loss_terms: List[torch.Tensor] = []
    for index in range(embeddings.size(0)):
        positive_mask = labels == labels[index]
        negative_mask = labels != labels[index]
        positive_mask[index] = False
        if positive_mask.sum() == 0 or negative_mask.sum() == 0:
            continue
        hardest_positive = distances[index][positive_mask].max()
        hardest_negative = distances[index][negative_mask].min()
        loss_terms.append(F.relu(hardest_positive - hardest_negative + margin))
    if not loss_terms:
        return embeddings.sum() * 0.0
    return torch.stack(loss_terms).mean()


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast_kwargs(device: torch.device, enabled: bool) -> Dict[str, object]:
    return {"device_type": device.type, "enabled": enabled and device.type == "cuda"}


def _effective_num_workers(requested: int) -> int:
    if requested <= 0:
        return 0
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 2
    recommended = max(1, min(requested, available))
    if requested > recommended:
        print(
            f"[veripet] reducing num_workers from {requested} to {recommended} "
            f"based on current runtime capacity"
        )
    return recommended


def _loader_kwargs(batch_size: int, num_workers: int, shuffle: bool, drop_last: bool = False) -> Dict[str, object]:
    num_workers = _effective_num_workers(num_workers)
    kwargs: Dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
    return kwargs


def _log_header(title: str, payload: Dict[str, object]) -> None:
    print(f"\n[veripet] {title}")
    for key, value in payload.items():
        print(f"  - {key}: {value}")


def _plot_history(history: Sequence[Dict[str, float]], metric_keys: Sequence[str], output_path: Path) -> None:
    if not history:
        return
    fig, axes = plt.subplots(1, len(metric_keys), figsize=(6 * len(metric_keys), 4))
    if len(metric_keys) == 1:
        axes = [axes]
    epochs = [row["epoch"] for row in history]
    for axis, key in zip(axes, metric_keys):
        axis.plot(epochs, [row[key] for row in history], linewidth=2)
        axis.set_title(key.replace("_", " ").title())
        axis.set_xlabel("Epoch")
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str], output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(cm, cmap="Blues")
    axis.set_title("Confusion Matrix")
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    if len(labels) <= 30:
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=90, fontsize=8)
        axis.set_yticks(range(len(labels)))
        axis.set_yticklabels(labels, fontsize=8)
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_classification_workflow(
    *,
    project_root: Path,
    drive_root: Path,
    species: str,
    backbone_name: str,
    experiment_fraction: float,
    batch_size: int,
    use_amp: bool,
    num_workers: int,
    seed: int = 42,
    epochs: int = 12,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    input_size: int = 224,
    cache_images: bool = False,
) -> Dict[str, object]:
    set_seed(seed)
    device = _device()
    started_at = time.time()
    paths = PathsConfig(
        project_root=project_root,
        drive_root=drive_root,
        species=species,  # type: ignore[arg-type]
        task="classification",
        experiment_name=f"colab_{slugify(backbone_name)}_{int(round(experiment_fraction * 100)):03d}pct",
    )
    paths.ensure_tree()
    results_dir = ensure_dir(paths.results_dir())

    manifest_path = paths.annotations_dir() / "cat_breed_classification_manifest.csv"
    manifest_rows = read_csv_rows(manifest_path)
    train_rows = [row for row in manifest_rows if row["split"] == "train"]
    val_rows = [row for row in manifest_rows if row["split"] == "val"]
    test_rows = [row for row in manifest_rows if row["split"] == "test"]
    train_rows = filter_rows_by_fraction(train_rows, key="breed", fraction=experiment_fraction, seed=seed)

    image_root = pick_existing_dir(
        [
            paths.images_dir(),
            drive_root / "raw_ingest" / "cat_breed_dataset" / "CatBreedsRefined-v2",
        ],
        "classification image root",
    )
    breeds = sorted({row["breed"] for row in train_rows + val_rows + test_rows})
    label_to_idx = {breed: index for index, breed in enumerate(breeds)}
    idx_to_label = {index: breed for breed, index in label_to_idx.items()}
    _log_header(
        "classification setup",
        {
            "species": species,
            "backbone": backbone_name,
            "device": device,
            "manifest_path": manifest_path,
            "image_root": image_root,
            "experiment_fraction": experiment_fraction,
            "epochs": epochs,
            "batch_size": batch_size,
            "requested_num_workers": num_workers,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "test_rows": len(test_rows),
            "num_classes": len(label_to_idx),
        },
    )

    transforms_by_split = build_classification_transforms(input_size)
    train_dataset = ClassificationImageDataset(
        train_rows,
        image_root=image_root,
        label_to_idx=label_to_idx,
        transform=transforms_by_split["train"],
        cache_images=cache_images,
    )
    val_dataset = ClassificationImageDataset(
        val_rows,
        image_root=image_root,
        label_to_idx=label_to_idx,
        transform=transforms_by_split["eval"],
        cache_images=cache_images,
    )
    test_dataset = ClassificationImageDataset(
        test_rows,
        image_root=image_root,
        label_to_idx=label_to_idx,
        transform=transforms_by_split["eval"],
        cache_images=cache_images,
    )

    train_loader = DataLoader(
        train_dataset,
        collate_fn=_collate_classification_batch,
        **_loader_kwargs(batch_size, num_workers, shuffle=True, drop_last=True),
    )
    eval_batch_size = max(batch_size, 128)
    val_loader = DataLoader(
        val_dataset,
        collate_fn=_collate_classification_batch,
        **_loader_kwargs(eval_batch_size, num_workers, shuffle=False),
    )
    test_loader = DataLoader(
        test_dataset,
        collate_fn=_collate_classification_batch,
        **_loader_kwargs(eval_batch_size, num_workers, shuffle=False),
    )

    model = create_classifier_model(backbone_name, num_classes=len(label_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp and device.type == "cuda")

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_acc = -1.0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        epoch_started_at = time.time()
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        train_bar = tqdm(train_loader, desc=f"[classification] epoch {epoch}/{epochs} train", leave=False)
        for batch in train_bar:
            if batch is None:
                continue
            images, labels, _batch_rows = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(**_autocast_kwargs(device, use_amp)):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += loss.item() * images.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_count += images.size(0)
            train_bar.set_postfix(
                loss=f"{train_loss_sum / max(train_count, 1):.4f}",
                acc=f"{train_correct / max(train_count, 1):.4f}",
            )

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"[classification] epoch {epoch}/{epochs} val", leave=False)
            for batch in val_bar:
                if batch is None:
                    continue
                images, labels, _batch_rows = batch
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast(**_autocast_kwargs(device, use_amp)):
                    logits = model(images)
                    loss = criterion(logits, labels)
                val_loss_sum += loss.item() * images.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_count += images.size(0)
                val_bar.set_postfix(
                    loss=f"{val_loss_sum / max(val_count, 1):.4f}",
                    acc=f"{val_correct / max(val_count, 1):.4f}",
                )

        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_count, 1),
            "train_accuracy": train_correct / max(train_count, 1),
            "val_loss": val_loss_sum / max(val_count, 1),
            "val_accuracy": val_correct / max(val_count, 1),
        }
        history.append(row)
        if row["val_accuracy"] > best_val_acc:
            best_val_acc = row["val_accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_marker = " best"
        else:
            best_marker = ""
        print(
            "[classification] "
            f"epoch {epoch:02d}/{epochs} "
            f"train_loss={row['train_loss']:.4f} "
            f"train_acc={row['train_accuracy']:.4f} "
            f"val_loss={row['val_loss']:.4f} "
            f"val_acc={row['val_accuracy']:.4f} "
            f"elapsed={time.time() - epoch_started_at:.1f}s{best_marker}"
        )
        scheduler.step()

    if best_state is None:
        raise RuntimeError("Classification training did not produce a checkpoint.")
    model.load_state_dict(best_state)

    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[List[float]] = []
    all_eval_rows: List[Dict[str, str]] = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            if batch is None:
                continue
            images, labels, batch_rows = batch
            images = images.to(device, non_blocking=True)
            with autocast(**_autocast_kwargs(device, use_amp)):
                logits = model(images)
            probs = logits.softmax(dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())
            all_eval_rows.extend(batch_rows)

    if not all_labels:
        raise RuntimeError("Classification evaluation did not find any readable test images.")

    report_dict = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(label_to_idx))),
        target_names=[idx_to_label[i] for i in range(len(label_to_idx))],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(label_to_idx))))

    artifact_dir = ensure_dir(paths.artifacts_dir())
    checkpoint_path = artifact_dir / "best_classifier.pt"
    torch.save(
        {
            "backbone": backbone_name,
            "num_classes": len(label_to_idx),
            "state_dict": model.state_dict(),
            "label_to_idx": label_to_idx,
        },
        checkpoint_path,
    )
    history_rows = [dict(row) for row in history]
    save_csv(history_rows, results_dir / "training_history.csv")

    per_breed_rows = []
    for breed in [idx_to_label[i] for i in range(len(label_to_idx))]:
        metrics = report_dict[breed]
        per_breed_rows.append(
            {
                "breed": breed,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1-score"],
                "support": int(metrics["support"]),
            }
        )
    save_csv(per_breed_rows, results_dir / "classification_report.csv")
    pd.DataFrame(cm, index=[idx_to_label[i] for i in range(len(label_to_idx))], columns=[idx_to_label[i] for i in range(len(label_to_idx))]).to_csv(
        results_dir / "confusion_matrix.csv"
    )
    _plot_history(history_rows, ["train_loss", "val_loss", "train_accuracy", "val_accuracy"], results_dir / "training_curves.png")
    _plot_confusion_matrix(cm, [idx_to_label[i] for i in range(len(label_to_idx))], results_dir / "confusion_matrix.png")

    sample_predictions = []
    for row, pred_idx, probs in zip(all_eval_rows[:64], all_preds[:64], all_probs[:64]):
        sample_predictions.append(
            {
                "filename": row["filename"],
                "true_breed": row["breed"],
                "pred_breed": idx_to_label[pred_idx],
                "pred_confidence": float(max(probs)),
            }
        )
    save_csv(sample_predictions, results_dir / "sample_predictions.csv")

    summary = {
        "species": species,
        "task": "classification",
        "backbone": backbone_name,
        "experiment_fraction": experiment_fraction,
        "seed": seed,
        "device": str(device),
        "manifest_path": str(manifest_path),
        "image_root": str(image_root),
        "checkpoint_path": str(checkpoint_path),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "num_classes": len(label_to_idx),
        "best_val_accuracy": best_val_acc,
        "test_accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
        "results_dir": str(results_dir),
        "elapsed_seconds": round(time.time() - started_at, 1),
    }
    save_json(summary, results_dir / "summary.json")
    _log_header("classification complete", summary)
    return summary


@dataclass(frozen=True)
class VerificationExperimentConfig:
    backbone: str
    head: str
    loss: str
    seed: int
    sample_name: str
    experiment_fraction: float
    batch_size: int
    use_amp: bool
    num_workers: int
    input_size: int = 224
    embedding_dim: int = 512
    epochs: int = 12
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4

    @property
    def experiment_name(self) -> str:
        return (
            f"{slugify(self.backbone)}__{slugify(self.head)}__{slugify(self.loss)}__"
            f"seed{self.seed}__{slugify(self.sample_name)}"
        )


def _build_verification_head(loss_name: str, embedding_dim: int, num_classes: int) -> Optional[nn.Module]:
    normalized = loss_name.lower()
    if normalized == "softmax":
        return SoftmaxHead(embedding_dim=embedding_dim, num_classes=num_classes)
    if normalized == "arcface":
        return MarginHead(embedding_dim=embedding_dim, num_classes=num_classes, mode="arcface")
    if normalized == "cosface":
        return MarginHead(embedding_dim=embedding_dim, num_classes=num_classes, margin=0.35, mode="cosface")
    if normalized == "adaface":
        return MarginHead(embedding_dim=embedding_dim, num_classes=num_classes, margin=0.4, mode="adaface")
    if normalized == "tripletmarginloss":
        return None
    raise ValueError(f"Unsupported verification loss: {loss_name}")


def _train_verification_epoch(
    model: EmbeddingModel,
    head: Optional[nn.Module],
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    loss_name: str,
) -> Dict[str, float]:
    model.train()
    if head is not None:
        head.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_count = 0
    correct = 0
    classified = 0
    train_bar = tqdm(train_loader, desc=f"[verification:{loss_name}] train", leave=False)
    for images, labels in train_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(**_autocast_kwargs(device, use_amp)):
            embeddings = model(images)
            if loss_name.lower() == "tripletmarginloss":
                loss = batch_hard_triplet_loss(embeddings, labels, margin=0.2)
                logits = None
            else:
                assert head is not None
                logits = head(embeddings, labels) if not isinstance(head, SoftmaxHead) else head(embeddings)
                loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + (list(head.parameters()) if head is not None else []),
            max_norm=5.0,
        )
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)
        total_count += images.size(0)
        if logits is not None:
            correct += (logits.argmax(dim=1) == labels).sum().item()
            classified += images.size(0)
        train_bar.set_postfix(
            loss=f"{total_loss / max(total_count, 1):.4f}",
            acc=f"{correct / max(classified, 1):.4f}" if classified else "n/a",
        )
    return {
        "train_loss": total_loss / max(total_count, 1),
        "train_accuracy": correct / max(classified, 1) if classified else 0.0,
    }


def _score_verification_pairs(
    model: EmbeddingModel,
    pairs_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> List[Dict[str, object]]:
    model.eval()
    scored_rows: List[Dict[str, object]] = []
    with torch.no_grad():
        for batch in pairs_loader:
            if batch is None:
                continue
            image1, image2, batch_labels, batch_rows = batch
            image1 = image1.to(device, non_blocking=True)
            image2 = image2.to(device, non_blocking=True)
            with autocast(**_autocast_kwargs(device, use_amp)):
                emb1 = model(image1)
                emb2 = model(image2)
                sims = F.cosine_similarity(emb1, emb2, dim=1)
            for row, score, label in zip(batch_rows, sims.detach().cpu().numpy().tolist(), batch_labels.numpy().tolist()):
                payload = dict(row)
                payload["label"] = int(label)
                payload["score"] = float(score)
                scored_rows.append(payload)
    return scored_rows


def run_single_verification_experiment(
    *,
    project_root: Path,
    drive_root: Path,
    species: str,
    config: VerificationExperimentConfig,
    sample_manifest_path: Path,
    val_pairs_path: Path,
    test_pairs_path: Path,
    verification_image_root: Path,
) -> Dict[str, object]:
    set_seed(config.seed)
    device = _device()
    started_at = time.time()
    paths = PathsConfig(
        project_root=project_root,
        drive_root=drive_root,
        species=species,  # type: ignore[arg-type]
        task="verification",
        experiment_name=config.experiment_name,
    )
    paths.ensure_tree()
    results_dir = ensure_dir(paths.results_dir())

    sample_rows = read_csv_rows(sample_manifest_path)
    train_rows = [row for row in sample_rows if row.get("split") == "train"]
    train_rows = filter_rows_by_fraction(train_rows, key="label", fraction=config.experiment_fraction, seed=config.seed)
    val_pair_rows = read_csv_rows(val_pairs_path)
    test_pair_rows = read_csv_rows(test_pairs_path)

    label_to_idx = {label: index for index, label in enumerate(sorted({row["label"] for row in train_rows}))}
    _log_header(
        "verification setup",
        {
            "experiment_name": config.experiment_name,
            "backbone": config.backbone,
            "head": config.head,
            "loss": config.loss,
            "seed": config.seed,
            "device": device,
            "sample_manifest_path": sample_manifest_path,
            "verification_image_root": verification_image_root,
            "train_rows": len(train_rows),
            "train_identities": len(label_to_idx),
            "val_pairs": len(val_pair_rows),
            "test_pairs": len(test_pair_rows),
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "requested_num_workers": config.num_workers,
        },
    )
    transforms_by_split = build_verification_transforms(config.input_size)
    train_dataset = VerificationTrainDataset(
        train_rows,
        image_root=verification_image_root,
        label_to_idx=label_to_idx,
        transform=transforms_by_split["train"],
    )
    val_dataset = VerificationPairsDataset(val_pair_rows, image_root=verification_image_root, transform=transforms_by_split["eval"])
    test_dataset = VerificationPairsDataset(test_pair_rows, image_root=verification_image_root, transform=transforms_by_split["eval"])

    train_loader = DataLoader(
        train_dataset,
        **_loader_kwargs(config.batch_size, config.num_workers, shuffle=True, drop_last=True),
    )
    eval_batch_size = max(config.batch_size, 128)
    val_loader = DataLoader(
        val_dataset,
        collate_fn=_collate_verification_pairs,
        **_loader_kwargs(eval_batch_size, config.num_workers, shuffle=False),
    )
    test_loader = DataLoader(
        test_dataset,
        collate_fn=_collate_verification_pairs,
        **_loader_kwargs(eval_batch_size, config.num_workers, shuffle=False),
    )

    model = EmbeddingModel(config.backbone, embedding_dim=config.embedding_dim).to(device)
    head = _build_verification_head(config.loss, config.embedding_dim, num_classes=len(label_to_idx))
    if head is not None:
        head = head.to(device)
    parameters = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=config.use_amp and device.type == "cuda")

    history: List[Dict[str, float]] = []
    best_auc = -1.0
    best_state: Optional[Dict[str, object]] = None
    artifact_dir = ensure_dir(paths.artifacts_dir())

    for epoch in range(1, config.epochs + 1):
        epoch_started_at = time.time()
        row = {"epoch": epoch}
        row.update(
            _train_verification_epoch(
                model=model,
                head=head,
                train_loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=config.use_amp,
                loss_name=config.loss,
            )
        )
        val_scored_rows = _score_verification_pairs(model, val_loader, device, config.use_amp)
        if not val_scored_rows:
            raise RuntimeError("No readable verification validation pairs remained after lazy image skipping.")
        calibration = calibrate_threshold(
            [int(item["label"]) for item in val_scored_rows],
            [float(item["score"]) for item in val_scored_rows],
            strategy="youden",
        )
        evaluation = evaluate_verification_predictions(val_scored_rows, threshold=calibration.threshold)
        row["val_auc"] = evaluation.metrics["auc"]
        row["val_accuracy"] = evaluation.metrics["accuracy"]
        row["val_threshold"] = calibration.threshold
        history.append(row)
        if row["val_auc"] > best_auc:
            best_auc = row["val_auc"]
            best_state = {
                "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "head": {key: value.detach().cpu().clone() for key, value in head.state_dict().items()} if head is not None else None,
                "threshold": calibration.threshold,
                "epoch": epoch,
            }
            best_marker = " best"
        else:
            best_marker = ""
        print(
            "[verification] "
            f"{config.experiment_name} "
            f"epoch {epoch:02d}/{config.epochs} "
            f"train_loss={row['train_loss']:.4f} "
            f"train_acc={row['train_accuracy']:.4f} "
            f"val_auc={row['val_auc']:.4f} "
            f"val_acc={row['val_accuracy']:.4f} "
            f"threshold={row['val_threshold']:.4f} "
            f"elapsed={time.time() - epoch_started_at:.1f}s{best_marker}"
        )
        scheduler.step()

    if best_state is None:
        raise RuntimeError("Verification training did not produce a checkpoint.")
    model.load_state_dict(best_state["model"])  # type: ignore[arg-type]
    if head is not None and best_state["head"] is not None:
        head.load_state_dict(best_state["head"])  # type: ignore[arg-type]

    val_scored_rows = _score_verification_pairs(model, val_loader, device, config.use_amp)
    test_scored_rows = _score_verification_pairs(model, test_loader, device, config.use_amp)
    if not val_scored_rows:
        raise RuntimeError("No readable verification validation pairs remained after lazy image skipping.")
    if not test_scored_rows:
        raise RuntimeError("No readable verification test pairs remained after lazy image skipping.")
    threshold = float(best_state["threshold"])
    val_eval = evaluate_verification_predictions(val_scored_rows, threshold=threshold)
    test_eval = evaluate_verification_predictions(test_scored_rows, threshold=threshold)
    fpr, tpr, roc_thresholds = roc_curve(
        [int(row["label"]) for row in test_scored_rows],
        [float(row["score"]) for row in test_scored_rows],
    )

    torch.save(
        {
            "config": config.__dict__,
            "model_state_dict": model.state_dict(),
            "head_state_dict": head.state_dict() if head is not None else None,
            "threshold": threshold,
            "label_to_idx": label_to_idx,
        },
        artifact_dir / "best_verifier.pt",
    )
    save_csv(history, results_dir / "training_history.csv")
    save_csv(val_scored_rows, results_dir / "verification_val_scored.csv")
    save_csv(test_scored_rows, results_dir / "verification_test_scored.csv")
    _plot_history(history, ["train_loss", "train_accuracy", "val_auc", "val_accuracy"], results_dir / "training_curves.png")

    fig, axis = plt.subplots(figsize=(6, 5))
    axis.plot(fpr, tpr, linewidth=2, label=f"AUC={test_eval.metrics['auc']:.4f}")
    axis.plot([0, 1], [0, 1], "k--", alpha=0.3)
    axis.set_title("Verification ROC")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "species": species,
        "task": "verification",
        "experiment_name": config.experiment_name,
        "backbone": config.backbone,
        "head": config.head,
        "loss": config.loss,
        "seed": config.seed,
        "sample_name": config.sample_name,
        "experiment_fraction": config.experiment_fraction,
        "device": str(device),
        "train_rows": len(train_rows),
        "train_identities": len(label_to_idx),
        "val_pairs": len(val_pair_rows),
        "test_pairs": len(test_pair_rows),
        "threshold": threshold,
        "val_metrics": val_eval.metrics,
        "test_metrics": test_eval.metrics,
        "results_dir": str(results_dir),
        "elapsed_seconds": round(time.time() - started_at, 1),
    }
    save_json(summary, results_dir / "summary.json")
    _log_header(
        "verification complete",
        {
            "experiment_name": summary["experiment_name"],
            "threshold": summary["threshold"],
            "val_auc": summary["val_metrics"]["auc"],
            "test_auc": summary["test_metrics"]["auc"],
            "test_accuracy": summary["test_metrics"]["accuracy"],
            "results_dir": summary["results_dir"],
            "elapsed_seconds": summary["elapsed_seconds"],
        },
    )
    return {
        **summary,
        "val_scored_rows": val_scored_rows,
        "test_scored_rows": test_scored_rows,
        "history": history,
    }


def run_verification_workflow(
    *,
    project_root: Path,
    drive_root: Path,
    species: str,
    run_name: str = "baseline",
    pairing_profile: str,
    experiment_fraction: float,
    batch_size: int,
    use_amp: bool,
    num_workers: int,
    experiments: Sequence[Tuple[str, str, str]],
    backbones: Sequence[str],
    losses: Sequence[str],
    seeds: Sequence[int],
    group_by: Sequence[str],
    epochs: int = 12,
) -> Dict[str, object]:
    sample_name_by_profile = {
        "raw": "sample_10pct_identity",
        "strict": "sample_10pct_identity_strict_breeds",
        "capped_mixed": "sample_10pct_identity_capped_mixed",
    }
    sample_name = sample_name_by_profile[pairing_profile]
    base_paths = PathsConfig(
        project_root=project_root,
        drive_root=drive_root,
        species=species,  # type: ignore[arg-type]
        task="verification",
        experiment_name=run_name,
    )
    sample_manifest_path = base_paths.manifests_dir() / f"{sample_name}.csv"
    sample_dir = base_paths.split_dir() / sample_name
    val_pairs_path = sample_dir / "verification_val_pairs.csv"
    test_pairs_path = sample_dir / "verification_test_pairs.csv"
    verification_image_root = pick_existing_dir(
        [
            base_paths.research_root() / "images_sample" / "local_10pct_identity",
            base_paths.images_dir(),
            drive_root / "raw_ingest" / "petface_cats" / "images",
        ],
        "verification image root",
    )

    run_specs: List[VerificationExperimentConfig] = []
    for backbone in backbones:
        for loss in losses:
            for seed in seeds:
                run_specs.append(
                    VerificationExperimentConfig(
                        backbone=backbone,
                        head=loss if loss != "TripletMarginLoss" else "EmbeddingOnly",
                        loss=loss,
                        seed=seed,
                        sample_name=sample_name,
                        experiment_fraction=experiment_fraction,
                        batch_size=batch_size,
                        use_amp=use_amp,
                        num_workers=num_workers,
                        epochs=epochs,
                    )
                )
    for backbone, head, loss in experiments:
        for seed in seeds:
            run_specs.append(
                VerificationExperimentConfig(
                    backbone=backbone,
                    head=head,
                    loss=loss,
                    seed=seed,
                    sample_name=sample_name,
                    experiment_fraction=experiment_fraction,
                    batch_size=batch_size,
                    use_amp=use_amp,
                    num_workers=num_workers,
                    epochs=epochs,
                )
            )

    deduped: Dict[str, VerificationExperimentConfig] = {spec.experiment_name: spec for spec in run_specs}
    print(f"[veripet] verification sweep has {len(deduped)} experiments")
    results: List[Dict[str, object]] = []
    for spec in deduped.values():
        results.append(
            run_single_verification_experiment(
                project_root=project_root,
                drive_root=drive_root,
                species=species,
                config=spec,
                sample_manifest_path=sample_manifest_path,
                val_pairs_path=val_pairs_path,
                test_pairs_path=test_pairs_path,
                verification_image_root=verification_image_root,
            )
        )

    leaderboard_rows: List[Dict[str, object]] = []
    for result in results:
        row = {
            "experiment_name": result["experiment_name"],
            "backbone": result["backbone"],
            "head": result["head"],
            "loss": result["loss"],
            "seed": result["seed"],
            "threshold": result["threshold"],
            "val_auc": result["val_metrics"]["auc"],
            "val_accuracy": result["val_metrics"]["accuracy"],
            "test_auc": result["test_metrics"]["auc"],
            "test_accuracy": result["test_metrics"]["accuracy"],
            "test_f1": result["test_metrics"]["f1"],
            "test_eer": result["test_metrics"]["eer"],
            "tar_at_far_1pct": result["test_metrics"]["tar_at_far_1pct"],
            "tar_at_far_0_1pct": result["test_metrics"]["tar_at_far_0_1pct"],
            "negative_same_breed_accuracy": result["test_metrics"].get("negative_same_breed_accuracy", 0.0),
            "negative_diff_breed_accuracy": result["test_metrics"].get("negative_diff_breed_accuracy", 0.0),
            "positive_accuracy": result["test_metrics"].get("positive_accuracy", 0.0),
        }
        leaderboard_rows.append(row)

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(["test_auc", "test_accuracy"], ascending=False)
    aggregate = leaderboard.groupby(list(group_by), dropna=False).agg(
        test_auc_mean=("test_auc", "mean"),
        test_auc_std=("test_auc", "std"),
        test_accuracy_mean=("test_accuracy", "mean"),
        test_f1_mean=("test_f1", "mean"),
        threshold_mean=("threshold", "mean"),
        runs=("experiment_name", "count"),
    ).reset_index()

    summary_root = ensure_dir(base_paths.results_dir())
    export_root = ensure_dir(sample_dir / "scored_exports" / run_name)
    leaderboard.to_csv(summary_root / "verification_leaderboard.csv", index=False)
    aggregate.to_csv(summary_root / "verification_aggregate.csv", index=False)

    best_row = leaderboard.iloc[0].to_dict()
    best_result = next(result for result in results if result["experiment_name"] == best_row["experiment_name"])
    save_csv(best_result["val_scored_rows"], export_root / "verification_val_scored.csv")
    save_csv(best_result["test_scored_rows"], export_root / "verification_test_scored.csv")
    save_json(
        {
            "run_name": run_name,
            "sample_name": sample_name,
            "best_experiment_name": best_result["experiment_name"],
            "threshold": best_result["threshold"],
            "val_metrics": best_result["val_metrics"],
            "test_metrics": best_result["test_metrics"],
        },
        export_root / "verification_thresholds.json",
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    top_k = leaderboard.head(min(10, len(leaderboard)))
    axes[0].barh(top_k["experiment_name"][::-1], top_k["test_auc"][::-1])
    axes[0].set_title("Top Experiments by Test AUC")
    axes[0].set_xlabel("AUC")
    axes[1].barh(top_k["experiment_name"][::-1], top_k["test_accuracy"][::-1])
    axes[1].set_title("Top Experiments by Test Accuracy")
    axes[1].set_xlabel("Accuracy")
    fig.tight_layout()
    fig.savefig(summary_root / "verification_grade.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    final_summary = {
        "species": species,
        "task": "verification",
        "sample_name": sample_name,
        "sample_dir": str(sample_dir),
        "verification_image_root": str(verification_image_root),
        "run_name": run_name,
        "num_experiments": len(results),
        "best_experiment_name": best_result["experiment_name"],
        "best_test_auc": best_result["test_metrics"]["auc"],
        "best_test_accuracy": best_result["test_metrics"]["accuracy"],
        "leaderboard_csv": str(summary_root / "verification_leaderboard.csv"),
        "aggregate_csv": str(summary_root / "verification_aggregate.csv"),
        "best_val_scores_csv": str(export_root / "verification_val_scored.csv"),
        "best_test_scores_csv": str(export_root / "verification_test_scored.csv"),
        "thresholds_json": str(export_root / "verification_thresholds.json"),
    }
    save_json(final_summary, summary_root / "verification_summary.json")
    return final_summary
