"""Optuna search helpers for the cat breed classification Colab flow.

This module is intentionally separate from ``colab_workflows.py`` so the
existing baseline notebook keeps its current behavior. It reuses the same
manifest, datasets, models and output layout, but exposes a small Optuna
objective for the feline breed-classification experiment.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import PathsConfig
from .io import ensure_dir, save_csv, save_json

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _slugify(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


@dataclass(frozen=True)
class ClassificationOptunaConfig:
    project_root: Path
    drive_root: Path
    species: str = "cat"
    backbone_name: str = "convnext_small.fb_in22k_ft_in1k"
    experiment_fraction: float = 1.0
    n_trials: int = 20
    epochs: int = 8
    seed: int = 42
    input_size: int = 224
    num_workers: int = 4
    use_amp: bool = True
    cache_images: bool = False
    study_name: str = "cat_classification_optuna"
    storage: Optional[str] = None
    direction: str = "maximize"
    early_stopping_patience: int = 3
    dry_run: bool = False
    smoke: bool = False
    save_trial_histories: bool = True


def recommended_search_space() -> Dict[str, object]:
    """Return the default search space in a serializable form."""

    return {
        "learning_rate": {"type": "loguniform", "low": 3e-5, "high": 5e-4},
        "weight_decay": {"type": "loguniform", "low": 1e-6, "high": 5e-3},
        "label_smoothing": {"type": "float", "low": 0.0, "high": 0.15, "step": 0.025},
        "dropout": {"type": "float", "low": 0.0, "high": 0.3, "step": 0.05},
        "stochastic_depth": {"type": "float", "low": 0.0, "high": 0.2, "step": 0.05},
        "batch_size": {"type": "categorical", "choices": [32, 48, 64, 96]},
        "crop_scale_min": {"type": "float", "low": 0.65, "high": 0.9, "step": 0.05},
        "color_jitter": {"type": "float", "low": 0.0, "high": 0.3, "step": 0.05},
        "rotation_degrees": {"type": "categorical", "choices": [0, 10, 15]},
        "random_erasing": {"type": "float", "low": 0.0, "high": 0.25, "step": 0.05},
        "scheduler": {"type": "categorical", "choices": ["cosine", "plateau"]},
        "freeze_policy": {
            "type": "categorical",
            "choices": ["none", "head_only_1_epoch", "head_only_2_epochs"],
        },
    }


def _suggest_trial_params(trial: Any) -> Dict[str, object]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 3e-5, 5e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 5e-3, log=True),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.15, step=0.025),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3, step=0.05),
        "stochastic_depth": trial.suggest_float("stochastic_depth", 0.0, 0.2, step=0.05),
        "batch_size": trial.suggest_categorical("batch_size", [32, 48, 64, 96]),
        "crop_scale_min": trial.suggest_float("crop_scale_min", 0.65, 0.9, step=0.05),
        "color_jitter": trial.suggest_float("color_jitter", 0.0, 0.3, step=0.05),
        "rotation_degrees": trial.suggest_categorical("rotation_degrees", [0, 10, 15]),
        "random_erasing": trial.suggest_float("random_erasing", 0.0, 0.25, step=0.05),
        "scheduler": trial.suggest_categorical("scheduler", ["cosine", "plateau"]),
        "freeze_policy": trial.suggest_categorical(
            "freeze_policy",
            ["none", "head_only_1_epoch", "head_only_2_epochs"],
        ),
    }


def _build_tuned_transforms(
    input_size: int,
    crop_scale_min: float,
    color_jitter: float,
    rotation_degrees: int,
    random_erasing: float,
) -> Dict[str, object]:
    from torchvision import transforms

    train_steps: List[object] = [
        transforms.RandomResizedCrop(input_size, scale=(crop_scale_min, 1.0)),
        transforms.RandomHorizontalFlip(),
    ]
    if color_jitter > 0:
        train_steps.append(
            transforms.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
                hue=min(color_jitter / 4.0, 0.08),
            )
        )
    if rotation_degrees > 0:
        train_steps.append(transforms.RandomRotation(rotation_degrees))
    train_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    if random_erasing > 0:
        train_steps.append(
            transforms.RandomErasing(p=random_erasing, scale=(0.02, 0.12), ratio=(0.3, 3.3))
        )

    return {
        "train": transforms.Compose(train_steps),
        "eval": transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
    }


def _classifier_head(model: object, backbone_name: str) -> object:
    if backbone_name == "convnext_small.fb_in22k_ft_in1k":
        return model.classifier
    if backbone_name == "efficientnet_b3.ra2_in1k":
        return model.classifier
    if backbone_name == "swin_tiny_patch4_window7_224":
        return model.head
    if backbone_name == "resnet101.a1_in1k":
        return model.fc
    raise ValueError(f"Unsupported backbone: {backbone_name}")


def _insert_dropout(model: object, backbone_name: str, dropout: float) -> None:
    import torch.nn as nn

    if dropout <= 0:
        return
    if backbone_name == "convnext_small.fb_in22k_ft_in1k":
        model.classifier = nn.Sequential(
            model.classifier[0],
            model.classifier[1],
            nn.Dropout(dropout),
            model.classifier[2],
        )
        return
    if backbone_name == "efficientnet_b3.ra2_in1k":
        model.classifier[0] = nn.Dropout(dropout)
        return
    if backbone_name == "swin_tiny_patch4_window7_224":
        model.head = nn.Sequential(nn.Dropout(dropout), model.head)
        return
    if backbone_name == "resnet101.a1_in1k":
        model.fc = nn.Sequential(nn.Dropout(dropout), model.fc)
        return
    raise ValueError(f"Unsupported backbone: {backbone_name}")


def _set_stochastic_depth(model: object, probability: float) -> None:
    for module in model.modules():
        if module.__class__.__name__ == "StochasticDepth" and hasattr(module, "p"):
            module.p = probability


def _set_head_only_training(model: object, backbone_name: str, head_only: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = not head_only
    if head_only:
        for parameter in _classifier_head(model, backbone_name).parameters():
            parameter.requires_grad = True


def _freeze_warmup_epochs(freeze_policy: str) -> int:
    if freeze_policy == "head_only_1_epoch":
        return 1
    if freeze_policy == "head_only_2_epochs":
        return 2
    return 0


def _load_classification_rows(
    paths: PathsConfig,
    experiment_fraction: float,
    seed: int,
) -> Dict[str, List[Dict[str, str]]]:
    from .colab_workflows import filter_rows_by_fraction, read_csv_rows

    manifest_path = paths.annotations_dir() / "cat_breed_classification_manifest.csv"
    manifest_rows = read_csv_rows(manifest_path)
    train_rows = [row for row in manifest_rows if row["split"] == "train"]
    train_rows = filter_rows_by_fraction(train_rows, key="breed", fraction=experiment_fraction, seed=seed)
    return {
        "train": train_rows,
        "val": [row for row in manifest_rows if row["split"] == "val"],
        "test": [row for row in manifest_rows if row["split"] == "test"],
    }


def _save_history(history: Sequence[Dict[str, object]], output_path: Path) -> None:
    if history:
        save_csv([dict(row) for row in history], output_path)


def _jsonable(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _run_trial(
    trial: Any,
    config: ClassificationOptunaConfig,
    results_dir: Path,
    optuna_module: Any,
) -> float:
    import torch
    import torch.nn as nn
    from torch.amp import GradScaler, autocast
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    from .colab_workflows import (
        ClassificationImageDataset,
        _autocast_kwargs,
        _collate_classification_batch,
        _device,
        _loader_kwargs,
        create_classifier_model,
        pick_existing_dir,
        set_seed,
    )

    set_seed(config.seed + int(trial.number))
    device = _device()
    params = _suggest_trial_params(trial)
    epochs = 1 if config.smoke else config.epochs
    patience = 1 if config.smoke else config.early_stopping_patience
    batch_size = int(params["batch_size"])

    paths = PathsConfig(
        project_root=config.project_root,
        drive_root=config.drive_root,
        species=config.species,  # type: ignore[arg-type]
        task="classification",
        experiment_name=f"optuna_{_slugify(config.backbone_name)}",
    )
    paths.ensure_tree()
    rows = _load_classification_rows(paths, config.experiment_fraction, config.seed)
    image_root = pick_existing_dir(
        [
            paths.images_dir(),
            config.drive_root / "raw_ingest" / "cat_breed_dataset" / "CatBreedsRefined-v2",
        ],
        "classification image root",
    )
    breeds = sorted({row["breed"] for split_rows in rows.values() for row in split_rows})
    label_to_idx = {breed: index for index, breed in enumerate(breeds)}

    tuned_transforms = _build_tuned_transforms(
        input_size=config.input_size,
        crop_scale_min=float(params["crop_scale_min"]),
        color_jitter=float(params["color_jitter"]),
        rotation_degrees=int(params["rotation_degrees"]),
        random_erasing=float(params["random_erasing"]),
    )
    train_dataset = ClassificationImageDataset(
        rows["train"],
        image_root=image_root,
        label_to_idx=label_to_idx,
        transform=tuned_transforms["train"],
        cache_images=config.cache_images,
    )
    val_dataset = ClassificationImageDataset(
        rows["val"],
        image_root=image_root,
        label_to_idx=label_to_idx,
        transform=tuned_transforms["eval"],
        cache_images=config.cache_images,
    )
    train_loader = DataLoader(
        train_dataset,
        collate_fn=_collate_classification_batch,
        **_loader_kwargs(batch_size, config.num_workers, shuffle=True, drop_last=True),
    )
    val_loader = DataLoader(
        val_dataset,
        collate_fn=_collate_classification_batch,
        **_loader_kwargs(max(batch_size, 128), config.num_workers, shuffle=False),
    )

    model = create_classifier_model(config.backbone_name, num_classes=len(label_to_idx))
    _insert_dropout(model, config.backbone_name, float(params["dropout"]))
    _set_stochastic_depth(model, float(params["stochastic_depth"]))
    model = model.to(device)

    freeze_epochs = _freeze_warmup_epochs(str(params["freeze_policy"]))
    _set_head_only_training(model, config.backbone_name, head_only=freeze_epochs > 0)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(params["label_smoothing"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    if params["scheduler"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
    scaler = GradScaler(enabled=config.use_amp and device.type == "cuda")

    best_val_acc = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: List[Dict[str, object]] = []
    for epoch in range(1, epochs + 1):
        if freeze_epochs and epoch == freeze_epochs + 1:
            _set_head_only_training(model, config.backbone_name, head_only=False)

        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        train_bar = tqdm(train_loader, desc=f"[optuna:{trial.number}] epoch {epoch}/{epochs} train", leave=False)
        for batch in train_bar:
            if batch is None:
                continue
            images, labels, _batch_rows = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(**_autocast_kwargs(device, config.use_amp)):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item()) * images.size(0)
            train_correct += int((logits.argmax(dim=1) == labels).sum().item())
            train_count += images.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"[optuna:{trial.number}] epoch {epoch}/{epochs} val", leave=False):
                if batch is None:
                    continue
                images, labels, _batch_rows = batch
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast(**_autocast_kwargs(device, config.use_amp)):
                    logits = model(images)
                    loss = criterion(logits, labels)
                val_loss_sum += float(loss.item()) * images.size(0)
                val_correct += int((logits.argmax(dim=1) == labels).sum().item())
                val_count += images.size(0)

        val_accuracy = val_correct / max(val_count, 1)
        if params["scheduler"] == "plateau":
            scheduler.step(val_accuracy)
        else:
            scheduler.step()

        row = {
            "trial": trial.number,
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_count, 1),
            "train_accuracy": train_correct / max(train_count, 1),
            "val_loss": val_loss_sum / max(val_count, 1),
            "val_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        trial.report(val_accuracy, step=epoch)
        if trial.should_prune():
            _save_history(history, results_dir / f"trial_{trial.number:03d}_history.csv")
            raise optuna_module.TrialPruned()
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(
            "[classification:optuna] "
            f"trial={trial.number:03d} epoch={epoch:02d}/{epochs} "
            f"train_acc={row['train_accuracy']:.4f} val_acc={val_accuracy:.4f} "
            f"best={best_val_acc:.4f}"
        )
        if stale_epochs >= patience:
            break

    trial.set_user_attr("best_epoch", best_epoch)
    trial.set_user_attr("train_rows", len(rows["train"]))
    trial.set_user_attr("val_rows", len(rows["val"]))
    trial.set_user_attr("num_classes", len(label_to_idx))
    if config.save_trial_histories:
        _save_history(history, results_dir / f"trial_{trial.number:03d}_history.csv")
    return best_val_acc


def run_optuna_classification_search(config: ClassificationOptunaConfig) -> Dict[str, object]:
    """Run, or describe, an Optuna search for cat breed classification."""

    if config.species != "cat":
        raise ValueError("Optuna classification search is scoped to species='cat' only.")

    search_space = recommended_search_space()
    paths = PathsConfig(
        project_root=config.project_root,
        drive_root=config.drive_root,
        species=config.species,  # type: ignore[arg-type]
        task="classification",
        experiment_name=f"optuna_{_slugify(config.backbone_name)}",
    )
    results_dir = ensure_dir(paths.results_dir())
    if config.dry_run:
        summary = {
            "mode": "dry_run",
            "config": _jsonable(asdict(config)),
            "search_space": search_space,
            "results_dir": str(results_dir),
        }
        save_json(summary, results_dir / "optuna_dry_run.json")
        return summary

    try:
        import optuna
    except ImportError as exc:
        raise ImportError("Optuna is required for this search. In Colab, run: !pip install -q optuna") from exc

    started_at = time.time()
    sampler = optuna.samplers.TPESampler(seed=config.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=config.study_name,
        storage=config.storage,
        direction=config.direction,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    n_trials = 1 if config.smoke else config.n_trials
    study.optimize(lambda trial: _run_trial(trial, config, results_dir, optuna), n_trials=n_trials)

    trials_df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs"))
    trials_df.to_csv(results_dir / "optuna_trials.csv", index=False)
    best_params = dict(study.best_trial.params)
    best_summary = {
        "mode": "smoke" if config.smoke else "search",
        "study_name": config.study_name,
        "backbone": config.backbone_name,
        "best_value": study.best_value,
        "best_trial": study.best_trial.number,
        "best_params": best_params,
        "best_user_attrs": dict(study.best_trial.user_attrs),
        "search_space": search_space,
        "config": _jsonable(asdict(config)),
        "trials_csv": str(results_dir / "optuna_trials.csv"),
        "results_dir": str(results_dir),
        "elapsed_seconds": round(time.time() - started_at, 1),
    }
    save_json(best_summary, results_dir / "optuna_best_params.json")
    return best_summary
