#!/usr/bin/env python3
"""Prepare local research assets from raw_ingest for Colab workflows."""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from veripet.research.config import PathsConfig
from veripet.research.ingest import (
    build_petface_identity_manifest,
    build_petface_identity_manifest_from_txt,
    build_petface_verification_manifest,
    discover_cat_breed_folder_dataset,
    stratified_classification_split,
)
from veripet.research.io import save_csv, save_json
from veripet.research.pair_mining import (
    build_balanced_pairs_for_split_rows,
    build_pairs_for_split_rows,
    pair_records_to_rows,
)
from veripet.research.sampling import SampleBundle, build_local_sample_bundle
from veripet.research.taxonomy import BreedTaxonomy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".", type=Path)
    parser.add_argument("--local-sample-fraction", default=0.10, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument(
        "--materialize-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
    )
    parser.add_argument("--balanced-pairs", action="store_true")
    parser.add_argument("--sample-name", default="sample_10pct_identity")
    parser.add_argument(
        "--pair-exclude-breed",
        action="append",
        default=[],
        help="Exact breed labels to exclude from breed-aware pair generation.",
    )
    parser.add_argument(
        "--pair-exclude-suffix",
        action="append",
        default=[],
        help="Breed suffixes to exclude from breed-aware pair generation, e.g. ' Mix'.",
    )
    parser.add_argument(
        "--pair-cap-breed",
        action="append",
        default=[],
        help="Breed labels to cap in the pairing subset.",
    )
    parser.add_argument(
        "--pair-cap-mode",
        choices=("match-largest-other",),
        default="match-largest-other",
    )
    return parser.parse_args()


def _resolve_source_path(src_root: Path, filename: str) -> Path:
    direct = src_root / filename
    if direct.exists():
        return direct
    nested = src_root / "cat" / filename
    if nested.exists():
        return nested
    raise FileNotFoundError(f"Could not resolve source path for {filename} under {src_root}")


def _materialize_relative_files(
    rows: Sequence[Dict[str, str]], src_root: Path, dst_root: Path, mode: str
) -> int:
    created = 0
    seen = set()
    for row in rows:
        filename = row["filename"]
        if filename in seen:
            continue
        seen.add(filename)
        src = _resolve_source_path(src_root, filename)
        dst = dst_root / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            continue
        if mode == "hardlink":
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)
        created += 1
    return created


def _save_split_manifests(rows: Sequence[Dict[str, str]], output_dir: Path) -> Dict[str, int]:
    split_rows: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        split_rows.setdefault(row["split"], []).append(row)
    counts = {}
    for split_name, items in split_rows.items():
        save_csv(items, output_dir / f"{split_name}_manifest.csv")
        counts[split_name] = len(items)
    return counts


def _filter_rows(rows: Sequence[Dict[str, str]], split_name: str) -> List[Dict[str, str]]:
    return [row for row in rows if row["split"] == split_name]


def _filter_rows_for_pairing(
    rows: Sequence[Dict[str, str]],
    excluded_breeds: set[str],
    excluded_suffixes: Sequence[str],
) -> List[Dict[str, str]]:
    filtered: List[Dict[str, str]] = []
    for row in rows:
        breed = row["breed"]
        if breed in excluded_breeds:
            continue
        if any(breed.endswith(suffix) for suffix in excluded_suffixes):
            continue
        filtered.append(row)
    return filtered


def _cap_rows_by_breed_identity(
    rows: Sequence[Dict[str, str]],
    capped_breeds: Sequence[str],
    seed: int,
    split_column: str = "split",
) -> List[Dict[str, str]]:
    if not capped_breeds:
        return list(rows)

    rng = random.Random(seed)
    capped_set = set(capped_breeds)
    output: List[Dict[str, str]] = []
    by_split: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        by_split.setdefault(row[split_column], []).append(row)

    for split_name, split_rows in by_split.items():
        by_breed: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
        for row in split_rows:
            by_breed.setdefault(row["breed"], {}).setdefault(row["id"], []).append(row)

        other_breed_sizes = [
            len(identity_rows)
            for breed, identity_rows in by_breed.items()
            if breed not in capped_set
        ]
        identity_cap = max(other_breed_sizes) if other_breed_sizes else 0

        for breed, by_identity in by_breed.items():
            identity_ids = sorted(by_identity.keys())
            if breed in capped_set and identity_cap > 0 and len(identity_ids) > identity_cap:
                rng.shuffle(identity_ids)
                identity_ids = sorted(identity_ids[:identity_cap])
            for identity in identity_ids:
                output.extend(by_identity[identity])

    output.sort(key=lambda row: (row.get(split_column, ""), row["breed"], row["id"], row["filename"]))
    return output


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    taxonomy = BreedTaxonomy.from_csv(
        project_root / "references/cat_breed_taxonomy/cat_breed_aliases.csv"
    )

    petface_annotations = project_root / "data/raw_ingest/petface_cats/annotations/cat.csv"
    petface_train_csv = project_root / "data/raw_ingest/petface_cats/splits/train.csv"
    petface_val_txt = project_root / "data/raw_ingest/petface_cats/splits/val.txt"
    petface_test_txt = project_root / "data/raw_ingest/petface_cats/splits/test.txt"
    petface_verification_csv = (
        project_root / "data/raw_ingest/petface_cats/splits/verification.csv"
    )
    petface_image_root = project_root / "data/raw_ingest/petface_cats/images"
    cat_breed_root = project_root / "data/raw_ingest/cat_breed_dataset/CatBreedsRefined-v2"

    verification_paths = PathsConfig(
        project_root=project_root,
        species="cat",
        task="verification",
        experiment_name="local_10pct",
    )
    classification_paths = PathsConfig(
        project_root=project_root,
        species="cat",
        task="classification",
        experiment_name="cat_breeds_refined_v2",
    )
    verification_paths.ensure_tree()
    classification_paths.ensure_tree()

    petface_train_rows = build_petface_identity_manifest(
        petface_train_csv, petface_annotations, taxonomy=None, split_name="train"
    )
    petface_val_rows = build_petface_identity_manifest_from_txt(
        petface_val_txt, petface_annotations, taxonomy=None, split_name="verification_val"
    )
    petface_test_rows = build_petface_identity_manifest_from_txt(
        petface_test_txt, petface_annotations, taxonomy=None, split_name="verification_test"
    )
    full_petface_manifest = petface_train_rows + petface_val_rows + petface_test_rows
    raw_verification_pairs = build_petface_verification_manifest(
        petface_verification_csv, petface_annotations, taxonomy=None
    )

    save_csv(
        full_petface_manifest,
        verification_paths.annotations_dir() / "petface_cats_identity_manifest_full.csv",
    )
    save_csv(
        raw_verification_pairs,
        verification_paths.annotations_dir() / "petface_cats_verification_pairs_raw.csv",
    )

    sample_bundle: SampleBundle = build_local_sample_bundle(
        full_petface_manifest,
        local_identity_fraction=args.local_sample_fraction,
        experiment_identity_fraction=1.0,
        min_images_per_identity=1,
        seed=args.seed,
        split_column="split",
    )
    sample_rows = sample_bundle.rows
    sample_manifest_path = verification_paths.manifests_dir() / f"{args.sample_name}.csv"
    save_csv(sample_rows, sample_manifest_path)

    split_sample_dir = verification_paths.split_dir() / args.sample_name
    split_counts = _save_split_manifests(sample_rows, split_sample_dir)
    pairing_excluded_breeds = set(args.pair_exclude_breed)
    pairing_excluded_suffixes = list(args.pair_exclude_suffix)
    pairing_rows = _filter_rows_for_pairing(
        sample_rows,
        excluded_breeds=pairing_excluded_breeds,
        excluded_suffixes=pairing_excluded_suffixes,
    )
    pairing_rows = _cap_rows_by_breed_identity(
        pairing_rows,
        capped_breeds=args.pair_cap_breed,
        seed=args.seed,
    )
    pairing_split_counts = _save_split_manifests(
        pairing_rows,
        split_sample_dir / "pairing_subset",
    )
    if args.balanced_pairs:
        val_pairs = build_balanced_pairs_for_split_rows(
            _filter_rows(pairing_rows, "verification_val"),
            seed=args.seed,
            excluded_breeds=pairing_excluded_breeds | {"breed_unknown", ""},
        )
        test_pairs = build_balanced_pairs_for_split_rows(
            _filter_rows(pairing_rows, "verification_test"),
            seed=args.seed,
            excluded_breeds=pairing_excluded_breeds | {"breed_unknown", ""},
        )
    else:
        val_pairs = build_pairs_for_split_rows(
            _filter_rows(pairing_rows, "verification_val"), negatives_per_positive=2, seed=args.seed
        )
        test_pairs = build_pairs_for_split_rows(
            _filter_rows(pairing_rows, "verification_test"), negatives_per_positive=2, seed=args.seed
        )
    save_csv(
        pair_records_to_rows(val_pairs),
        split_sample_dir / "verification_val_pairs.csv",
    )
    save_csv(
        pair_records_to_rows(test_pairs),
        split_sample_dir / "verification_test_pairs.csv",
    )

    copied_verification_images = 0
    if args.copy_images or args.materialize_mode == "hardlink":
        copied_verification_images = _materialize_relative_files(
            sample_rows,
            petface_image_root,
            verification_paths.research_root() / "images_sample" / "local_10pct_identity",
            args.materialize_mode,
        )

    # Preserve the original CatBreedsRefined-v2 folder labels for classification.
    # Collapsing unmapped breeds into breed_unknown distorts the breed task.
    cat_breed_rows = discover_cat_breed_folder_dataset(cat_breed_root, taxonomy=None)
    cat_breed_manifest = stratified_classification_split(cat_breed_rows, seed=args.seed)
    save_csv(
        cat_breed_manifest,
        classification_paths.annotations_dir() / "cat_breed_classification_manifest.csv",
    )
    save_csv(
        cat_breed_rows,
        classification_paths.manifests_dir() / "cat_breed_images_raw_manifest.csv",
    )

    copied_classification_images = 0
    if args.copy_images or args.materialize_mode == "hardlink":
        copied_classification_images = _materialize_relative_files(
            cat_breed_rows,
            cat_breed_root,
            classification_paths.images_dir(),
            args.materialize_mode,
        )

    summary = {
        "seed": args.seed,
        "local_sample_fraction": args.local_sample_fraction,
        "sample_name": args.sample_name,
        "petface_full_rows": len(full_petface_manifest),
        "petface_sample_rows": len(sample_rows),
        "petface_sample_identities": sample_bundle.identity_count,
        "petface_sample_split_counts": split_counts,
        "petface_pairing_subset_rows": len(pairing_rows),
        "petface_pairing_subset_split_counts": pairing_split_counts,
        "petface_sample_val_pairs": len(val_pairs),
        "petface_sample_test_pairs": len(test_pairs),
        "balanced_pairs": args.balanced_pairs,
        "pair_exclude_breed": sorted(pairing_excluded_breeds),
        "pair_exclude_suffix": pairing_excluded_suffixes,
        "pair_cap_breed": sorted(args.pair_cap_breed),
        "pair_cap_mode": args.pair_cap_mode if args.pair_cap_breed else None,
        "petface_sample_effective_fraction": sample_bundle.identity_fraction,
        "petface_verification_images_copied": copied_verification_images,
        "cat_breed_rows": len(cat_breed_rows),
        "cat_breed_images_copied": copied_classification_images,
    }
    save_json(summary, verification_paths.manifests_dir() / f"{args.sample_name}_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
