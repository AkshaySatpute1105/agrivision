from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json, random
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import SETTINGS, Settings, ensure_directories

@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: str
    crop: str
    digest: str

def _crop_from_parts(path: Path, root: Path, settings: Settings) -> str | None:
    parts = [part.lower() for part in path.relative_to(root).parts]
    for part in parts:
        for crop in settings.allowed_crops:
            if part == crop.lower() or part.startswith(f"{crop.lower()}___"):
                return crop.title()
        if "___" in part:
            candidate = part.split("___", 1)[0].replace("-", "_").strip()
            if candidate.isalpha():
                return candidate.title()
    aliases = dict(settings.source_crop_aliases)
    for part in parts:
        normalized = part.replace("-", "_").replace(" ", "_")
        for source, crop in aliases.items():
            if source in normalized:
                return crop
    if len(parts) > 1 and parts[0] not in {"plantvillage", "splits"}:
        return parts[0].replace("-", "_").replace(" ", "_").title()
    return None

def _label_from_path(path: Path, crop: str) -> str:
    name = path.parent.name.replace("___", "_").replace(" ", "_")
    label = "_".join(segment for segment in name.split("_") if segment).strip().lower()
    crop_prefix = crop.lower() + "_"
    return label if label.startswith(crop_prefix) else crop_prefix + label

def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def discover_records(settings: Settings = SETTINGS) -> list[ImageRecord]:
    if not settings.dataset_root.exists():
        raise FileNotFoundError(f"PlantVillage dataset not found at {settings.dataset_root}")
    records: list[ImageRecord] = []
    seen: set[str] = set()
    for path in sorted(settings.dataset_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in settings.allowed_extensions:
            continue
        crop = _crop_from_parts(path, settings.dataset_root, settings)
        if crop is None:
            continue
        try:
            digest = _digest(path)
            if digest in seen:
                continue
            with path.open("rb") as stream:
                if not stream.read(16):
                    continue
            seen.add(digest)
            records.append(ImageRecord(str(path.resolve()), _label_from_path(path, crop), crop, digest))
        except (OSError, ValueError):
            continue
    if not records:
        raise RuntimeError("No valid crop images were found. Add the supported datasets under AI/dataset/plantvillage or their source folders.")
    return records

def _stratify_key(record: ImageRecord) -> str:
    return f"{record.crop}__{record.label}"

def create_stratified_splits(records: list[ImageRecord], settings: Settings = SETTINGS) -> dict[str, list[ImageRecord]]:
    random.seed(settings.seed)
    frame = pd.DataFrame([record.__dict__ for record in records])
    frame["stratum"] = frame.apply(_stratify_key, axis=1)
    try:
        train, temporary = train_test_split(frame, test_size=settings.validation_split + settings.test_split, random_state=settings.seed, stratify=frame["stratum"])
        relative_test = settings.test_split / (settings.validation_split + settings.test_split)
        validation, test = train_test_split(temporary, test_size=relative_test, random_state=settings.seed, stratify=temporary["stratum"])
    except ValueError:
        train, temporary = train_test_split(frame, test_size=settings.validation_split + settings.test_split, random_state=settings.seed, shuffle=True)
        relative_test = settings.test_split / (settings.validation_split + settings.test_split)
        validation, test = train_test_split(temporary, test_size=relative_test, random_state=settings.seed, shuffle=True)
    return {"train": [ImageRecord(**row) for row in train.drop(columns="stratum").to_dict("records")], "validation": [ImageRecord(**row) for row in validation.drop(columns="stratum").to_dict("records")], "test": [ImageRecord(**row) for row in test.drop(columns="stratum").to_dict("records")]}

def write_manifest(splits: dict[str, list[ImageRecord]], settings: Settings = SETTINGS) -> dict[str, list[str]]:
    ensure_directories(settings)
    class_names = sorted({record.label for records in splits.values() for record in records})
    (settings.output_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    manifest = {name: [asdict(record) for record in records] for name, records in splits.items()}
    (settings.output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {"total_images": sum(len(records) for records in splits.values()), "splits": {name: len(records) for name, records in splits.items()}, "classes": class_names, "crops": {crop: {split: sum(1 for record in records if record.crop == crop) for split, records in splits.items()} for crop in sorted({record.crop for records in splits.values() for record in records})}, "class_distribution": {label: {split: sum(1 for record in records if record.label == label) for split, records in splits.items()} for label in class_names}}
    (settings.output_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {name: [record.label for record in records] for name, records in splits.items()}

def prepare_dataset(settings: Settings = SETTINGS) -> tuple[dict[str, list[ImageRecord]], list[str]]:
    records = discover_records(settings)
    splits = create_stratified_splits(records, settings)
    write_manifest(splits, settings)
    class_names = sorted({record.label for record in records})
    return splits, class_names
