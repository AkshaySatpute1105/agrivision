from pathlib import Path
from dataclasses import dataclass, field
import os

ROOT = Path(__file__).resolve().parent

@dataclass(frozen=True)
class Settings:
    dataset_root: Path = ROOT / "dataset" / "plantvillage"
    split_root: Path = ROOT / "dataset" / "splits"
    model_path: Path = ROOT / "models" / "model.keras"
    class_names_path: Path = ROOT / "models" / "class_names.json"
    history_path: Path = ROOT / "models" / "training_history.json"
    summary_path: Path = ROOT / "models" / "model_summary.txt"
    output_dir: Path = ROOT / "outputs"
    heatmap_dir: Path = ROOT / "outputs" / "heatmaps"
    log_dir: Path = ROOT / "logs"
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    seed: int = 42
    initial_learning_rate: float = 1e-4
    fine_tune_learning_rate: float = 1e-5
    epochs: int = 50
    fine_tune_epochs: int = 20
    validation_split: float = 0.15
    test_split: float = 0.15
    allowed_crops: tuple[str, ...] = ("tomato", "potato", "rice", "wheat", "cotton")
    source_crop_aliases: tuple[tuple[str, str], ...] = (("paddy_doctor", "Rice"), ("paddy", "Rice"), ("wfd2020", "Wheat"), ("wheat_fungi", "Wheat"), ("cotton_plant_disease", "Cotton"), ("cotton_disease", "Cotton"))
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    num_workers: int = 4

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            dataset_root=Path(os.getenv("AGRIVISION_DATASET_ROOT", str(cls.dataset_root))),
            model_path=Path(os.getenv("AGRIVISION_MODEL_PATH", str(cls.model_path))),
            batch_size=int(os.getenv("AGRIVISION_BATCH_SIZE", cls.batch_size)),
            epochs=int(os.getenv("AGRIVISION_EPOCHS", cls.epochs)),
        )

SETTINGS = Settings.from_env()

def ensure_directories(settings: Settings = SETTINGS) -> None:
    for path in (settings.split_root, settings.model_path.parent, settings.output_dir, settings.heatmap_dir, settings.log_dir):
        path.mkdir(parents=True, exist_ok=True)
