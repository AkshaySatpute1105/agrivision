from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from .config import SETTINGS, Settings, ensure_directories
from .dataset import prepare_dataset
from .training import _dataset

def evaluate(settings: Settings = SETTINGS) -> dict:
    ensure_directories(settings)
    if not settings.model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {settings.model_path}")
    model = tf.keras.models.load_model(settings.model_path)
    splits, class_names = prepare_dataset(settings)
    test_ds = _dataset(splits["test"], class_names, settings, augment=False)
    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = np.concatenate([np.argmax(labels.numpy(), axis=1) for _, labels in test_ds], axis=0)
    labels = list(range(len(class_names)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0)
    reports = {"overall": report}
    crops = sorted({name.split("_", 1)[0].title() for name in class_names})
    for crop in crops:
        crop_indices = [index for index, name in enumerate(class_names) if name.lower().startswith(crop.lower() + "_")]
        mask = np.isin(y_true, crop_indices)
        if mask.any():
            reports[crop.lower()] = classification_report(y_true[mask], y_pred[mask], labels=crop_indices, target_names=[class_names[index] for index in crop_indices], output_dict=True, zero_division=0)
    (settings.output_dir / "classification_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    figure, axis = plt.subplots(figsize=(max(8, len(class_names) * 0.7), max(6, len(class_names) * 0.6)))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=labels), display_labels=class_names).plot(ax=axis, xticks_rotation=45, cmap="Greens", colorbar=False)
    figure.tight_layout(); figure.savefig(settings.output_dir / "confusion_matrix.png", dpi=180); plt.close(figure)
    for crop in crops:
        crop_indices = [index for index, name in enumerate(class_names) if name.lower().startswith(crop.lower() + "_")]
        mask = np.isin(y_true, crop_indices)
        if not mask.any():
            continue
        crop_true = np.array([crop_indices.index(value) for value in y_true[mask]])
        crop_probabilities = probabilities[mask][:, crop_indices]
        crop_pred = np.argmax(crop_probabilities, axis=1)
        crop_report = reports[crop.lower()]
        (settings.output_dir / f"{crop.lower()}_evaluation.json").write_text(json.dumps(crop_report, indent=2), encoding="utf-8")
        figure, axis = plt.subplots(figsize=(8, 5))
        for index, class_name in enumerate([class_names[item] for item in crop_indices]):
            binary_true = (crop_true == index).astype(int)
            if binary_true.sum() and binary_true.sum() < len(binary_true):
                fpr, tpr, _ = roc_curve(binary_true, crop_probabilities[:, index])
                axis.plot(fpr, tpr, label=f"{class_name} (AUC {auc(fpr, tpr):.2f})")
        axis.plot([0, 1], [0, 1], "k--", alpha=0.5); axis.set_title(f"{crop} ROC curves"); axis.set_xlabel("False positive rate"); axis.set_ylabel("True positive rate"); axis.legend(fontsize=8); figure.tight_layout(); figure.savefig(settings.output_dir / f"{crop.lower()}_roc_curves.png", dpi=180); plt.close(figure)
    history_path = settings.history_path
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
            figure, axis = plt.subplots(figsize=(9, 5))
            axis.plot(history.get(metric, []), label="Training")
            axis.plot(history.get(f"val_{metric}", []), label="Validation")
            axis.set_title(f"Training and Validation {title}"); axis.set_xlabel("Epoch"); axis.set_ylabel(title); axis.legend(); figure.tight_layout(); figure.savefig(settings.output_dir / f"{metric}_curves.png", dpi=180); plt.close(figure)
    return {"accuracy": float(report.get("accuracy", 0)), "macro_f1": float(report.get("macro avg", {}).get("f1-score", 0)), "classes": class_names, "crops": crops}

if __name__ == "__main__":
    print(evaluate())
