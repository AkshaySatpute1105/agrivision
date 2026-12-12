from __future__ import annotations
import json, time
from pathlib import Path
import tensorflow as tf
from .config import SETTINGS, Settings, ensure_directories
from .dataset import ImageRecord, prepare_dataset
from .model import build_model, compile_model, save_model_metadata, unfreeze_last_layers
from .utils.logging_config import configure_logging

AUTOTUNE = tf.data.AUTOTUNE
TRAIN_AUGMENTATION = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.12),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomTranslation(height_factor=0.10, width_factor=0.10),
    tf.keras.layers.RandomContrast(0.20),
], name="train_augmentation")

def _load(path: tf.Tensor, label: tf.Tensor, num_classes: int, settings: Settings, augment: bool) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, settings.image_size) / 255.0
    if augment:
        image = TRAIN_AUGMENTATION(image, training=True)
        image = tf.image.random_brightness(image, max_delta=0.15)
        image = tf.image.random_jpeg_quality(tf.cast(tf.clip_by_value(image, 0, 1) * 255, tf.uint8), 85, 100)
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.image.resize_with_crop_or_pad(image, settings.image_size[0] + 12, settings.image_size[1] + 12)
        image = tf.image.random_crop(image, [settings.image_size[0], settings.image_size[1], 3])
    return image, tf.one_hot(label, num_classes)

def _dataset(records: list[ImageRecord], class_names: list[str], settings: Settings, augment: bool) -> tf.data.Dataset:
    label_map = {name: index for index, name in enumerate(class_names)}
    paths = [record.path for record in records]
    labels = [label_map[record.label] for record in records]
    data = tf.data.Dataset.from_tensor_slices((paths, labels))
    data = data.shuffle(len(paths), seed=settings.seed, reshuffle_each_iteration=augment)
    data = data.map(lambda path, label: _load(path, label, len(class_names), settings, augment), num_parallel_calls=AUTOTUNE)
    return data.cache().batch(settings.batch_size).prefetch(AUTOTUNE)

def create_callbacks(settings: Settings, phase: str) -> list[tf.keras.callbacks.Callback]:
    ensure_directories(settings)
    checkpoint = settings.model_path.parent / ("best_model.keras" if phase == "initial" else "model.keras")
    return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1), tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True, verbose=1), tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-8, verbose=1), tf.keras.callbacks.TensorBoard(log_dir=settings.log_dir / phase, histogram_freq=1)]

def _merge_history(*histories: tf.keras.callbacks.History) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for history in histories:
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(float(value) for value in values)
    return merged

def train(settings: Settings = SETTINGS) -> dict[str, list[float]]:
    logger = configure_logging(settings.log_dir)
    ensure_directories(settings)
    logger.info("Training start")
    splits, class_names = prepare_dataset(settings)
    train_ds = _dataset(splits["train"], class_names, settings, augment=True)
    validation_ds = _dataset(splits["validation"], class_names, settings, augment=False)
    model = compile_model(build_model(len(class_names), settings), settings.initial_learning_rate)
    initial = model.fit(train_ds, validation_data=validation_ds, epochs=settings.epochs, callbacks=create_callbacks(settings, "initial"))
    model = tf.keras.models.load_model(settings.model_path.parent / "best_model.keras")
    unfreeze_last_layers(model)
    model = compile_model(model, settings.fine_tune_learning_rate)
    fine_tuned = model.fit(train_ds, validation_data=validation_ds, epochs=settings.fine_tune_epochs, callbacks=create_callbacks(settings, "fine_tune"))
    model.save(settings.model_path)
    history = _merge_history(initial, fine_tuned)
    settings.history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_model_metadata(model, class_names, settings)
    logger.info("Training end; model saved to %s", settings.model_path)
    return history

if __name__ == "__main__":
    train()
