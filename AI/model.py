from __future__ import annotations
from pathlib import Path
import json
import tensorflow as tf
from .config import SETTINGS, Settings, ensure_directories

def build_model(num_classes: int, settings: Settings = SETTINGS) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*settings.image_size, 3), name="image")
    backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_tensor=inputs, include_preprocessing=False)
    backbone.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(backbone.output)
    x = tf.keras.layers.BatchNormalization(name="classifier_batch_norm")(x)
    x = tf.keras.layers.Dropout(0.35, name="classifier_dropout")(x)
    x = tf.keras.layers.Dense(256, activation="swish", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="classifier_dense")(x)
    x = tf.keras.layers.Dropout(0.25, name="classifier_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="disease_output")(x)
    return tf.keras.Model(inputs, outputs, name="agrivision_efficientnetb0")

def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    optimizer = tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-5)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top_3_accuracy")])
    return model

def unfreeze_last_layers(model: tf.keras.Model, count: int = 30) -> None:
    backbone = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model) and layer.name.startswith("efficientnet"))
    backbone.trainable = True
    for layer in backbone.layers[:-count]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

def save_model_metadata(model: tf.keras.Model, class_names: list[str], settings: Settings = SETTINGS) -> None:
    ensure_directories(settings)
    settings.model_path.parent.mkdir(parents=True, exist_ok=True)
    (settings.class_names_path).write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    with settings.summary_path.open("w", encoding="utf-8") as stream:
        model.summary(print_fn=lambda line: stream.write(line + "\n"))
