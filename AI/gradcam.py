from __future__ import annotations
from pathlib import Path
import cv2, numpy as np, tensorflow as tf
from PIL import Image

def last_convolutional_layer(model: tf.keras.Model) -> tf.keras.layers.Layer:
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            return layer
    raise ValueError("No convolutional feature layer was found in the model")

def generate_gradcam(model: tf.keras.Model, image: Image.Image, class_index: int, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_layer = last_convolutional_layer(model)
    grad_model = tf.keras.models.Model(model.inputs, [feature_layer.output, model.output])
    array = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    with tf.GradientTape() as tape:
        features, predictions = grad_model(np.expand_dims(array, axis=0))
        score = predictions[:, class_index]
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2))[0]
    heatmap = tf.maximum(tf.reduce_sum(features[0] * weights, axis=-1), 0)
    heatmap /= tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    heatmap = cv2.resize((heatmap.numpy() * 255).astype(np.uint8), image.size)
    colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    base = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), cv2.addWeighted(base, 0.6, colored, 0.4, 0))
    return output_path
