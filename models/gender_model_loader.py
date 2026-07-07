"""Build and load MobileNetV2 gender classification model."""

import logging
import os

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "gender_mobilenetv2.keras")


def build_gender_model(input_shape=(224, 224, 3)):
    """Build MobileNetV2-based 2-class gender classifier."""
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2

    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    base.trainable = False

    x = layers.Dense(128, activation="relu")(base.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(2, activation="softmax", name="gender")(x)

    model = models.Model(inputs=base.input, outputs=outputs, name="gender_mobilenetv2")
    return model


def load_gender_model(model_path=None):
    """Load saved Keras model or build architecture if weights missing."""
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    path = model_path or DEFAULT_MODEL_PATH
    if os.path.exists(path):
        logger.info("Loading gender model from %s", path)
        return tf.keras.models.load_model(path, compile=False)

    logger.warning("Gender weights not found at %s — building fresh MobileNetV2 head", path)
    model = build_gender_model()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    logger.info("Saved baseline model to %s (run models/setup_gender_model.py for pretrained weights)", path)
    return model
