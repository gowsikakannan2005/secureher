"""Load class label order from trained model metadata."""

import os

from config import GENDER_CLASS_LABELS

DEFAULT_MODEL_PATH = os.path.join(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
    "models",
    "gender_mobilenetv2.keras",
)


def get_class_labels():
    mapping_path = DEFAULT_MODEL_PATH + ".classes.txt"
    if not os.path.exists(mapping_path):
        return GENDER_CLASS_LABELS

    labels = []
    with open(mapping_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                _, name = line.split(":", 1)
                labels.append(name.capitalize())
    if len(labels) == 2:
        return tuple(labels)
    return GENDER_CLASS_LABELS
