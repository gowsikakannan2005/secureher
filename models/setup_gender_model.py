"""Download or prepare MobileNetV2 gender model weights."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gender_model_loader import DEFAULT_MODEL_PATH

TRAINED_MARKER = DEFAULT_MODEL_PATH + ".trained"


def _download_pretrained():
    """Download SynthAIzer gender-detection Keras model from HuggingFace."""
    try:
        from huggingface_hub import hf_hub_download

        print("Downloading pretrained gender model from HuggingFace...")
        path = hf_hub_download(
            repo_id="SynthAIzer/gender-detection",
            filename="gender_detection_model.keras",
            local_dir=os.path.dirname(DEFAULT_MODEL_PATH),
            local_dir_use_symlinks=False,
        )
        if os.path.abspath(path) != os.path.abspath(DEFAULT_MODEL_PATH):
            import shutil
            shutil.copy2(path, DEFAULT_MODEL_PATH)
        print(f"Downloaded: {DEFAULT_MODEL_PATH}")
        return True
    except Exception as exc:
        print(f"HuggingFace download failed: {exc}")
        return False


def setup(force_train=False):
    os.makedirs(os.path.dirname(DEFAULT_MODEL_PATH), exist_ok=True)

    if not force_train and os.path.exists(TRAINED_MARKER) and os.path.exists(DEFAULT_MODEL_PATH):
        print(f"Gender model ready: {DEFAULT_MODEL_PATH}")
        return DEFAULT_MODEL_PATH

    if not force_train and _download_pretrained():
        with open(TRAINED_MARKER, "w", encoding="utf-8") as f:
            f.write("huggingface_pretrained\n")
        return DEFAULT_MODEL_PATH

    print("Training MobileNetV2 on local gender dataset...")
    from models.train_gender_model import train
    path = train()
    with open(TRAINED_MARKER, "w", encoding="utf-8") as f:
        f.write("local_trained\n")
    return path


if __name__ == "__main__":
    setup(force_train="--train" in sys.argv)
