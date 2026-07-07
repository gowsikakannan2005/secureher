"""MobileNetV2-based gender classifier for tracked YOLO persons."""

import logging
import os
from collections import Counter, deque

import cv2
import numpy as np

from config import (
    GENDER_CLASS_LABELS,
    GENDER_CONF_THRESHOLD,
    GENDER_HISTORY_LEN,
    GENDER_INPUT_SIZE,
    GENDER_LOCK_CONSECUTIVE,
    GENDER_LOCK_FRAMES,
    GENDER_MODEL_PATH,
    GENDER_UNKNOWN_CARRY_FRAMES,
    GENDER_UNLOCK_DELTA,
    HEAD_CROP_RATIO,
    MAX_DEBUG_FACE_CROPS,
)
from models.gender_model_loader import load_gender_model

os.makedirs("logs", exist_ok=True)
os.makedirs("debug_faces", exist_ok=True)

_gender_log = logging.FileHandler("logs/gender.log", encoding="utf-8")
_gender_log.setLevel(logging.INFO)
_gender_log.setFormatter(
    logging.Formatter("%(asctime)s %(levelname)s %(message)s")
)
logger = logging.getLogger("gender")
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(_gender_log)


def _extract_head_crop(frame, bbox):
    """Upper 45% of person bounding box — head/shoulder region."""
    h_frame, w_frame = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_frame, x2), min(h_frame, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    height = y2 - y1
    head_y2 = y1 + max(1, int(height * HEAD_CROP_RATIO))
    crop = frame[y1:head_y2, x1:x2]
    return crop if crop.size > 0 else None


def _preprocess_crop(crop, input_size):
    """Resize and normalize for MobileNet gender model."""
    resized = cv2.resize(crop, input_size)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = rgb / 255.0
    return np.expand_dims(rgb, axis=0)


class GenderClassifier:
    def __init__(self, model_path=None):
        from models.class_labels import get_class_labels

        self.class_labels = get_class_labels()
        self.model = load_gender_model(model_path or GENDER_MODEL_PATH)
        shape = self.model.input_shape
        if shape and len(shape) == 4:
            self.input_size = (int(shape[2]), int(shape[1]))
        else:
            self.input_size = GENDER_INPUT_SIZE
        self.binary_output = self.model.output_shape[-1] == 1
        self.prediction_history = {}
        self.debug_dir = "debug_faces"
        self.debug_count = 0
        self.max_debug = MAX_DEBUG_FACE_CROPS

    def _init_track(self, pid, frame_no):
        if pid not in self.prediction_history:
            self.prediction_history[pid] = {
                "history": deque(maxlen=GENDER_HISTORY_LEN),
                "consecutive": deque(maxlen=GENDER_LOCK_CONSECUTIVE),
                "locked_gender": None,
                "locked_conf": 0.0,
                "lock_expiry_frame": 0,
                "last_seen_frame": frame_no,
                "last_pred": ("Unknown", 0.0),
            }

    def _save_crop(self, crop, track_id, frame_no):
        if self.debug_count >= self.max_debug or crop is None or crop.size == 0:
            return
        path = os.path.join(
            self.debug_dir,
            f"track_{track_id}_frame_{frame_no}.jpg",
        )
        try:
            cv2.imwrite(path, crop)
            self.debug_count += 1
        except Exception as exc:
            logger.error("Failed to save head crop track %s: %s", track_id, exc)

    def _predict_single(self, crop):
        """Run MobileNet inference; return (gender, confidence) or Unknown."""
        try:
            batch = _preprocess_crop(crop, self.input_size)
            out = self.model.predict(batch, verbose=0)

            if self.binary_output:
                prob_male = float(out.reshape(-1)[0])
                prob_female = 1.0 - prob_male
                conf = max(prob_male, prob_female)
                if conf < GENDER_CONF_THRESHOLD:
                    return "Unknown", conf
                return ("Male", prob_male) if prob_male >= prob_female else ("Female", prob_female)

            probs = out[0]
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            if conf < GENDER_CONF_THRESHOLD:
                return "Unknown", conf
            label = self.class_labels[idx] if idx < len(self.class_labels) else "Unknown"
            if label.lower() == "male":
                label = "Male"
            elif label.lower() == "female":
                label = "Female"
            return label, conf
        except Exception as exc:
            logger.error("MobileNet prediction failed: %s", exc)
            return "Unknown", 0.0

    def _apply_temporal(self, tracked_persons, raw_results, frame_no):
        final = {}
        for p in tracked_persons:
            pid = p["id"]
            gender = raw_results[pid]["gender"]
            conf = raw_results[pid]["confidence"]
            hist = self.prediction_history[pid]

            if gender == "Unknown":
                if frame_no - hist["last_seen_frame"] <= GENDER_UNKNOWN_CARRY_FRAMES:
                    gender, conf = hist["last_pred"]
            else:
                hist["last_seen_frame"] = frame_no
                hist["history"].append(gender)
                hist["consecutive"].append(gender)

            locked = hist["locked_gender"]
            if locked and frame_no <= hist["lock_expiry_frame"]:
                if gender != "Unknown" and gender != locked and conf > hist["locked_conf"] + GENDER_UNLOCK_DELTA:
                    hist["locked_gender"] = gender
                    hist["locked_conf"] = conf
                    hist["lock_expiry_frame"] = frame_no + GENDER_LOCK_FRAMES
                else:
                    gender, conf = locked, max(conf, hist["locked_conf"])
            elif (
                len(hist["consecutive"]) == GENDER_LOCK_CONSECUTIVE
                and len(set(hist["consecutive"])) == 1
                and gender != "Unknown"
            ):
                hist["locked_gender"] = gender
                hist["locked_conf"] = conf
                hist["lock_expiry_frame"] = frame_no + GENDER_LOCK_FRAMES

            if hist["locked_gender"] is None and hist["history"]:
                gender = Counter(hist["history"]).most_common(1)[0][0]
                conf = max(conf, 0.5)

            hist["last_pred"] = (gender, conf)
            final[pid] = {"gender": gender, "confidence": conf}

        return final

    def process_batch(self, frame, tracked_persons, frame_no):
        """
        Classify gender for each tracked person using upper-body head crop + MobileNetV2.
        Returns (results_dict, debug_info).
        """
        raw_results = {}
        debug_info = {
            "total_faces_detected": 0,
            "matched_faces": 0,
            "unmatched_faces": 0,
            "avg_confidence": 0.0,
            "faces_bboxes": [],
            "logs": [],
        }

        for p in tracked_persons:
            pid = p["id"]
            raw_results[pid] = {"gender": "Unknown", "confidence": 0.0}
            self._init_track(pid, frame_no)

        if not tracked_persons:
            return raw_results, debug_info

        total_conf = 0.0
        classified = 0

        for p in tracked_persons:
            pid = p["id"]
            try:
                crop = _extract_head_crop(frame, p["bbox"])
                if crop is None:
                    debug_info["unmatched_faces"] += 1
                    continue

                ch, cw = crop.shape[:2]
                if ch < 20 or cw < 20:
                    continue

                debug_info["total_faces_detected"] += 1
                self._save_crop(crop, pid, frame_no)

                gender, conf = self._predict_single(crop)
                raw_results[pid] = {"gender": gender, "confidence": conf}

                if gender != "Unknown":
                    debug_info["matched_faces"] += 1
                    classified += 1
                    total_conf += conf

                log_line = f"Track {pid}: Gender={gender}, Conf={conf:.2f}"
                debug_info["logs"].append(log_line)
                logger.info("Frame %d | %s", frame_no, log_line)

            except Exception as exc:
                logger.error("Frame %d track %s error: %s", frame_no, pid, exc)
                raw_results[pid] = {"gender": "Unknown", "confidence": 0.0}

        if classified > 0:
            debug_info["avg_confidence"] = total_conf / classified

        final = self._apply_temporal(tracked_persons, raw_results, frame_no)
        return final, debug_info
