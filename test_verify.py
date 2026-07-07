"""Verification script for SecureHer with MobileNetV2 gender classifier."""

import os
import sys
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(__file__))

from analytics.demo_data import get_demo_incidents
from analytics.threat_engine import ThreatEngine
from config import (
    GENDER_CONF_THRESHOLD,
    GENDER_INTERVAL,
    GENDER_MODEL_PATH,
    MIN_BBOX_AREA,
    YOLO_CONF,
    YOLO_IOU,
    YOLO_INTERVAL,
)
from database import db
from detection.person_detector import PersonDetector
from utils.audio_alerts import AudioAlertManager
from utils.generate_audio import ensure_alert_assets
from utils.inference_worker import InferenceWorker

RESULTS = []


def record(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    RESULTS.append({"test": name, "status": status, "detail": detail})
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def test_config():
    record("YOLO conf=0.35", YOLO_CONF == 0.35)
    record("YOLO IoU=0.45", YOLO_IOU == 0.45)
    record("YOLO interval=3", YOLO_INTERVAL == 3)
    record("Gender interval=10", GENDER_INTERVAL == 10)
    record("Gender conf threshold=0.60", GENDER_CONF_THRESHOLD == 0.60)
    record("Min bbox area=3000", MIN_BBOX_AREA == 3000)


def test_model_exists():
    path = os.path.join(os.path.dirname(__file__), GENDER_MODEL_PATH)
    record("Gender model file", os.path.exists(path), path)


def test_detection():
    det = PersonDetector()
    frame = np.random.randint(0, 255, (270, 480, 3), dtype=np.uint8)
    _, persons = det.detect_and_track(frame)
    record("PersonDetector", isinstance(persons, list), f"{len(persons)} detections")


def test_gender_classifier():
    from detection.gender_classifier import GenderClassifier, _extract_head_crop

    frame = np.random.randint(50, 200, (270, 480, 3), dtype=np.uint8)
    crop = _extract_head_crop(frame, [100, 50, 200, 250])
    record("Head crop extraction", crop is not None and crop.size > 0, f"shape={crop.shape}")

    clf = GenderClassifier()
    results, debug = clf.process_batch(
        frame,
        [{"id": 1, "bbox": [100, 50, 200, 250]}],
        1,
    )
    record("MobileNet classifier no-crash", 1 in results and "gender" in results[1])
    record("Returns valid label", results[1]["gender"] in ("Male", "Female", "Unknown"))


def test_threat_scenarios():
    te = ThreatEngine(demo_mode=True)
    lone = te.analyze([{"id": 1, "bbox": [100, 100, 200, 300], "gender": "Female"}])
    record("Lone woman alert", "Lone Woman Detected" in lone["alerts"])
    surrounded = te.analyze([
        {"id": 1, "bbox": [100, 100, 200, 300], "gender": "Female"},
        {"id": 2, "bbox": [110, 110, 210, 310], "gender": "Male"},
        {"id": 3, "bbox": [120, 120, 220, 320], "gender": "Male"},
        {"id": 4, "bbox": [130, 130, 230, 330], "gender": "Male"},
    ])
    record("Woman surrounded alert", any("surrounded" in a.lower() for a in surrounded["alerts"]))


def test_audio():
    ensure_alert_assets()
    am = AudioAlertManager(enabled=True)
    am.check_and_play(["Lone Woman Detected"])
    time.sleep(0.3)
    ts, _ = am.get_last_alert_display()
    record("Audio alert", ts != "None", f"backend={am._backend}")


def test_inference_worker():
    from detection.gender_classifier import GenderClassifier

    det = PersonDetector()
    clf = GenderClassifier()
    te = ThreatEngine(demo_mode=True)
    worker = InferenceWorker(det, clf, te)
    worker.start()

    frames = 30
    t0 = time.time()
    for i in range(1, frames + 1):
        frame = np.random.randint(0, 255, (270, 480, 3), dtype=np.uint8)
        worker.submit_frame(frame, i)
        time.sleep(0.02)

    time.sleep(1.5)
    _, genders, _, threat, _ = worker.get_results()
    worker.stop()
    avg_fps = frames / (time.time() - t0)
    record("InferenceWorker", "threat_score" in threat, f"avg_fps={avg_fps:.1f}")
    return avg_fps, genders


def test_demo_and_db():
    record("Demo incidents", len(get_demo_incidents()) >= 5)
    db.init_db()
    df = db.get_alerts_df()
    record("SQLite", isinstance(df, type(get_demo_incidents())))


def generate_report(avg_fps, genders):
    passed = sum(1 for r in RESULTS if r["status"] == "PASS")
    unknown_pct = 100.0
    if genders:
        unknown_pct = sum(1 for g in genders.values() if g.get("gender") == "Unknown") / len(genders) * 100

    report = f"""# SecureHer — Final Testing Report (MobileNetV2 Gender)

Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}

## Summary
- **Tests Passed:** {passed}/{len(RESULTS)}
- **Average FPS:** {avg_fps:.1f}
- **CPU:** {psutil.cpu_percent()}%
- **Memory:** {psutil.virtual_memory().percent}%
- **Unknown % (benchmark):** {unknown_pct:.1f}%

## Gender Classifier
- **Engine:** MobileNetV2 (TensorFlow/Keras)
- **Input:** Upper 45% head crop, 224×224
- **Confidence threshold:** 0.60
- **Temporal:** Majority vote (10) + lock (5 consecutive → 100 frames)
- **Logs:** logs/gender.log
- **Debug crops:** debug_faces/

## Models (unchanged)
- YOLOv8n — person detection
- ByteTrack — tracking
- MobileNetV2 — gender classification (replaced InsightFace)

## Test Results
"""
    for r in RESULTS:
        report += f"- [{r['status']}] {r['test']}"
        if r["detail"]:
            report += f" — {r['detail']}"
        report += "\n"

    path = os.path.join(os.path.dirname(__file__), "FINAL_TESTING_REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport: {path}")


if __name__ == "__main__":
    from models.setup_gender_model import setup
    setup()
    test_config()
    test_model_exists()
    test_detection()
    test_gender_classifier()
    test_threat_scenarios()
    test_audio()
    avg_fps, genders = test_inference_worker()
    test_demo_and_db()
    generate_report(avg_fps, genders)
    if any(r["status"] == "FAIL" for r in RESULTS):
        sys.exit(1)
    print(f"\nAll {len(RESULTS)} tests passed.")
