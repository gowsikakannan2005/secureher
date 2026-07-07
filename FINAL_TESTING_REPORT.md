# SecureHer — Final Testing Report (MobileNetV2 Gender)

Generated: 2026-06-22 15:37:19

## Summary
- **Tests Passed:** 17/17
- **Average FPS:** 13.9
- **CPU:** 69.5%
- **Memory:** 92.0%
- **Unknown % (benchmark):** 100.0%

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
- [PASS] YOLO conf=0.35
- [PASS] YOLO IoU=0.45
- [PASS] YOLO interval=3
- [PASS] Gender interval=10
- [PASS] Gender conf threshold=0.60
- [PASS] Min bbox area=3000
- [PASS] Gender model file — C:\Users\gowsi\Desktop\secureher\models/gender_mobilenetv2.keras
- [PASS] PersonDetector — 0 detections
- [PASS] Head crop extraction — shape=(90, 100, 3)
- [PASS] MobileNet classifier no-crash
- [PASS] Returns valid label
- [PASS] Lone woman alert
- [PASS] Woman surrounded alert
- [PASS] Audio alert — backend=pygame
- [PASS] InferenceWorker — avg_fps=13.9
- [PASS] Demo incidents
- [PASS] SQLite
