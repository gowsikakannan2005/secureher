"""Centralized configuration for SecureHer detection and performance tuning."""

# YOLO detection thresholds
YOLO_CONF = 0.35
YOLO_IOU = 0.45

# Minimum bounding box area (pixels²) — ignore tiny detections
MIN_BBOX_AREA = 3000

# Temporal smoothing window for bounding boxes
BBOX_SMOOTHING_WINDOW = 5

# Frame skip intervals
YOLO_INTERVAL = 3
GENDER_INTERVAL = 10
THREAT_INTERVAL = 5
UI_INTERVAL = 3

# MobileNetV2 gender classification
GENDER_CONF_THRESHOLD = 0.60
GENDER_HISTORY_LEN = 10
GENDER_LOCK_CONSECUTIVE = 5
GENDER_LOCK_FRAMES = 100
GENDER_UNLOCK_DELTA = 0.25
GENDER_UNKNOWN_CARRY_FRAMES = 20
HEAD_CROP_RATIO = 0.45
GENDER_INPUT_SIZE = (160, 160)  # default; overridden from loaded model shape
# Model output order: index 0, index 1
GENDER_CLASS_LABELS = ("Female", "Male")

# Track ID stabilization
TRACK_IOU_REMAP_THRESHOLD = 0.5
TRACK_LOST_MAX_FRAMES = 10

# Audio alert cooldown (seconds per alert type)
ALERT_COOLDOWN_SECONDS = 15

# Performance limits
MAX_PERSONS = 10
RESOLUTION = (640, 360)
FAST_DEMO_RESOLUTION = (480, 270)

# Debug head crop limit
MAX_DEBUG_FACE_CROPS = 100

# Fallback FPS when source FPS is unavailable (webcam)
DEFAULT_FPS = 30.0

# Gender model path (relative to project root)
GENDER_MODEL_PATH = "models/gender_mobilenetv2.keras"
