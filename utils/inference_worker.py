"""Background inference worker — runs detection, gender, and threat analysis off the UI thread."""

import copy
import logging
import threading
import time

from config import GENDER_INTERVAL, MAX_PERSONS, THREAT_INTERVAL, YOLO_INTERVAL

logger = logging.getLogger(__name__)

_DEFAULT_THREAT = {
    "threat_score": 0,
    "alerts": [],
    "crowd_density": "Low",
    "counts": {"total": 0, "men": 0, "women": 0, "unknown": 0},
}


class InferenceWorker:
    def __init__(self, detector, classifier, threat_engine, save_debug=False):
        self.detector = detector
        self.classifier = classifier
        self.threat_engine = threat_engine
        self.save_debug = save_debug

        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._latest_frame = None
        self._frame_count = 0

        self.cached_tracked_persons = []
        self.cached_genders = {}
        self.cached_debug_info = {}
        self.cached_threat_res = copy.deepcopy(_DEFAULT_THREAT)
        self.processing_delay = 0.0
        self._last_processed_frame_count = -1

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def submit_frame(self, frame, frame_count):
        with self._lock:
            self._latest_frame = frame.copy()
            self._frame_count = frame_count

    def get_results(self):
        with self._lock:
            return (
                copy.deepcopy(self.cached_tracked_persons),
                copy.deepcopy(self.cached_genders),
                copy.deepcopy(self.cached_debug_info),
                copy.deepcopy(self.cached_threat_res),
                self.processing_delay,
            )

    def _worker_loop(self):
        while self._running:
            with self._lock:
                frame = self._latest_frame
                frame_count = self._frame_count

            if frame is None:
                time.sleep(0.005)
                continue

            if frame_count == self._last_processed_frame_count:
                time.sleep(0.005)
                continue

            start = time.time()
            try:
                self._run_inference(frame, frame_count)
            except Exception as exc:
                logger.error("Inference worker error: %s", exc, exc_info=True)

            delay = time.time() - start
            with self._lock:
                self.processing_delay = delay
                self._last_processed_frame_count = frame_count

            time.sleep(0.001)

    def _run_inference(self, frame, frame_count):
        run_yolo = frame_count % YOLO_INTERVAL == 0 or frame_count == 1
        run_gender = frame_count % GENDER_INTERVAL == 0 or frame_count == 1
        run_threat = frame_count % THREAT_INTERVAL == 0 or frame_count == 1

        with self._lock:
            tracked_persons = copy.deepcopy(self.cached_tracked_persons)
            genders = copy.deepcopy(self.cached_genders)
            debug_info = copy.deepcopy(self.cached_debug_info)
            threat_res = copy.deepcopy(self.cached_threat_res)

        if run_yolo:
            try:
                _, tracked_persons = self.detector.detect_and_track(frame)
                tracked_persons = sorted(
                    tracked_persons,
                    key=lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]),
                    reverse=True,
                )[:MAX_PERSONS]
            except Exception as exc:
                logger.error("YOLO inference failed: %s", exc)

        if run_gender and tracked_persons:
            try:
                genders, debug_info = self.classifier.process_batch(
                    frame, tracked_persons, frame_count
                )
            except Exception as exc:
                logger.error("Gender classification failed: %s", exc)

        persons_with_gender = []
        for p in tracked_persons:
            pid = p["id"]
            gender_data = genders.get(pid, {"gender": "Unknown", "confidence": 0.0})
            entry = dict(p)
            entry["gender"] = gender_data["gender"]
            entry["gender_conf"] = gender_data["confidence"]
            persons_with_gender.append(entry)

        if run_threat:
            try:
                threat_res = self.threat_engine.analyze(persons_with_gender)
            except Exception as exc:
                logger.error("Threat analysis failed: %s", exc)

        with self._lock:
            self.cached_tracked_persons = tracked_persons
            self.cached_genders = genders
            self.cached_debug_info = debug_info
            self.cached_threat_res = threat_res
