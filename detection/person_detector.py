from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    BBOX_SMOOTHING_WINDOW,
    MIN_BBOX_AREA,
    TRACK_IOU_REMAP_THRESHOLD,
    TRACK_LOST_MAX_FRAMES,
    YOLO_CONF,
    YOLO_IOU,
)


def _compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def _bbox_area(bbox):
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])


class PersonDetector:
    def __init__(self, min_area_threshold=MIN_BBOX_AREA):
        self.model = YOLO("yolov8n.pt")
        self.min_area_threshold = min_area_threshold
        self.bbox_history = {}
        self.known_tracks = {}
        self.lost_tracks = {}
        self._frame_idx = 0

    def _nms_filter(self, persons, iou_threshold=YOLO_IOU):
        if not persons:
            return persons
        persons = sorted(persons, key=lambda p: p["confidence"], reverse=True)
        keep = []
        while persons:
            best = persons.pop(0)
            keep.append(best)
            persons = [
                p for p in persons
                if _compute_iou(best["bbox"], p["bbox"]) < iou_threshold
            ]
        return keep

    def _filter_by_area(self, persons):
        return [p for p in persons if _bbox_area(p["bbox"]) >= self.min_area_threshold]

    def _stabilize_track_ids(self, persons):
        """Remap sudden ID changes when bbox overlaps a recently lost track."""
        stabilized = []
        seen_ids = set()

        for p in persons:
            bbox = p["bbox"]
            tid = p["id"]

            if tid not in self.known_tracks:
                for lost_id, (lost_bbox, lost_frame) in list(self.lost_tracks.items()):
                    if self._frame_idx - lost_frame > TRACK_LOST_MAX_FRAMES:
                        del self.lost_tracks[lost_id]
                        continue
                    if _compute_iou(bbox, lost_bbox) >= TRACK_IOU_REMAP_THRESHOLD:
                        tid = lost_id
                        break

            if tid in seen_ids:
                tid = p["id"]
            seen_ids.add(tid)
            p = dict(p)
            p["id"] = tid
            stabilized.append(p)
            self.known_tracks[tid] = bbox

        active_ids = {p["id"] for p in stabilized}
        for tid, bbox in list(self.known_tracks.items()):
            if tid not in active_ids:
                self.lost_tracks[tid] = (bbox, self._frame_idx)
                del self.known_tracks[tid]

        return stabilized

    def _smooth_bbox(self, track_id, bbox):
        if track_id not in self.bbox_history:
            self.bbox_history[track_id] = deque(maxlen=BBOX_SMOOTHING_WINDOW)
        self.bbox_history[track_id].append(bbox)
        history = self.bbox_history[track_id]
        smoothed = np.mean(history, axis=0).tolist()
        return smoothed

    def _prune_stale_history(self, active_ids):
        stale = [tid for tid in self.bbox_history if tid not in active_ids]
        for tid in stale:
            del self.bbox_history[tid]

    def detect_and_track(self, frame):
        self._frame_idx += 1
        tracked_persons = []

        try:
            results = self.model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                verbose=False,
                conf=YOLO_CONF,
                iou=YOLO_IOU,
            )

            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()

                if results[0].boxes.id is not None:
                    track_ids = results[0].boxes.id.int().cpu().tolist()
                    for box, conf, track_id in zip(boxes, confidences, track_ids):
                        tracked_persons.append({
                            "id": track_id,
                            "bbox": box.tolist(),
                            "confidence": float(conf),
                        })

            tracked_persons = self._filter_by_area(tracked_persons)
            tracked_persons = self._nms_filter(tracked_persons)
            tracked_persons = self._stabilize_track_ids(tracked_persons)

            for p in tracked_persons:
                p["bbox"] = self._smooth_bbox(p["id"], p["bbox"])

            active_ids = {p["id"] for p in tracked_persons}
            self._prune_stale_history(active_ids)

        except Exception as exc:
            import logging
            logging.getLogger(__name__).error("PersonDetector error: %s", exc)

        return frame, tracked_persons
