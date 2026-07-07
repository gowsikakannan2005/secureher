import cv2
import time
import os
import sys
import numpy as np
import psutil

from database import db
from detection.person_detector import PersonDetector
from detection.gender_classifier import GenderClassifier
from analytics.threat_engine import ThreatEngine

def run_test():
    db.init_db()
    
    # Threading Optimization
    cv2.setNumThreads(os.cpu_count() or 4)
    
    detector = PersonDetector()
    classifier = GenderClassifier()
    threat_engine = ThreatEngine(demo_mode=False)
    
    # Warm Up
    dummy = np.zeros((480, 270, 3), dtype=np.uint8)
    detector.detect_and_track(dummy)

    cap = cv2.VideoCapture("sample_videos/test.mp4")
    
    frame_count = 0
    start_time = time.time()
    
    cached_genders = {}
    cached_tracked_persons = []
    cached_processed_frame = None
    known_count = 0
    total_persons = 0
    
    yolo_interval = 3
    iface_interval = 15
    threat_interval = 5

    while cap.isOpened() and frame_count < 100:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Resize to Fast Demo Mode resolution
        frame = cv2.resize(frame, (480, 270))
        
        # YOLO Skip Logic
        if frame_count % yolo_interval == 0 or frame_count == 1:
            processed_frame, tracked_persons = detector.detect_and_track(frame)
            
            filtered_persons = []
            for p in tracked_persons:
                w = p['bbox'][2] - p['bbox'][0]
                h = p['bbox'][3] - p['bbox'][1]
                if w * h >= 5000:
                    filtered_persons.append(p)
                    
            tracked_persons = filtered_persons[:3]
            cached_tracked_persons = tracked_persons
            cached_processed_frame = processed_frame
        else:
            tracked_persons = cached_tracked_persons
            processed_frame = frame
            
        total_persons += len(tracked_persons)
        
        # Gender Classification Skip Logic
        if frame_count % iface_interval == 0 or frame_count == 1:
            cached_genders, cached_debug_info = classifier.process_batch(processed_frame, tracked_persons, frame_count)
            
        persons_with_gender = []
        for p in tracked_persons:
            pid = p['id']
            gender_data = cached_genders.get(pid, {"gender": "Unknown", "confidence": 0.0})
            
            p['gender'] = gender_data['gender']
            p['gender_conf'] = gender_data['confidence']
            persons_with_gender.append(p)
            
            if p['gender'] != "Unknown":
                known_count += 1
            
        # Threat Skip Logic
        if frame_count % threat_interval == 0 or frame_count == 1:
            analysis_res = threat_engine.analyze(persons_with_gender)

    end_time = time.time()
    total_time = end_time - start_time
    fps = frame_count / total_time
    success_rate = (known_count / total_persons * 100) if total_persons > 0 else 0
    
    print(f"Processed {frame_count} frames in {total_time:.2f} seconds.")
    print(f"Fast Demo Mode Average FPS: {fps:.2f}")
    print(f"CPU Usage: {psutil.cpu_percent()}%")
    print(f"Memory Usage: {psutil.virtual_memory().percent}%")

if __name__ == "__main__":
    try:
        run_test()
    except Exception as e:
        import traceback
        traceback.print_exc()
