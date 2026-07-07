import cv2
import os
import numpy as np
from insightface.app import FaceAnalysis

def main():
    print("Initializing InsightFace...")
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=0, det_size=(640, 640))
    
    print("Opening webcam...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
    
    # Warm up camera
    for _ in range(10):
        cap.read()
        
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from webcam.")
        cap.release()
        return
        
    os.makedirs("debug_faces", exist_ok=True)
    cv2.imwrite("debug_faces/raw_webcam_frame.jpg", frame)
    print("Saved raw_webcam_frame.jpg")
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = app.get(frame_rgb)
    
    print(f"\n--- DIAGNOSTICS ---")
    print(f"Number of faces detected: {len(faces)}")
    
    if len(faces) == 0:
        print("Issue: lighting, webcam quality, or InsightFace configuration.")
    
    for i, face in enumerate(faces):
        print(f"\nFace {i}:")
        print(f"Raw attributes: {face}")
        print(f"Gender attribute: {getattr(face, 'gender', 'Not Found')}")
        print(f"Sex attribute: {getattr(face, 'sex', 'Not Found')}")
        print(f"Detection Score: {getattr(face, 'det_score', 'Not Found')}")
        
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox
        
        # Ensure coordinates are within bounds
        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            cv2.imwrite(f"debug_faces/face_{i}.jpg", crop)
            print(f"Saved face_{i}.jpg")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
