import os
import cv2
import sys
from deepface import DeepFace
from insightface.app import FaceAnalysis

def test_insightface():
    debug_dir = "debug_faces"
    if not os.path.exists(debug_dir):
        print(f"Directory {debug_dir} does not exist.")
        return
        
    files = [f for f in os.listdir(debug_dir) if f.endswith('.jpg')]
    if not files:
        print(f"No JPG files found in {debug_dir}.")
        return
        
    test_file = os.path.join(debug_dir, files[-1])
    print(f"Testing InsightFace on: {test_file}")
    
    img = cv2.imread(test_file)
    if img is None:
        print("Failed to read image.")
        return
        
    # RGB Conversion
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=0, det_size=(640, 640))
    
    faces = app.get(img_rgb)
    if len(faces) == 0:
        print("InsightFace: Face detected or not -> NOT DETECTED")
        print("Trying DeepFace fallback...")
        try:
            result = DeepFace.analyze(img, actions=['gender'], enforce_detection=False, silent=True)
            if isinstance(result, list):
                result = result[0]
            if 'gender' in result:
                dominant_gender = max(result['gender'], key=result['gender'].get)
                conf = result['gender'][dominant_gender] / 100.0
                gender = "Female" if dominant_gender == "Woman" else "Male"
                print(f"DeepFace Fallback: Gender -> {gender}")
                print(f"DeepFace Fallback: Confidence -> {conf}")
        except Exception as e:
            print(f"DeepFace failed: {e}")
    else:
        print("InsightFace: Face detected or not -> DETECTED")
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        gender_idx = face.sex if hasattr(face, 'sex') else face.gender
        gender = "Male" if gender_idx == 1 else "Female"
        conf = float(face.det_score)
        print(f"Gender -> {gender}")
        print(f"Confidence -> {conf}")

if __name__ == "__main__":
    test_insightface()
