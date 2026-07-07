# SecureHer: Smart Analytics for Women Safety Monitoring

An intelligent CCTV surveillance platform that proactively identifies potential threats to women in public spaces through real-time video analytics, gender classification, and threat detection.

## Tech Stack
- Backend: Python
- Computer Vision: OpenCV, YOLOv8, InsightFace
- Frontend: Streamlit
- Database: SQLite
- Data Processing: Pandas, NumPy
- Visualization: Plotly

## Setup Instructions

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the application:
   ```bash
   python main.py
   ```
   Or directly:
   ```bash
   streamlit run dashboard/app.py
   ```

## Usage

1. Select "Demo Mode" for testing without live analytics/database population.
2. Upload a CCTV footage or select Webcam.
3. Click "Start Processing" to begin real-time analytics.
4. Click "Export Incident Report (CSV)" to download logs.

## Logs
Detailed logs and event history are saved to SQLite `data/incidents.db`. Debug crops for InsightFace classification are stored in `debug_faces/`.
