import streamlit as st
import cv2
import tempfile
import time
import os
import sys
import pandas as pd
import numpy as np
import psutil
from collections import deque
import logging

logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

cv2.setNumThreads(os.cpu_count() or 4)

from config import (
    DEFAULT_FPS,
    FAST_DEMO_RESOLUTION,
    MIN_BBOX_AREA,
    RESOLUTION,
    UI_INTERVAL,
)
from database import db
from detection.person_detector import PersonDetector
from detection.gender_classifier import GenderClassifier
from analytics.threat_engine import ThreatEngine
from analytics.hotspot_analyzer import HotspotAnalyzer
from analytics.demo_data import get_demo_active_alerts, get_demo_incidents
from utils.inference_worker import InferenceWorker
from utils.audio_alerts import AudioAlertManager
from utils.generate_audio import ensure_alert_assets

ensure_alert_assets()

from models.setup_gender_model import setup as setup_gender_model, TRAINED_MARKER
from config import GENDER_MODEL_PATH

if not os.path.exists(TRAINED_MARKER):
    with st.spinner("Training MobileNetV2 gender model (first run only, ~5 min)..."):
        setup_gender_model()

st.set_page_config(
    page_title="SecureHer Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

db.init_db()

# ── Custom CSS for hackathon polish ──────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        color: white;
    }
    .main-header h1 { color: white !important; margin: 0; font-size: 1.8rem; }
    .main-header p  { color: #a8dadc; margin: 0.3rem 0 0; font-size: 0.95rem; }
    .threat-safe     { background:#d4edda; border-left:5px solid #28a745; padding:0.8rem 1rem; border-radius:6px; }
    .threat-moderate { background:#fff3cd; border-left:5px solid #ffc107; padding:0.8rem 1rem; border-radius:6px; }
    .threat-high     { background:#f8d7da; border-left:5px solid #dc3545; padding:0.8rem 1rem; border-radius:6px; }
    div[data-testid="metric-container"] {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 0.6rem;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models_v3():
    import importlib
    import detection.person_detector
    import detection.gender_classifier
    import analytics.threat_engine
    importlib.reload(detection.person_detector)
    importlib.reload(detection.gender_classifier)
    importlib.reload(analytics.threat_engine)

    detector = detection.person_detector.PersonDetector(min_area_threshold=MIN_BBOX_AREA)
    classifier = detection.gender_classifier.GenderClassifier()

    dummy = np.zeros((480, 270, 3), dtype=np.uint8)
    detector.detect_and_track(dummy)
    return detector, classifier


@st.cache_resource
def load_audio_manager():
    return AudioAlertManager(enabled=True)


def threat_level_label(score):
    if score <= 30:
        return "SAFE", "🟢", "threat-safe"
    if score <= 60:
        return "MODERATE RISK", "🟡", "threat-moderate"
    return "HIGH RISK", "🔴", "threat-high"


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛡️ SecureHer — Smart Analytics for Women Safety Monitoring</h1>
    <p>Real-time CCTV analytics · YOLOv8 + ByteTrack + MobileNetV2 · CPU-optimised</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio("Operating Mode", ["Normal Mode", "Performance Mode", "Fast Demo Mode"])
demo_mode = st.sidebar.checkbox("Demo Mode", value=False, help="Populate dashboard with sample incidents & analytics")
debug_mode = st.sidebar.checkbox("Debug Mode", value=False)
show_face_debug = st.sidebar.checkbox("Show Face Debug", value=False)
alert_sound_enabled = st.sidebar.checkbox("Enable Alert Sounds", value=True)
video_source = st.sidebar.radio("Video Source", ["Upload Video", "Webcam"])

if video_source == "Upload Video":
    uploaded_file = st.sidebar.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])
else:
    uploaded_file = None

if "camera_running" not in st.session_state:
    st.session_state.camera_running = False
if "cap" not in st.session_state:
    st.session_state.cap = None

st.sidebar.divider()
st.sidebar.subheader("🎥 Controls")
col_b1, col_b2 = st.sidebar.columns(2)
if col_b1.button("▶ Start", use_container_width=True):
    st.session_state.camera_running = True
if col_b2.button("⏹ Stop", use_container_width=True):
    st.session_state.camera_running = False
    if st.session_state.cap is not None:
        st.session_state.cap.release()
        st.session_state.cap = None
    cv2.destroyAllWindows()

# ── Load models ────────────────────────────────────────────────────────────────
detector, classifier = load_models_v3()
threat_engine = ThreatEngine(demo_mode=demo_mode)
hotspot_analyzer = HotspotAnalyzer(db_module=db, demo_mode=demo_mode)
audio_manager = load_audio_manager()
audio_manager.set_enabled(alert_sound_enabled)

# ── Layout ─────────────────────────────────────────────────────────────────────
if show_face_debug or debug_mode:
    col1, col_debug, col2 = st.columns([2, 1, 1])
else:
    col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Feed")
    video_placeholder = st.empty()
    warning_placeholder = st.empty()
    st.subheader("👥 Tracked Persons")
    table_placeholder = st.empty()

if show_face_debug or debug_mode:
    with col_debug:
        st.subheader("🔍 Debug Faces")
        debug_placeholder = st.empty()

with col2:
    st.subheader("📊 KPIs")
    col_k1, col_k2, col_k3 = st.columns(3)
    kpi_total = col_k1.empty()
    kpi_men = col_k2.empty()
    kpi_women = col_k3.empty()

    col_k4, col_k5, col_k6 = st.columns(3)
    kpi_unknown = col_k4.empty()
    kpi_fps = col_k5.empty()
    kpi_orig_fps = col_k6.empty()

    col_k7, col_k8, col_k9 = st.columns(3)
    kpi_avg_fps = col_k7.empty()
    kpi_delay = col_k8.empty()
    kpi_threat = col_k9.empty()

    col_k10, col_k11 = st.columns(2)
    kpi_cpu = col_k10.empty()
    kpi_mem = col_k11.empty()

    st.subheader("🚨 Threat Status")
    threat_status_placeholder = st.empty()
    last_alert_placeholder = st.empty()
    sound_status_placeholder = st.empty()

    st.subheader("⚠️ Active Alerts")
    alerts_placeholder = st.empty()

st.divider()
st.subheader("📍 Hotspot Analytics — Top Risk Locations")
col_chart1, col_chart2 = st.columns(2)
bar_chart_placeholder = col_chart1.empty()
pie_chart_placeholder = col_chart2.empty()

fig_bar = hotspot_analyzer.plot_hotspots_bar()
if fig_bar:
    bar_chart_placeholder.plotly_chart(fig_bar, use_container_width=True, key="bar_initial")
fig_pie = hotspot_analyzer.plot_hotspots_pie()
if fig_pie:
    pie_chart_placeholder.plotly_chart(fig_pie, use_container_width=True, key="pie_initial")

# Demo Mode — show sample alerts when not streaming
if demo_mode and not st.session_state.camera_running:
    st.subheader("📋 Demo Incidents")
    st.dataframe(get_demo_incidents(), use_container_width=True, hide_index=True)

# CSV Export
st.sidebar.divider()
st.sidebar.subheader("📥 Export Data")
if demo_mode:
    export_df = get_demo_incidents()
else:
    export_df = db.get_alerts_df()
if not export_df.empty:
    st.sidebar.download_button(
        label="Export Incident Report (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="incidents_report.csv",
        mime="text/csv",
    )


def draw_persons(processed_frame, tracked_persons, cached_genders, analysis_res):
    persons_with_gender = []
    confidences = []
    known_count = 0

    surrounded_women_ids = analysis_res.get('surrounded_women_ids', [])
    surrounding_men_ids = analysis_res.get('surrounding_men_ids', [])
    danger_connections = analysis_res.get('danger_connections', [])
    person_centers = {}

    for p in tracked_persons:
        pid = p["id"]
        gender_data = cached_genders.get(pid, {"gender": "Unknown", "confidence": 0.0})
        p = dict(p)
        p["gender"] = gender_data["gender"]
        p["gender_conf"] = gender_data["confidence"]
        persons_with_gender.append(p)

        if p["gender"] != "Unknown":
            known_count += 1
            confidences.append(p["gender_conf"])

        x1, y1, x2, y2 = map(int, p["bbox"])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        person_centers[pid] = (cx, cy)
        
        color = (128, 128, 128) # Gray for Unknown
        if p["gender"] == "Female":
            color = (0, 255, 0) # Green
        elif p["gender"] == "Male":
            color = (255, 0, 0) # Blue

        if pid in surrounding_men_ids:
            color = (0, 0, 255) # Red for threat

        cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, 2)
        
        if pid in surrounded_women_ids:
            radius = max((x2 - x1), (y2 - y1)) // 2 + 10
            cv2.circle(processed_frame, (cx, cy), radius, (0, 0, 255), thickness=5)
            cv2.putText(processed_frame, "DANGER", (x1, max(10, y1 - 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        label = f"ID:{pid} | {p['gender']} | {int(p['gender_conf'] * 100)}%"
        cv2.putText(
            processed_frame, label, (x1, max(10, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2,
        )
        
    for w_id, m_id in danger_connections:
        if w_id in person_centers and m_id in person_centers:
            cv2.line(processed_frame, person_centers[w_id], person_centers[m_id], (0, 0, 255), 3)

    return persons_with_gender, confidences, known_count


def update_dashboard_ui(
    frame_count, fps, avg_fps, original_fps, display_delay,
    analysis_res, current_alerts, persons_with_gender,
    cached_debug_info, demo_mode_active,
):
    try:
        kpi_total.metric("Total Persons", analysis_res["counts"]["total"])
        kpi_men.metric("Men", analysis_res["counts"]["men"])
        kpi_women.metric("Women", analysis_res["counts"]["women"])
        kpi_unknown.metric("Unknown", analysis_res["counts"]["unknown"])
        kpi_fps.metric("Current FPS", f"{fps:.1f}")
        kpi_orig_fps.metric("Original FPS", f"{original_fps:.1f}")
        kpi_avg_fps.metric("Avg FPS", f"{avg_fps:.1f}")
        kpi_delay.metric("Processing Delay", f"{display_delay * 1000:.0f} ms")

        ts = analysis_res["threat_score"]
        level, emoji, css_class = threat_level_label(ts)
        kpi_threat.metric("Threat Score", f"{ts}/100")

        threat_status_placeholder.markdown(
            f'<div class="{css_class}"><strong>{emoji} {level}</strong> — Score {ts}/100</div>',
            unsafe_allow_html=True,
        )

        last_ts, last_msg = audio_manager.get_last_alert_display()
        last_alert_placeholder.markdown(
            f"**Last Alert:** {last_ts}" + (f" — _{last_msg}_" if last_msg else "")
        )
        sound_status_placeholder.markdown(
            f"**Alert Sound:** {'🔊 Enabled' if alert_sound_enabled else '🔇 Disabled'}"
        )

        if demo_mode_active and not current_alerts:
            alert_df = pd.DataFrame(get_demo_active_alerts())
            alerts_placeholder.dataframe(alert_df, use_container_width=True, hide_index=True)
        elif current_alerts:
            # Check for the specific HIGH RISK alert
            has_surrounded = any("WOMAN SURROUNDED" in a for a in current_alerts)
            if has_surrounded:
                alerts_placeholder.markdown(
                    f"""
                    <div style="background-color: #dc3545; color: white; padding: 1rem; border-radius: 8px;">
                        <h3 style="color: white; margin-top: 0;">🚨 WOMAN SURROUNDED BY MEN</h3>
                        <p style="margin-bottom: 0;"><b>Risk Score:</b> {ts}<br><b>Status:</b> HIGH RISK</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                alert_rows = [
                    {
                        "Timestamp": time.strftime("%H:%M:%S"),
                        "Alert Type": a,
                        "Risk Score": ts,
                    }
                    for a in current_alerts
                ]
                alerts_placeholder.dataframe(
                    pd.DataFrame(alert_rows), use_container_width=True, hide_index=True
                )
        else:
            alerts_placeholder.markdown("_No active alerts — system is monitoring._")

        if show_face_debug and cached_debug_info:
            debug_md = f"**Classified:** {cached_debug_info.get('matched_faces', 0)}\n\n"
            for lg in cached_debug_info.get("logs", [])[:8]:
                debug_md += f"- {lg}\n"
            debug_placeholder.markdown(debug_md)

        if persons_with_gender:
            table_placeholder.dataframe(
                pd.DataFrame([
                    {
                        "Track ID": p["id"],
                        "Gender": p["gender"],
                        "Confidence": f"{int(p['gender_conf'] * 100)}%",
                    }
                    for p in persons_with_gender
                ]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            table_placeholder.info("No persons detected.")

        kpi_cpu.metric("CPU Usage", f"{psutil.cpu_percent()}%")
        kpi_mem.metric("Memory Usage", f"{psutil.virtual_memory().percent}%")

    except Exception as exc:
        logger.error("Dashboard UI update failed: %s", exc)


def process_video(source_path_or_idx):
    worker = None
    try:
        if st.session_state.cap is None:
            if isinstance(source_path_or_idx, int):
                st.session_state.cap = cv2.VideoCapture(
                    source_path_or_idx,
                    cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY,
                )
                st.session_state.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                st.session_state.cap = cv2.VideoCapture(source_path_or_idx)

        cap = st.session_state.cap
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        if original_fps <= 0 or original_fps > 120:
            original_fps = DEFAULT_FPS

        if mode == "Fast Demo Mode":
            resolution = FAST_DEMO_RESOLUTION
            enable_db = False
        elif mode == "Performance Mode":
            resolution = FAST_DEMO_RESOLUTION
            enable_db = True
        else:
            resolution = RESOLUTION
            enable_db = True

        save_debug = debug_mode or show_face_debug
        worker = InferenceWorker(detector, classifier, threat_engine, save_debug=save_debug)
        worker.start()

        frame_count = 0
        prev_time = time.time()
        fps_history = deque(maxlen=30)
        failed_reads = 0
        log_buffer = []
        last_alerts_key = frozenset()

        while st.session_state.camera_running:
            frame_start = time.time()

            try:
                ret, frame = cap.read()
                if not ret:
                    failed_reads += 1
                    if failed_reads <= 10:
                        video_placeholder.warning(f"Reconnecting... ({failed_reads}/10)")
                        time.sleep(0.5)
                        continue
                    st.error("Lost camera connection.")
                    break

                failed_reads = 0
                frame_count += 1
                frame = cv2.resize(frame, resolution)

                worker.submit_frame(frame, frame_count)

                tracked_persons, cached_genders, cached_debug_info, analysis_res, _ = (
                    worker.get_results()
                )

                processed_frame = frame.copy()
                persons_with_gender, confidences, known_count = draw_persons(
                    processed_frame, tracked_persons, cached_genders, analysis_res
                )

                if show_face_debug and cached_debug_info:
                    for face_bbox in cached_debug_info.get("faces_bboxes", []):
                        fx1, fy1, fx2, fy2 = face_bbox
                        cv2.rectangle(processed_frame, (fx1, fy1), (fx2, fy2), (0, 0, 255), 1)

                if (
                    len(tracked_persons) > 0
                    and all(
                        cached_genders.get(p["id"], {}).get("gender", "Unknown") == "Unknown"
                        for p in tracked_persons
                    )
                ):
                    warning_placeholder.warning(
                        "Gender unknown — ensure upper body is visible and well lit."
                    )
                else:
                    warning_placeholder.empty()

                audio_manager.set_enabled(alert_sound_enabled)
                current_alerts = analysis_res.get("alerts", [])
                alerts_key = frozenset(current_alerts)
                if alerts_key and alerts_key != last_alerts_key:
                    try:
                        audio_manager.check_and_play(current_alerts)
                    except Exception as exc:
                        logger.error("Audio alert failed: %s", exc)
                last_alerts_key = alerts_key

                curr_time = time.time()
                fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
                prev_time = curr_time
                fps_history.append(fps)
                avg_fps = float(np.mean(fps_history)) if fps_history else 0.0
                display_delay = time.time() - frame_start

                video_placeholder.image(processed_frame, channels="BGR", use_container_width=True)

                if frame_count % UI_INTERVAL == 0 or frame_count == 1:
                    update_dashboard_ui(
                        frame_count, fps, avg_fps, original_fps, display_delay,
                        analysis_res, current_alerts, persons_with_gender,
                        cached_debug_info, demo_mode,
                    )

                if enable_db and current_alerts:
                    ts = analysis_res["threat_score"]
                    for alert in current_alerts:
                        woman_id = None
                        men_ids = None
                        if "WOMAN SURROUNDED" in alert:
                            women_list = analysis_res.get('surrounded_women_ids', [])
                            if women_list:
                                woman_id = women_list[0]
                            men_ids = analysis_res.get('surrounding_men_ids', [])
                        log_buffer.append((alert, ts, "Camera 1", woman_id, men_ids))

                if enable_db and frame_count % 50 == 0 and log_buffer:
                    for alert in log_buffer:
                        try:
                            db.log_alert(alert[0], alert[1], location=alert[2], woman_id=alert[3], men_ids=alert[4])
                        except Exception as exc:
                            logger.error("DB log failed: %s", exc)
                    log_buffer.clear()

                if frame_count % 30 == 0:
                    try:
                        fig = hotspot_analyzer.plot_hotspots_bar()
                        if fig:
                            bar_chart_placeholder.plotly_chart(
                                fig, use_container_width=True, key=f"bar_{frame_count}"
                            )
                    except Exception:
                        pass

                elapsed = time.time() - frame_start
                target = 1.0 / original_fps
                if elapsed < target:
                    time.sleep(target - elapsed)

            except Exception as exc:
                logger.error("Frame processing error (continuing): %s", exc, exc_info=True)
                continue

    except Exception as exc:
        import traceback
        logger.error("process_video error: %s\n%s", exc, traceback.format_exc())
        st.error(f"Application error: {exc}")
    finally:
        if worker is not None:
            worker.stop()
        st.session_state.camera_running = False
        if st.session_state.cap is not None:
            st.session_state.cap.release()
            st.session_state.cap = None
        cv2.destroyAllWindows()


if st.session_state.camera_running:
    if video_source == "Upload Video" and uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        process_video(tfile.name)
    elif video_source == "Webcam":
        process_video(0)
    else:
        st.sidebar.error("Please upload a video or select Webcam.")
        st.session_state.camera_running = False
