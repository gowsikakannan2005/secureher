"""Sample data for Demo Mode — rich dashboard for hackathon judges."""

import pandas as pd


def get_demo_incidents():
    return pd.DataFrame([
        {"timestamp": "2026-06-22 20:15:00", "alert_type": "Lone Woman Detected", "risk_score": 40, "location": "Central Park", "woman_id": 5, "men_ids": None},
        {"timestamp": "2026-06-22 21:30:00", "alert_type": "🚨 WOMAN SURROUNDED BY MEN", "risk_score": 80, "location": "Subway Station", "woman_id": 1, "men_ids": "[2, 3, 4]"},
        {"timestamp": "2026-06-22 22:05:00", "alert_type": "Lone Woman Detected", "risk_score": 45, "location": "Main Street", "woman_id": 8, "men_ids": None},
        {"timestamp": "2026-06-22 23:10:00", "alert_type": "🚨 WOMAN SURROUNDED BY MEN", "risk_score": 80, "location": "Alley 5", "woman_id": 12, "men_ids": "[15, 16, 17]"},
        {"timestamp": "2026-06-23 00:45:00", "alert_type": "High Crowd Density", "risk_score": 60, "location": "Night Market", "woman_id": None, "men_ids": None},
        {"timestamp": "2026-06-23 01:20:00", "alert_type": "Lone Woman Detected", "risk_score": 42, "location": "Bus Stop 7", "woman_id": 22, "men_ids": None},
    ])


def get_demo_active_alerts():
    return [
        {"Timestamp": "23:10:00", "Alert Type": "🚨 WOMAN SURROUNDED BY MEN", "Risk Score": 80},
        {"Timestamp": "22:05:00", "Alert Type": "Lone Woman Detected", "Risk Score": 45},
        {"Timestamp": "21:30:00", "Alert Type": "🚨 WOMAN SURROUNDED BY MEN", "Risk Score": 80},
    ]
