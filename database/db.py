import sqlite3
import pandas as pd
import os
from datetime import datetime

DB_PATH = os.path.join("data", "incidents.db")

def init_db():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            description TEXT,
            location TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            alert_type TEXT,
            risk_score INTEGER,
            location TEXT,
            woman_id INTEGER,
            men_ids TEXT
        )
    ''')
    
    # Try adding columns if they don't exist (for existing databases)
    try:
        cursor.execute('ALTER TABLE alerts ADD COLUMN woman_id INTEGER')
        cursor.execute('ALTER TABLE alerts ADD COLUMN men_ids TEXT')
    except sqlite3.OperationalError:
        pass
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analytics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            total_persons INTEGER,
            total_men INTEGER,
            total_women INTEGER,
            total_unknown INTEGER
        )
    ''')
    
    conn.commit()
    conn.close()

def log_incident(description, location="Unknown"):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    cursor.execute('INSERT INTO incidents (timestamp, description, location) VALUES (?, ?, ?)', (timestamp, description, location))
    conn.commit()
    conn.close()

def log_alert(alert_type, risk_score, location="Unknown", woman_id=None, men_ids=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    cursor.execute('INSERT INTO alerts (timestamp, alert_type, risk_score, location, woman_id, men_ids) VALUES (?, ?, ?, ?, ?, ?)', 
                   (timestamp, alert_type, risk_score, location, woman_id, str(men_ids) if men_ids else None))
    conn.commit()
    conn.close()

def log_analytics(total_persons, total_men, total_women, total_unknown):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    cursor.execute('INSERT INTO analytics (timestamp, total_persons, total_men, total_women, total_unknown) VALUES (?, ?, ?, ?, ?)', (timestamp, total_persons, total_men, total_women, total_unknown))
    conn.commit()
    conn.close()

def get_alerts_df():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query('SELECT * FROM alerts ORDER BY id DESC LIMIT 100', conn)
    conn.close()
    return df

def get_incidents_df():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query('SELECT * FROM incidents ORDER BY id DESC LIMIT 100', conn)
    conn.close()
    return df

def get_analytics_df():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query('SELECT * FROM analytics ORDER BY id DESC LIMIT 100', conn)
    conn.close()
    return df

if __name__ == "__main__":
    init_db()
