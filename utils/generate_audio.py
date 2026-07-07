"""Generate alert WAV files if they do not exist."""

import os
import wave

import numpy as np

SAMPLE_RATE = 44100
AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "audio")


def _tone(freq, duration, volume=0.4):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    return (volume * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _write_wav(path, samples):
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def generate_lone_woman_alert():
    """Two-tone ascending alert for lone woman detection."""
    s1 = _tone(660, 0.25)
    gap = np.zeros(int(SAMPLE_RATE * 0.08), dtype=np.float32)
    s2 = _tone(880, 0.35)
    return np.concatenate([s1, gap, s2])


def generate_high_risk_alert():
    """Urgent three-pulse alert for high-risk situations."""
    pulse = _tone(990, 0.15, volume=0.5)
    gap = np.zeros(int(SAMPLE_RATE * 0.06), dtype=np.float32)
    return np.concatenate([pulse, gap, pulse, gap, pulse, gap, _tone(1100, 0.3, volume=0.5)])


def ensure_alert_assets():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    lone_path = os.path.join(AUDIO_DIR, "lone_woman_alert.wav")
    risk_path = os.path.join(AUDIO_DIR, "high_risk_alert.wav")

    if not os.path.exists(lone_path):
        _write_wav(lone_path, generate_lone_woman_alert())
    if not os.path.exists(risk_path):
        _write_wav(risk_path, generate_high_risk_alert())

    return lone_path, risk_path


if __name__ == "__main__":
    paths = ensure_alert_assets()
    for p in paths:
        print(f"Created: {p}")
