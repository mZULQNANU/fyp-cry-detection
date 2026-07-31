"""
CLEAN NORMAL FOLDER
====================
Scans data/normal folder and moves files that sound
like cry to a quarantine folder for manual review.

Uses simple frequency + energy analysis to flag suspicious files.
"""

import os
import numpy as np
import librosa
import shutil

NORMAL_DIR     = "data/normal"
QUARANTINE_DIR = "data/quarantine"
SAMPLE_RATE    = 16000
DURATION       = 3

os.makedirs(QUARANTINE_DIR, exist_ok=True)

SUPPORTED = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
files = [f for f in os.listdir(NORMAL_DIR) if f.lower().endswith(SUPPORTED)]

print(f"Scanning {len(files)} files in data/normal...\n")

flagged   = 0
kept      = 0
errors    = 0

for fname in files:
    path = os.path.join(NORMAL_DIR, fname)
    try:
        audio, sr = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION, mono=True)

        if len(audio) < sr * 0.5:
            continue

        audio = librosa.util.normalize(audio)

        # Frequency analysis
        fft   = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), d=1.0 / SAMPLE_RATE)

        cry_band  = np.sum(fft[(freqs >= 300)  & (freqs <= 3000)])
        high_band = np.sum(fft[(freqs >= 3000) & (freqs <= 8000)])
        total     = np.sum(fft) + 1e-9

        cry_ratio  = cry_band / total
        high_ratio = high_band / total

        # ZCR — cry sounds have moderate ZCR
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio)[0])

        # Flag if:
        # - Very high cry band energy (>75%) AND low high band (cry-like spectrum)
        # - AND moderate ZCR (not just a tone)
        is_suspicious = (
            cry_ratio > 0.75 and
            high_ratio < 0.10 and
            zcr > 0.05 and zcr < 0.35
        )

        if is_suspicious:
            dest = os.path.join(QUARANTINE_DIR, fname)
            shutil.move(path, dest)
            print(f"  🚨 MOVED: {fname}  (cry={cry_ratio:.2f}, zcr={zcr:.3f})")
            flagged += 1
        else:
            kept += 1

    except Exception as e:
        print(f"  ⚠️  Error: {fname}: {e}")
        errors += 1

print(f"\n{'='*50}")
print(f"✅ Kept      : {kept}")
print(f"🚨 Quarantine: {flagged}")
print(f"⚠️  Errors    : {errors}")
print(f"\nReview data/quarantine/ manually if needed.")
print(f"Then delete X.npy, y.npy and retrain: python train_cnn.py")