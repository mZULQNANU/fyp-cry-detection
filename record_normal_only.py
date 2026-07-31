"""
RECORD NORMAL SAMPLES ONLY
===========================
Records 100 normal (non-cry) clips from your mic.
Make sure NO cry sound is playing during recording!

Run: python record_normal_only.py
"""

import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import time

SAMPLE_RATE = 16000
DURATION    = 3
DEVICE      = 2        # AirPods Pro mic
NORMAL_DIR  = "data/normal"
TARGET      = 100

os.makedirs(NORMAL_DIR, exist_ok=True)

print("=" * 55)
print("NORMAL SAMPLE RECORDER")
print("=" * 55)
print("⏹️  Make sure NO cry sound is playing!")
print("✅ Normal room, talking, fan, music is fine")
print("   Recording starts in 5 seconds...")
print()
time.sleep(5)

saved    = 0
attempts = 0

while saved < TARGET:
    attempts += 1
    filepath = os.path.join(NORMAL_DIR, f"mic_normal2_{attempts:03d}.wav")

    audio = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE,
                   channels=1, device=DEVICE)
    sd.wait()
    audio = audio.flatten()

    rms = np.sqrt(np.mean(audio ** 2))
    amp = np.max(np.abs(audio))

    if rms < 0.001:
        print(f"  ⚠️  Too quiet — skipped")
        continue

    sf.write(filepath, audio, SAMPLE_RATE)
    saved += 1
    print(f"  ✅ [{saved:3d}/{TARGET}] amp={amp:.4f} rms={rms:.4f}")
    time.sleep(0.3)

print(f"\n✅ Done! Recorded {saved} normal samples.")
print("➡️  Now run:")
print("   del X.npy")
print("   del y.npy")
print("   python train_cnn.py")