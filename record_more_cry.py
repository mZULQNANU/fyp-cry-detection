"""
RECORD 50 MORE CRY SAMPLES
============================
Play baby cry on YouTube on your laptop at 70% volume.
"""
import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import time

SAMPLE_RATE = 16000
DURATION    = 3
DEVICE      = 1
DANGER_DIR  = "data/danger"
TARGET      = 50

os.makedirs(DANGER_DIR, exist_ok=True)

print("▶️  Play baby cry on YouTube NOW at 70% volume")
print("   Recording starts in 5 seconds...")
time.sleep(5)

saved = 0
attempts = 0

while saved < TARGET:
    attempts += 1
    filepath = os.path.join(DANGER_DIR, f"mic_danger2_{attempts:03d}.wav")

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

print(f"\n✅ Done! Now run:")
print("   del X.npy && del y.npy && python train_cnn.py")