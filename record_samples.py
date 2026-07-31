"""
RECORD CRY + NORMAL SAMPLES
=============================
Uses Device 0 (Microsoft Sound Mapper - routes to AirPods)
Hold AirPod near phone/laptop playing cry at MAX volume.

Run: python record_samples.py
"""

import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import time
import threading

SAMPLE_RATE = 16000
DURATION    = 3
DEVICE      = 0        # Device 0: Microsoft Sound Mapper (AirPods)
DANGER_DIR  = "data/danger"
NORMAL_DIR  = "data/normal"

os.makedirs(DANGER_DIR, exist_ok=True)
os.makedirs(NORMAL_DIR, exist_ok=True)

def record_clip(label, index):
    folder = DANGER_DIR if label == "danger" else NORMAL_DIR
    filepath = os.path.join(folder, f"new_{label}_{index:03d}.wav")

    result = {"audio": None, "done": False}

    def do_record():
        try:
            audio = sd.rec(int(SAMPLE_RATE * DURATION),
                          samplerate=SAMPLE_RATE,
                          channels=1, device=DEVICE)
            sd.wait()
            result["audio"] = audio.flatten()
        except Exception as e:
            print(f"  ⚠️  Error: {e}")
        result["done"] = True

    t = threading.Thread(target=do_record)
    t.start()
    t.join(timeout=DURATION + 3)

    if not result["done"] or result["audio"] is None:
        sd.stop()
        print(f"  ⚠️  Timeout — skipped")
        return False

    audio = result["audio"]
    rms = np.sqrt(np.mean(audio ** 2))
    amp = np.max(np.abs(audio))

    if rms < 0.002:
        print(f"  ⚠️  Too quiet (rms={rms:.4f}) — skipped")
        return False

    sf.write(filepath, audio, SAMPLE_RATE)
    print(f"  ✅ [{index}] amp={amp:.4f} rms={rms:.4f}")
    return True

# -------------------------------------------------------
# DANGER SAMPLES
# -------------------------------------------------------
print("=" * 55)
print("PART 1: DANGER SAMPLES (baby cry)")
print("=" * 55)
print("▶️  Hold AirPod near phone playing cry at MAX volume")
print("   Recording starts in 5 seconds...")
time.sleep(5)

saved = 0
i = 0
while saved < 50:
    i += 1
    print(f"🎤 Danger {saved+1}/50...")
    if record_clip("danger", i):
        saved += 1
    time.sleep(0.5)

print(f"\n✅ {saved} danger samples saved!")

# -------------------------------------------------------
# NORMAL SAMPLES
# -------------------------------------------------------
print("\n" + "=" * 55)
print("PART 2: NORMAL SAMPLES (no cry)")
print("=" * 55)
print("⏹️  STOP cry sound now! Just normal room noise.")
print("   Recording starts in 5 seconds...")
time.sleep(5)

saved = 0
i = 0
while saved < 50:
    i += 1
    print(f"🎤 Normal {saved+1}/50...")
    if record_clip("normal", i):
        saved += 1
    time.sleep(0.5)

print(f"\n✅ {saved} normal samples saved!")
print("\n➡️  Now run: del X.npy && del y.npy && python train_cnn.py")