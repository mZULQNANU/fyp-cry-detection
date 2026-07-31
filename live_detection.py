"""
CONTINUOUS CRY DETECTOR
=========================
Same logic as detect_once.py but runs continuously.
"""

import json
import datetime
import os
import numpy as np
import sounddevice as sd
import librosa
import soundfile as sf
import tensorflow as tf
import cv2
import time

SAMPLE_RATE = 16000
DURATION    = 3
DEVICE      = 1
THRESHOLD   = 0.35
CONSECUTIVE = 2

os.makedirs("recordings", exist_ok=True)
if not os.path.exists("evidence_log.json"):
    with open("evidence_log.json", "w") as f:
        json.dump([], f)

interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

last_predictions = []

def predict(audio):
    audio = audio.astype(np.float32)
    target_len = SAMPLE_RATE * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]
    audio = np.clip(audio, -1.0, 1.0)
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
    if mfcc.shape[1] < 100:
        mfcc = np.pad(mfcc, ((0,0),(0,100-mfcc.shape[1])))
    else:
        mfcc = mfcc[:,:100]
    inp = mfcc.reshape(1,40,100,1).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    return float(interpreter.get_tensor(output_details[0]['index'])[0][0])

def save_evidence(audio_file, video_file):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("evidence_log.json", "r") as f:
        data = json.load(f)
    data.append({"timestamp": timestamp, "audio_file": audio_file, "video_file": video_file})
    with open("evidence_log.json", "w") as f:
        json.dump(data, f, indent=4)
    print("📝 Evidence saved")

def record_video():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return "no_video"
    filename = f"recordings/video_{int(time.time())}.avi"
    out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'XVID'), 20.0, (640,480))
    start = time.time()
    while time.time() - start < 10:
        ret, frame = cap.read()
        if not ret: break
        out.write(frame)
        cv2.imshow("Recording", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release(); out.release(); cv2.destroyAllWindows()
    print("✅ Video saved:", filename)
    return filename

def send_alert(audio_file):
    t = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n📱 ALERT: Baby cry detected at {t}")
    print(f"   Audio: {audio_file}")

print("🍼 Baby Cry Detector Started")
print(f"   Threshold: {THRESHOLD} | Consecutive: {CONSECUTIVE}")
print("   Listening...\n")

while True:
    print("🎤 Recording 3s...")

    audio = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE,
                   channels=1, device=DEVICE)
    sd.wait()
    audio = audio.flatten()

    amp = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float32)**2)))
    print(f"  Amp: {amp:.4f}  RMS: {rms:.4f}")

    if rms < 0.0003:
        print("  ⏭️  Too quiet\n")
        continue

    audio_file = f"recordings/audio_{int(time.time())}.wav"
    sf.write(audio_file, audio, SAMPLE_RATE)

    confidence = predict(audio)
    print(f"  Confidence: {confidence:.4f}")

    current = 1 if confidence > THRESHOLD else 0
    last_predictions.append(current)
    if len(last_predictions) > 5:
        last_predictions.pop(0)
    print(f"  History: {last_predictions}")

    danger = (len(last_predictions) >= CONSECUTIVE and
              all(p == 1 for p in last_predictions[-CONSECUTIVE:]))

    if danger:
        print("\n🚨 CRY DETECTED!")
        send_alert(audio_file)
        video = record_video()
        save_evidence(audio_file, video)
        last_predictions = []
        print("✅ Reset\n")
    else:
        print("  ✅ Safe\n")