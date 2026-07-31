"""
SIMPLE ONE-SHOT CRY DETECTOR
==============================
Records ONE 3-second clip and tells you if it's a cry.
Run this manually each time you want to test.

Usage: python detect_once.py
"""

import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import tensorflow as tf
import sys

SAMPLE_RATE = 16000
DURATION    = 3
DEVICE      = 1   # change to 0 or 2 if needed

interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Recording 3 seconds... (play cry now if testing)")
audio = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE,
              channels=1, device=DEVICE)
sd.wait()
audio = audio.flatten().astype(np.float32)

sf.write("last_test.wav", audio, SAMPLE_RATE)

amp = np.max(np.abs(audio))
rms = np.sqrt(np.mean(audio**2))
print(f"Amplitude: {amp:.4f}  RMS: {rms:.4f}")

# Preprocess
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
confidence = interpreter.get_tensor(output_details[0]['index'])[0][0]

print(f"\nConfidence: {confidence:.4f}")
if confidence > 0.35:
    print("🚨 CRY DETECTED!")
else:
    print("✅ Safe (no cry)")
