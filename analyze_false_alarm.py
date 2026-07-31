"""
ANALYZE FALSE ALARM RECORDINGS
================================
Loads the last saved audio recording and shows what the model
is actually hearing. Helps us understand why false alarms happen.
"""

import os
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf

SAMPLE_RATE = 16000
DURATION    = 3
RECORDINGS  = "recordings"

# Load model
interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Get last 3 audio recordings
files = sorted([
    f for f in os.listdir(RECORDINGS)
    if f.startswith("audio_") and f.endswith(".wav")
])[-3:]

print("Analyzing last 3 recordings...\n")

for fname in files:
    path = os.path.join(RECORDINGS, fname)
    audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)

    rms = np.sqrt(np.mean(audio ** 2))
    amp = np.max(np.abs(audio))

    # Extract features
    target_len = SAMPLE_RATE * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    audio_norm = librosa.util.normalize(audio)
    mfcc = librosa.feature.mfcc(y=audio_norm, sr=SAMPLE_RATE, n_mfcc=40)
    if mfcc.shape[1] < 100:
        mfcc = np.pad(mfcc, ((0,0),(0, 100-mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :100]

    inp = mfcc.reshape(1, 40, 100, 1).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0][0]

    # Frequency analysis
    fft = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), d=1.0/SAMPLE_RATE)
    cry_band   = np.sum(fft[(freqs >= 300)  & (freqs <= 3000)])
    music_band = np.sum(fft[(freqs >= 50)   & (freqs <= 300)])
    high_band  = np.sum(fft[(freqs >= 3000) & (freqs <= 8000)])
    total      = np.sum(fft) + 1e-9

    print(f"File : {fname}")
    print(f"  Amplitude         : {amp:.4f}")
    print(f"  RMS               : {rms:.4f}")
    print(f"  Model confidence  : {pred:.4f}")
    print(f"  Cry band (300-3k) : {cry_band/total*100:.1f}%")
    print(f"  Low band (50-300) : {music_band/total*100:.1f}%")
    print(f"  High band (3k-8k) : {high_band/total*100:.1f}%")
    print(f"  MFCC[0] mean      : {np.mean(mfcc[0]):.2f}")
    print()