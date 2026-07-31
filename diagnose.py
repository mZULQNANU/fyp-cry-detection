"""
DIAGNOSTIC SCRIPT
=================
1. Records 3 seconds from mic
2. Saves it as test_cry.wav
3. Runs the model on it
4. Also loads one of your training files and runs model on that
5. Compares MFCC values — tells us if there's a mismatch

Run this WHILE playing a baby cry near your mic.
"""

import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import tensorflow as tf
import os

# Settings — must match train_cnn.py
SAMPLE_RATE = 16000
DURATION    = 3
N_MFCC      = 40
MAX_FRAMES  = 100

# Load model
interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def get_mfcc(audio):
    audio = audio.astype(np.float32)
    target_len = SAMPLE_RATE * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]
    audio = librosa.util.normalize(audio)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    if mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_FRAMES - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :MAX_FRAMES]
    return mfcc

def run_model(mfcc):
    inp = mfcc.reshape(1, 40, 100, 1).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0][0]

# -------------------------------------------------------
# TEST 1: Record from mic
# -------------------------------------------------------
print("\n" + "="*50)
print("TEST 1: Recording from mic...")
print(">>> PLAY A BABY CRY NEAR YOUR MIC NOW <<<")
print("Recording in 2 seconds...")
import time; time.sleep(2)

audio_mic = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE, channels=1)
sd.wait()
audio_mic = audio_mic.flatten()

sf.write("test_cry.wav", audio_mic, SAMPLE_RATE)
print("Saved: test_cry.wav")

mfcc_mic = get_mfcc(audio_mic)
pred_mic  = run_model(mfcc_mic)

print(f"Mic amplitude      : {np.max(np.abs(audio_mic)):.4f}")
print(f"Mic MFCC mean      : {np.mean(mfcc_mic):.4f}")
print(f"Mic MFCC std       : {np.std(mfcc_mic):.4f}")
print(f"Model confidence   : {pred_mic:.4f}")

# -------------------------------------------------------
# TEST 2: Load a real training file and run model
# -------------------------------------------------------
print("\n" + "="*50)
print("TEST 2: Loading a real training cry file...")

cry_dir = "data/danger"
files = [f for f in os.listdir(cry_dir) if f.endswith(('.wav','.mp3','.ogg'))]

if files:
    sample_file = os.path.join(cry_dir, files[0])
    audio_file, _ = librosa.load(sample_file, sr=SAMPLE_RATE, duration=DURATION, mono=True)

    mfcc_file = get_mfcc(audio_file)
    pred_file  = run_model(mfcc_file)

    print(f"File: {files[0]}")
    print(f"File amplitude     : {np.max(np.abs(audio_file)):.4f}")
    print(f"File MFCC mean     : {np.mean(mfcc_file):.4f}")
    print(f"File MFCC std      : {np.std(mfcc_file):.4f}")
    print(f"Model confidence   : {pred_file:.4f}")

    # -------------------------------------------------------
    # COMPARISON
    # -------------------------------------------------------
    print("\n" + "="*50)
    print("COMPARISON:")
    print(f"  Training file confidence : {pred_file:.4f}")
    print(f"  Live mic confidence      : {pred_mic:.4f}")
    print(f"  MFCC mean difference     : {abs(np.mean(mfcc_mic) - np.mean(mfcc_file)):.4f}")

    if pred_file > 0.5:
        print("\n✅ Model works on training files — problem is mic input mismatch")
    else:
        print("\n❌ Model fails even on training files — model needs retraining")
else:
    print("No files found in data/danger")
