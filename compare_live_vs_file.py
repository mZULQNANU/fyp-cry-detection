"""
Compare live mic recording vs loading same file from disk
"""
import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import tensorflow as tf
import os

SAMPLE_RATE = 16000
DURATION    = 3
DEVICE      = 1

interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def get_mfcc_and_predict(audio):
    audio = audio.astype(np.float32)
    target_len = SAMPLE_RATE * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]
    audio = librosa.util.normalize(audio)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
    if mfcc.shape[1] < 100:
        mfcc = np.pad(mfcc, ((0,0),(0,100-mfcc.shape[1])))
    else:
        mfcc = mfcc[:,:100]
    inp = mfcc.reshape(1,40,100,1).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0][0]
    return mfcc, pred

# Step 1: Record live from mic while cry playing
print("Play cry on YouTube NOW...")
import time; time.sleep(2)
print("Recording 3s...")
audio_live = sd.rec(int(SAMPLE_RATE*DURATION), samplerate=SAMPLE_RATE, channels=1, device=DEVICE)
sd.wait()
audio_live = audio_live.flatten()
sf.write("live_test.wav", audio_live, SAMPLE_RATE)

mfcc_live, pred_live = get_mfcc_and_predict(audio_live)
print(f"\nLIVE MIC:")
print(f"  Amplitude : {np.max(np.abs(audio_live)):.4f}")
print(f"  RMS       : {np.sqrt(np.mean(audio_live**2)):.4f}")
print(f"  MFCC mean : {np.mean(mfcc_live):.4f}")
print(f"  Confidence: {pred_live:.4f}")

# Step 2: Load that same saved file with librosa
audio_loaded, _ = librosa.load("live_test.wav", sr=SAMPLE_RATE, mono=True)
mfcc_loaded, pred_loaded = get_mfcc_and_predict(audio_loaded)
print(f"\nSAME FILE LOADED WITH LIBROSA:")
print(f"  Amplitude : {np.max(np.abs(audio_loaded)):.4f}")
print(f"  RMS       : {np.sqrt(np.mean(audio_loaded**2)):.4f}")
print(f"  MFCC mean : {np.mean(mfcc_loaded):.4f}")
print(f"  Confidence: {pred_loaded:.4f}")

print(f"\nMFCC difference: {np.mean(np.abs(mfcc_live - mfcc_loaded)):.4f}")
print("(Should be 0.0000 if processing is identical)")