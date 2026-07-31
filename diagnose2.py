"""
Compare MFCC of a training cry file vs live mic cry recording
"""
import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import os

SAMPLE_RATE = 16000
DURATION = 3
DEVICE = 1

# Load one training cry file
cry_dir = "data/danger"
files = [f for f in os.listdir(cry_dir) 
         if f.endswith('.wav') and not f.startswith('mic_')]

if files:
    path = os.path.join(cry_dir, files[0])
    audio_file, _ = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
    mfcc_file = librosa.feature.mfcc(y=librosa.util.normalize(audio_file), sr=SAMPLE_RATE, n_mfcc=40)
    print(f"Training file: {files[0]}")
    print(f"  MFCC mean: {np.mean(mfcc_file):.2f}")
    print(f"  MFCC[0]:   {np.mean(mfcc_file[0]):.2f}")
    print(f"  MFCC[1]:   {np.mean(mfcc_file[1]):.2f}")
    print(f"  Amplitude: {np.max(np.abs(audio_file)):.4f}")

print("\nRecording 3s from mic — play cry NOW...")
import time; time.sleep(2)
audio_mic = sd.rec(int(SAMPLE_RATE*DURATION), samplerate=SAMPLE_RATE, channels=1, device=DEVICE)
sd.wait()
audio_mic = audio_mic.flatten()
sf.write("mic_test.wav", audio_mic, SAMPLE_RATE)

mfcc_mic = librosa.feature.mfcc(y=librosa.util.normalize(audio_mic), sr=SAMPLE_RATE, n_mfcc=40)
print(f"\nLive mic cry:")
print(f"  MFCC mean: {np.mean(mfcc_mic):.2f}")
print(f"  MFCC[0]:   {np.mean(mfcc_mic[0]):.2f}")
print(f"  MFCC[1]:   {np.mean(mfcc_mic[1]):.2f}")
print(f"  Amplitude: {np.max(np.abs(audio_mic)):.4f}")

print(f"\nMFCC[0] difference: {abs(np.mean(mfcc_file[0]) - np.mean(mfcc_mic[0])):.2f}")
print("(If > 50, there is a major mismatch between training and live audio)")