import librosa
import numpy as np
import soundfile as sf

# Load the live recording that was just made
audio, sr = librosa.load("live_test.wav", sr=16000, mono=True)
print(f"Duration: {len(audio)/sr:.1f}s")
print(f"Amplitude: {np.max(np.abs(audio)):.4f}")
print(f"RMS: {np.sqrt(np.mean(audio**2)):.4f}")

# Load a training danger file
import os
f = "data/danger/mic_danger2_001.wav"
audio2, _ = librosa.load(f, sr=16000, mono=True)
print(f"\nTraining file RMS: {np.sqrt(np.mean(audio2**2)):.4f}")
print(f"Training file Amplitude: {np.max(np.abs(audio2)):.4f}")

sf.write("live_test_check.wav", audio, sr)
print("\nSaved live_test.wav — please listen to it")
print("Does it actually contain cry sound?")