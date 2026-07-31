import sounddevice as sd
import numpy as np

audio = sd.rec(int(16000 * 3), samplerate=16000, channels=1, device=2)
sd.wait()
audio = audio.flatten()
print("RMS:", round(float(np.sqrt(np.mean(audio**2))), 6))