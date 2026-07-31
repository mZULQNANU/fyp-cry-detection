import sounddevice as sd
import numpy as np

# Test all input devices
devices = sd.query_devices()
for i, d in enumerate(devices):
    if d['max_input_channels'] > 0:
        try:
            audio = sd.rec(int(16000 * 1), samplerate=16000, channels=1, device=i)
            sd.wait()
            rms = round(float(np.sqrt(np.mean(audio**2))), 4)
            print(f"Device {i:2d}: {d['name'][:40]} RMS={rms}")
        except:
            print(f"Device {i:2d}: {d['name'][:40]} ERROR")