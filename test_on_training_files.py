"""
Test model on actual mic-recorded training files
"""
import os
import numpy as np
import librosa
import tensorflow as tf

SAMPLE_RATE = 16000
DURATION    = 3

interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict(path):
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
    target_len = SAMPLE_RATE * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    audio = librosa.util.normalize(audio)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
    if mfcc.shape[1] < 100:
        mfcc = np.pad(mfcc, ((0,0),(0,100-mfcc.shape[1])))
    else:
        mfcc = mfcc[:,:100]
    inp = mfcc.reshape(1,40,100,1).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0][0]

# Test on mic danger files
danger_files = [f for f in os.listdir("data/danger") if f.startswith("mic_") and f.endswith(".wav")][:5]
print("DANGER FILES (should be > 0.5):")
for f in danger_files:
    pred = predict(os.path.join("data/danger", f))
    print(f"  {f}: {pred:.4f}")

# Test on mic normal files
normal_files = [f for f in os.listdir("data/normal") if f.startswith("mic_") and f.endswith(".wav")][:5]
print("\nNORMAL FILES (should be < 0.5):")
for f in normal_files:
    pred = predict(os.path.join("data/normal", f))
    print(f"  {f}: {pred:.4f}")