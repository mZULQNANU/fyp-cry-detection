import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import tensorflow as tf

SAMPLE_RATE = 16000
DURATION = 3

interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict(audio):
    audio = np.array(audio, dtype=np.float32)
    if len(audio) < SAMPLE_RATE*DURATION:
        audio = np.pad(audio, (0, SAMPLE_RATE*DURATION - len(audio)))
    else:
        audio = audio[:SAMPLE_RATE*DURATION]
    audio = np.clip(audio, -1.0, 1.0)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
    if mfcc.shape[1] < 100:
        mfcc = np.pad(mfcc, ((0,0),(0,100-mfcc.shape[1])))
    else:
        mfcc = mfcc[:,:100]
    inp = mfcc.reshape(1,40,100,1).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0][0]

print("Play cry NOW, recording in 2 seconds...")
import time; time.sleep(2)

# Method 1: direct sounddevice
audio_sd = sd.rec(int(SAMPLE_RATE*DURATION), samplerate=SAMPLE_RATE, channels=1, device=0)
sd.wait()
audio_sd = audio_sd.flatten()
sf.write("test_compare.wav", audio_sd, SAMPLE_RATE)
pred1 = predict(audio_sd)
print(f"Direct sounddevice : {pred1:.4f}")

# Method 2: reload with librosa
audio_lr, _ = librosa.load("test_compare.wav", sr=SAMPLE_RATE, mono=True)
pred2 = predict(audio_lr)
print(f"Librosa reload     : {pred2:.4f}")

print(f"\naudio_sd dtype : {audio_sd.dtype}")
print(f"audio_lr dtype : {audio_lr.dtype}")
print(f"audio_sd range : {audio_sd.min():.4f} to {audio_sd.max():.4f}")
print(f"audio_lr range : {audio_lr.min():.4f} to {audio_lr.max():.4f}")