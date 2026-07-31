import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf

SAMPLE_RATE = 16000
DURATION = 3
DEVICE = 1

interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Play cry NOW... recording in 2 seconds")
import time; time.sleep(2)

audio = sd.rec(int(SAMPLE_RATE*DURATION), samplerate=SAMPLE_RATE, channels=1, device=DEVICE)
sd.wait()
audio = audio.flatten().astype(np.float32)

for boost in [1, 5, 10, 20, 50, 100]:
    a = audio * boost
    a = np.clip(a, -1.0, 1.0)
    a = librosa.util.normalize(a)
    mfcc = librosa.feature.mfcc(y=a, sr=SAMPLE_RATE, n_mfcc=40)
    if mfcc.shape[1] < 100:
        mfcc = np.pad(mfcc, ((0,0),(0,100-mfcc.shape[1])))
    else:
        mfcc = mfcc[:,:100]
    inp = mfcc.reshape(1,40,100,1).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0][0]
    print(f"  Boost {boost:3d}x → confidence: {pred:.4f}")