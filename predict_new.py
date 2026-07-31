import numpy as np
import librosa
import tensorflow as tf

# Load saved model
model = tf.keras.models.load_model("danger_model.keras")


TARGET_SR = 16000
N_MFCC = 40
MAX_LEN = 100

def extract_mfcc(file_path):
    y_audio, sr = librosa.load(file_path, sr=TARGET_SR)
    mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=N_MFCC)
    return mfcc

def pad_or_truncate(mfcc):
    if mfcc.shape[1] < MAX_LEN:
        pad_width = MAX_LEN - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)))
    else:
        mfcc = mfcc[:, :MAX_LEN]
    return mfcc

def predict_file(file_path):
    mfcc = extract_mfcc(file_path)
    mfcc = pad_or_truncate(mfcc)

    mfcc = np.expand_dims(mfcc, axis=-1)  # add channel
    mfcc = np.expand_dims(mfcc, axis=0)   # add batch

    prediction = model.predict(mfcc)
    confidence = prediction[0][0]

    print("Confidence:", confidence)

    if confidence > 0.35:
        print("Prediction: DANGER 🚨")
    else:
        print("Prediction: NORMAL ✅")

# Change this to your new file path
predict_file(r"C:\Users\PMLS\FYP\real_test\normal.wav")


