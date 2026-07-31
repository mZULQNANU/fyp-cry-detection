import os
import numpy as np
import librosa

DATA_DIR = "data"

TARGET_SR = 16000
N_MFCC = 40
MAX_LEN = 100

X = []
y = []

# ============================================
# Extract MFCC
# ============================================

def extract_mfcc(file_path):

    # Load audio
    y_audio, sr = librosa.load(
        file_path,
        sr=TARGET_SR
    )

    # Normalize audio
    y_audio = librosa.util.normalize(y_audio)

    # Small noise augmentation
    if np.random.rand() < 0.5:

        noise = np.random.normal(
            0,
            0.003,
            y_audio.shape
        )

        y_audio = y_audio + noise

    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=y_audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    return mfcc

# ============================================
# Pad / Truncate
# ============================================

def pad_or_truncate(mfcc):

    if mfcc.shape[1] < MAX_LEN:

        pad_width = MAX_LEN - mfcc.shape[1]

        mfcc = np.pad(
            mfcc,
            pad_width=((0, 0), (0, pad_width)),
            mode='constant'
        )

    else:

        mfcc = mfcc[:, :MAX_LEN]

    return mfcc

# ============================================
# Process Dataset
# ============================================

def process_class(class_name, label):

    folder = os.path.join(DATA_DIR, class_name)

    for file in os.listdir(folder):

        if file.endswith(".wav"):

            path = os.path.join(folder, file)

            try:

                mfcc = extract_mfcc(path)

                mfcc = pad_or_truncate(mfcc)

                X.append(mfcc)

                y.append(label)

                print("Processed:", file)

            except Exception as e:

                print("Error:", file)
                print(e)

# ============================================
# Main
# ============================================

if __name__ == "__main__":

    print("Processing danger class...")
    process_class("danger", 1)

    print("Processing normal class...")
    process_class("normal", 0)

    X_array = np.array(X)
    y_array = np.array(y)

    np.save("X.npy", X_array)
    np.save("y.npy", y_array)

    print("\n✅ Feature extraction completed")

    print("X shape:", X_array.shape)
    print("y shape:", y_array.shape)