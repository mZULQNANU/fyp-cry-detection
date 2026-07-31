import os
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight

# ==================================================
# SETTINGS
# ==================================================

DATASET_DIR = "data"
CRY_DIR     = os.path.join(DATASET_DIR, "danger")
NOT_CRY_DIR = os.path.join(DATASET_DIR, "normal")

SAMPLE_RATE = 16000
DURATION    = 3
N_MFCC      = 40
MAX_FRAMES  = 100

SUPPORTED = (".wav", ".mp3", ".ogg", ".flac", ".m4a")

# ==================================================
# FEATURE EXTRACTION
# ==================================================

def extract_mfcc_from_array(audio):
    try:
        audio = librosa.util.normalize(audio)
        mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        if mfcc.shape[1] < MAX_FRAMES:
            mfcc = np.pad(mfcc, ((0, 0), (0, MAX_FRAMES - mfcc.shape[1])))
        else:
            mfcc = mfcc[:, :MAX_FRAMES]
        return mfcc
    except:
        return None

def extract_mfcc(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
        if len(audio) < sr * 0.5:
            return None
        if np.max(np.abs(audio)) < 0.001:
            return None
        audio = librosa.util.normalize(audio)
        target_len = SAMPLE_RATE * DURATION
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        feat = extract_mfcc_from_array(audio)
        return feat, audio
    except Exception as e:
        print(f"  ⚠️  Error: {file_path}: {e}")
        return None, None

# ==================================================
# LOAD FOLDER
# ==================================================

def load_folder(folder_path, label, augment=False):
    X, y = [], []
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(SUPPORTED)]
    print(f"\n📂 Loading '{os.path.basename(folder_path)}' — {len(files)} files (label={label})")

    for fname in tqdm(files):
        path = os.path.join(folder_path, fname)
        result = extract_mfcc(path)
        if result is None or result[0] is None:
            continue
        feat, audio = result

        if feat is not None and audio is not None:
            X.append(feat)
            y.append(label)

            if augment and audio is not None:
                try:
                    # Augment 1: Add noise
                    noisy = audio + 0.005 * np.random.randn(len(audio))
                    f2 = extract_mfcc_from_array(noisy)
                    if f2 is not None:
                        X.append(f2)
                        y.append(label)

                    # Augment 2: Pitch shift
                    pitched = librosa.effects.pitch_shift(audio, sr=SAMPLE_RATE, n_steps=1)
                    f3 = extract_mfcc_from_array(pitched)
                    if f3 is not None:
                        X.append(f3)
                        y.append(label)
                except:
                    pass

    return X, y

# ==================================================
# PREPARE DATASET
# ==================================================

print("=" * 50)
print("STEP 1: Preparing Dataset")
print("=" * 50)

X_all, y_all = [], []

cx, cy = load_folder(CRY_DIR, label=1, augment=True)
X_all.extend(cx)
y_all.extend(cy)

nx, ny = load_folder(NOT_CRY_DIR, label=0, augment=False)
X_all.extend(nx)
y_all.extend(ny)

X = np.array(X_all)
y = np.array(y_all)

print(f"\n✅ Dataset ready:")
print(f"   Total samples : {len(X)}")
print(f"   Danger  (1)   : {np.sum(y == 1)}")
print(f"   Normal  (0)   : {np.sum(y == 0)}")

np.save("X.npy", X)
np.save("y.npy", y)
print("💾 Saved X.npy and y.npy")

# ==================================================
# TRAIN MODEL
# ==================================================

print("\n" + "=" * 50)
print("STEP 2: Training Model")
print("=" * 50)

X = X[..., np.newaxis].astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle class imbalance
classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight = dict(zip(classes, weights))
print(f"Class weights: {class_weight}")

# Build model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu',
                           input_shape=(40, 100, 1), padding='same'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Dropout(0.25),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Dropout(0.25),

    tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_auc', patience=5,
        restore_best_weights=True, mode='max'
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-6
    )
]

print("\n🚀 Training...")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    class_weight=class_weight,
    callbacks=callbacks
)

# ==================================================
# EVALUATE
# ==================================================

print("\n" + "=" * 50)
print("STEP 3: Evaluation")
print("=" * 50)

loss, accuracy, auc = model.evaluate(X_test, y_test)
print(f"   Test Accuracy : {accuracy:.4f}")
print(f"   Test AUC      : {auc:.4f}")

y_pred_probs = model.predict(X_test).flatten()
y_pred = (y_pred_probs > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print(f"  True Negatives  (normal correctly ignored) : {cm[0][0]}")
print(f"  False Positives (false alarms)             : {cm[0][1]}")
print(f"  False Negatives (missed dangers)           : {cm[1][0]}")
print(f"  True Positives  (danger correctly detected): {cm[1][1]}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['normal', 'danger']))

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history['accuracy'], label='Train')
ax1.plot(history.history['val_accuracy'], label='Validation')
ax1.set_title('Accuracy')
ax1.legend()
ax2.plot(history.history['loss'], label='Train')
ax2.plot(history.history['val_loss'], label='Validation')
ax2.set_title('Loss')
ax2.legend()
plt.tight_layout()
plt.savefig("training_plot.png")
plt.show()
print("📈 Plot saved: training_plot.png")

# ==================================================
# SAVE MODELS
# ==================================================

print("\n" + "=" * 50)
print("STEP 4: Saving Models")
print("=" * 50)

model.save("danger_model.keras")
print("💾 Saved: danger_model.keras")

# Export to TFLite
print("🔄 Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("audio_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Saved: audio_model.tflite")
print("\n🎉 Done! Now run: python live_detection.py")