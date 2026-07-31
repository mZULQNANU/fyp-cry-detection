"""
RE-CONVERT MODEL FOR ANDROID COMPATIBILITY
=============================================
Your current audio_model.tflite uses FULLY_CONNECTED op version 12,
which the Android TFLite runtime (even at 2.16.1) doesn't recognize:

    "Didn't find op for builtin opcode 'FULLY_CONNECTED' version '12'.
     An older version of this builtin might be supported."

This happens when the Python-side TensorFlow/TFLite converter is newer
than the op-version support baked into the Android TFLite runtime
artifact. The fix is to force the converter to target an older,
widely-supported op set instead of bumping the Android side further
(which may require an impractically bleeding-edge runtime version).

Run this in your FYP folder (where danger_model.keras already exists):

    python reconvert_for_android.py

Output:
    audio_model_android.tflite   <-- copy this into app/src/main/assets/
                                      (replacing audio_model.tflite)
"""

import tensorflow as tf
import numpy as np

print("TensorFlow version:", tf.__version__)

print("\nLoading danger_model.keras ...")
model = tf.keras.models.load_model("danger_model.keras")
print("Input shape:", model.input_shape)

# ==================================================
# Convert with explicit, conservative settings
# ==================================================

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Do NOT use the DEFAULT optimizer here — quantization/optimization passes
# are often what introduces newer FULLY_CONNECTED op versions (e.g. v12
# supports per-channel quantization params that older runtimes don't
# recognize). Skipping optimizations keeps the op version lower.
converter.optimizations = []

# Restrict to only standard TFLite builtin ops (no SELECT_TF_OPS, no Flex,
# no experimental new-style ops) — this is the most universally-compatible
# op set available.
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

# Force float32 throughout (no int8/dynamic-range quantization), which
# avoids the quantized-FULLY_CONNECTED variants that pushed the op
# version up in the first place.
converter.target_spec.supported_types = [tf.float32]
converter.inference_input_type = tf.float32
converter.inference_output_type = tf.float32

print("\nConverting (no optimizations, builtins-only, float32)...")
tflite_model = converter.convert()

with open("audio_model_android.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Saved: audio_model_android.tflite")

# ==================================================
# Sanity check — confirm it still loads and predicts correctly
# ==================================================

print("\nSanity check with tf.lite.Interpreter (same as before)...")
interpreter = tf.lite.Interpreter(model_path="audio_model_android.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict(mfcc_input):
    interpreter.set_tensor(input_details[0]['index'], mfcc_input)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0][0]

silence = np.zeros((1, 40, 100, 1), dtype=np.float32)
noise = (np.random.randn(1, 40, 100, 1) * 0.1).astype(np.float32)

print(f"  Silence confidence: {predict(silence):.4f}  (expect near 0)")
print(f"  Noise confidence  : {predict(noise):.4f}  (expect near 0)")

import os
import librosa

for d, expected in [("data/danger", "high"), ("data/normal", "low")]:
    if os.path.isdir(d):
        files = [f for f in os.listdir(d) if f.endswith(".wav")]
        if files:
            path = os.path.join(d, files[0])
            audio, _ = librosa.load(path, sr=16000, duration=3, mono=True)
            target_len = 16000 * 3
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            audio = librosa.util.normalize(audio)
            mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
            if mfcc.shape[1] < 100:
                mfcc = np.pad(mfcc, ((0,0),(0,100-mfcc.shape[1])))
            else:
                mfcc = mfcc[:,:100]
            inp = mfcc.reshape(1,40,100,1).astype(np.float32)
            pred = predict(inp)
            print(f"  {d}/{files[0]} (expect {expected}): confidence = {pred:.4f}")

print("\n➡️  If these numbers look the same as your original audio_model.tflite,")
print("    copy audio_model_android.tflite into app/src/main/assets/")
print("    and rename it to audio_model.tflite (replacing the old one).")
