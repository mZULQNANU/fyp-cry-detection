"""
BUILD MOBILE-READY MODEL
==========================
Wraps your trained CNN with MFCC extraction baked into the graph,
so the Android app can feed raw audio samples directly — no MFCC
code needed on the Kotlin side.

Run this in your FYP folder (where danger_model.keras already works):

    python build_mobile_model.py

Output:
    audio_model_mobile.tflite   <-- copy this into your Android app's
                                     assets/ folder
"""

import numpy as np
import tensorflow as tf

SAMPLE_RATE   = 16000
DURATION      = 3
NUM_SAMPLES   = SAMPLE_RATE * DURATION   # 48000 raw audio samples in
N_MFCC        = 40
MAX_FRAMES    = 100

# ==================================================
# STEP 1: Load your already-trained CNN
# ==================================================

print("Loading danger_model.keras ...")
trained_model = tf.keras.models.load_model("danger_model.keras")
print("Loaded. Input shape expected by CNN:", trained_model.input_shape)

# ==================================================
# STEP 2: Build MFCC extraction using TF ops
# (mirrors librosa.feature.mfcc as closely as possible)
# ==================================================

FRAME_LENGTH = 2048   # librosa default n_fft
FRAME_STEP   = 512     # librosa default hop_length
NUM_MEL_BINS = 128      # librosa default n_mels
FFT_LENGTH   = 2048

def audio_to_mfcc(audio):
    """
    audio: (NUM_SAMPLES,) float32 tensor, values in [-1, 1]
    returns: (1, 40, 100, 1) tensor matching CNN input
    """
    # Normalize (match librosa.util.normalize -> divide by max abs)
    max_val = tf.reduce_max(tf.abs(audio))
    max_val = tf.maximum(max_val, 1e-9)
    audio = audio / max_val

    # STFT
    stfts = tf.signal.stft(
        audio,
        frame_length=FRAME_LENGTH,
        frame_step=FRAME_STEP,
        fft_length=FFT_LENGTH,
    )
    spectrograms = tf.abs(stfts)

    # Mel filterbank
    num_spectrogram_bins = stfts.shape[-1]
    linear_to_mel = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=NUM_MEL_BINS,
        num_spectrogram_bins=num_spectrogram_bins,
        sample_rate=SAMPLE_RATE,
        lower_edge_hertz=0.0,
        upper_edge_hertz=SAMPLE_RATE / 2.0,
    )
    mel_spectrograms = tf.tensordot(spectrograms, linear_to_mel, 1)
    mel_spectrograms.set_shape(
        spectrograms.shape[:-1].concatenate(linear_to_mel.shape[-1:])
    )

    # Log mel spectrogram (log-amplitude, matches librosa's power_to_db spirit)
    log_mel_spectrograms = tf.math.log(mel_spectrograms + 1e-6)

    # MFCCs via DCT, keep first N_MFCC coefficients
    mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel_spectrograms)
    mfccs = mfccs[..., :N_MFCC]   # (time, n_mfcc)

    # Transpose to (n_mfcc, time) to match librosa's (40, T) convention
    mfccs = tf.transpose(mfccs)   # (40, time)

    # Pad or trim time axis to MAX_FRAMES
    cur_frames = tf.shape(mfccs)[1]

    def pad_fn():
        pad_amount = MAX_FRAMES - cur_frames
        return tf.pad(mfccs, [[0, 0], [0, pad_amount]])

    def trim_fn():
        return mfccs[:, :MAX_FRAMES]

    mfccs = tf.cond(cur_frames < MAX_FRAMES, pad_fn, trim_fn)
    mfccs.set_shape([N_MFCC, MAX_FRAMES])

    # Reshape to (1, 40, 100, 1) for the CNN
    mfccs = tf.reshape(mfccs, [1, N_MFCC, MAX_FRAMES, 1])
    return mfccs


# ==================================================
# STEP 3: Build the full wrapped model
# Input: raw audio (NUM_SAMPLES,)
# Output: single confidence score
# ==================================================

class CryDetectorMobile(tf.keras.Model):
    def __init__(self, cnn_model):
        super().__init__()
        self.cnn = cnn_model

    @tf.function(input_signature=[tf.TensorSpec(shape=[NUM_SAMPLES], dtype=tf.float32)])
    def call(self, raw_audio):
        mfcc = audio_to_mfcc(raw_audio)
        prediction = self.cnn(mfcc, training=False)
        return prediction[0]   # scalar confidence


wrapped = CryDetectorMobile(trained_model)

# ==================================================
# STEP 4: Quick sanity check before converting
# ==================================================

print("\nSanity check on silence and random noise...")
silence = np.zeros(NUM_SAMPLES, dtype=np.float32)
noise = (np.random.randn(NUM_SAMPLES) * 0.05).astype(np.float32)

pred_silence = wrapped(tf.constant(silence))
pred_noise = wrapped(tf.constant(noise))
print(f"  Silence confidence: {float(pred_silence[0]):.4f}  (expect near 0)")
print(f"  Noise confidence  : {float(pred_noise[0]):.4f}  (expect near 0)")

# Test on a real training file if available
import os
import librosa

test_dirs = ["data/danger", "data/normal"]
for d in test_dirs:
    if os.path.isdir(d):
        files = [f for f in os.listdir(d) if f.endswith(".wav")]
        if files:
            path = os.path.join(d, files[0])
            audio, _ = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
            if len(audio) < NUM_SAMPLES:
                audio = np.pad(audio, (0, NUM_SAMPLES - len(audio)))
            else:
                audio = audio[:NUM_SAMPLES]
            pred = wrapped(tf.constant(audio.astype(np.float32)))
            print(f"  {d}/{files[0]}: confidence = {float(pred[0]):.4f}")

# ==================================================
# STEP 5: Convert to TFLite
# ==================================================

print("\nConverting to TFLite (this defines a concrete function first)...")

concrete_func = wrapped.call.get_concrete_function()

converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], wrapped)
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS,   # needed for tf.signal ops (STFT, mel, mfcc)
]
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open("audio_model_mobile.tflite", "wb") as f:
    f.write(tflite_model)

print("\n✅ Saved: audio_model_mobile.tflite")
print(f"   Input : raw audio, shape [{NUM_SAMPLES}], float32, range [-1, 1]")
print(f"   Output: single float32 confidence score (>0.35 = cry)")
print("\n➡️  Copy audio_model_mobile.tflite into your Android app's assets/ folder")
