import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("danger_model.keras")

# Test on silence
silence = np.zeros((1, 40, 100, 1), dtype=np.float32)
pred = model.predict(silence, verbose=0)[0][0]
print(f"Keras silence confidence: {pred:.4f}")

# Test on random noise
noise = np.random.randn(1, 40, 100, 1).astype(np.float32) * 0.1
pred2 = model.predict(noise, verbose=0)[0][0]
print(f"Keras noise confidence: {pred2:.4f}")