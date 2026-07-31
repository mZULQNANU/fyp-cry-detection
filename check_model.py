import tensorflow as tf
import numpy as np

interpreter = tf.lite.Interpreter(model_path="audio_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Feed pure silence
silence = np.zeros((1, 40, 100, 1), dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], silence)
interpreter.invoke()
pred = interpreter.get_tensor(output_details[0]['index'])[0][0]
print(f"Silence confidence: {pred:.4f}")

# Feed random noise
noise = np.random.randn(1, 40, 100, 1).astype(np.float32) * 0.1
interpreter.set_tensor(input_details[0]['index'], noise)
interpreter.invoke()
pred2 = interpreter.get_tensor(output_details[0]['index'])[0][0]
print(f"Random noise confidence: {pred2:.4f}")