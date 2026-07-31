import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("danger_model.keras")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save TFLite model
with open("audio_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model created successfully!")
