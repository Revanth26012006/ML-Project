import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input
import os

# ----------------------------------------------------
# ✅ Register custom layer (compatible across TF versions)
# ----------------------------------------------------
try:
    register_fn = tf.keras.saving.register_keras_serializable  # Newer TF (>=2.15)
except AttributeError:
    register_fn = tf.keras.utils.register_keras_serializable   # Older TF (<2.15)

@register_fn(package="Custom")
class RGBToGrayLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.image.rgb_to_grayscale(inputs)

print("🔧 Fixing cnn_emotion_model_daisee.keras ...")

custom_objects = {"RGBToGrayLayer": RGBToGrayLayer}

# ----------------------------------------------------
# Load model safely with custom objects
# ----------------------------------------------------
old_model = load_model(
    "model/cnn_emotion_model_daisee.keras",
    custom_objects=custom_objects,
    compile=False,
    safe_mode=False
)

# ----------------------------------------------------
# Rebuild model as clean graph
# ----------------------------------------------------
input_layer = Input(shape=(64, 64, 3), name="input_layer")
x = old_model(input_layer)
new_model = Model(inputs=input_layer, outputs=x, name="cnn_daisee_clean")

# ----------------------------------------------------
# Save cleaned version
# ----------------------------------------------------
os.makedirs("model_fixed", exist_ok=True)
new_model.save("model_fixed/cnn_emotion_model_daisee_fixed.keras")

print("✅ Model successfully cleaned and saved to: model_fixed/cnn_emotion_model_daisee_fixed.keras")
