import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model, Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, Lambda, GlobalAveragePooling2D, Layer
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================================================
# 1️⃣ Custom Safe Layer (replaces Lambda)
# =========================================================
class RGBToGrayLayer(Layer):
    def call(self, inputs):
        return tf.image.rgb_to_grayscale(inputs)

# =========================================================
# 2️⃣ Paths and Hyperparameters
# =========================================================
DAISEE_DATA_PATH = "datasets/processed/daisee_processed.npz"
MODEL_SAVE_PATH = "model/cnn_emotion_model_daisee.keras"
FER_MODEL_PATH = "model/fer2013_base_model.keras"  # optional base model

EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-4

# =========================================================
# 3️⃣ Load DAiSEE dataset
# =========================================================
print("🚀 Fine-tuning FER-2013 model on DAiSEE dataset...")

if not os.path.exists(DAISEE_DATA_PATH):
    raise FileNotFoundError(f"❌ DAiSEE dataset not found at {DAISEE_DATA_PATH}")

data = np.load(DAISEE_DATA_PATH)
print("📂 Found keys in npz:", data.files)

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]

print(f"📦 Loaded DAiSEE dataset:")
print(f"   Train: {X_train.shape}, {y_train.shape}")
print(f"   Val:   {X_val.shape}, {y_val.shape}")

# Normalize
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

# =========================================================
# 4️⃣ Define Model Architecture
# =========================================================
input_layer = Input(shape=(64, 64, 3), name="input_layer")

# Convert to grayscale safely
x = RGBToGrayLayer(name="to_grayscale")(input_layer)

# Resize to match FER input (48x48)
x = Lambda(
    lambda img: tf.image.resize(img, (48, 48)),
    output_shape=(48, 48, 1),
    name="resize_layer"
)(x)

# Try loading pretrained FER model if available
if os.path.exists(FER_MODEL_PATH):
    base_model = load_model(FER_MODEL_PATH)
    print("✅ Loaded base FER-2013 model")
else:
    # Simple CNN if base model not found
    base_model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(7, activation='softmax', name="emotion_logits")
    ])
    print("⚠️ Base FER-2013 model not found — using new CNN instead")

# Pass through base model
x = base_model(x)
x = Dropout(0.3)(x)
output = Dense(4, activation='softmax', name="engagement_output")(x)

model = Model(inputs=input_layer, outputs=output)

# =========================================================
# 5️⃣ Compile Model
# =========================================================
model.compile(optimizer=Adam(LR), loss="categorical_crossentropy", metrics=["accuracy"])

model.summary()

# =========================================================
# 6️⃣ Train the Model
# =========================================================
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss"),
    ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor="val_loss")
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks
)

# =========================================================
# 7️⃣ Save the Model
# =========================================================
model.save(MODEL_SAVE_PATH)
print(f"✅ Fine-tuned DAiSEE model saved to: {MODEL_SAVE_PATH}")
