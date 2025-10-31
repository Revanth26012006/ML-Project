# model/cnn_emotion_model_fer2013.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import numpy as np

def build_cnn(input_shape=(48, 48, 1), num_classes=7):
    model = Sequential([
        Conv2D(64, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_fer_model():
    data = np.load("datasets/processed/fer_train.npz")
    X, y = data["X_train"], data["y_train"]
    y_cat = to_categorical(y, num_classes=7)
    model = build_cnn()
    model.fit(X, y_cat, epochs=25, batch_size=64, validation_split=0.1)
    model.save("model/cnn_emotion_model_fer2013.keras")
    print("✅ FER-2013 model saved!")

if __name__ == "__main__":
    train_fer_model()
