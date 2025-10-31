# preprocessing/preprocess_fer2013.py
import cv2
import os
import numpy as np
from tqdm import tqdm

EMOTION_MAP = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5,
    "surprise": 6
}

def load_images_from_folder(base_folder):
    X, y = [], []
    for emotion, label in EMOTION_MAP.items():
        folder = os.path.join(base_folder, emotion)
        if not os.path.exists(folder):
            continue
        for file in tqdm(os.listdir(folder), desc=f"Processing {emotion}"):
            if file.lower().endswith((".jpg", ".png")):
                path = os.path.join(folder, file)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, (48, 48))
                X.append(img)
                y.append(label)
    return np.array(X), np.array(y)

def preprocess_fer2013(train_dir="datasets/fer2013/train",
                       output_path="datasets/processed/fer_train.npz"):
    print("🔹 Preprocessing FER-2013 dataset...")
    X_train, y_train = load_images_from_folder(train_dir)
    X_train = X_train.astype("float32") / 255.0
    X_train = np.expand_dims(X_train, -1)
    np.savez_compressed(output_path, X_train=X_train, y_train=y_train)
    print(f"✅ Saved FER2013 data → {output_path}")

if __name__ == "__main__":
    preprocess_fer2013()
