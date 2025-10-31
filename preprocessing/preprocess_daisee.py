import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
from skimage.color import gray2rgb
from skimage.transform import resize

# Paths
data_dir = "datasets/daisee"
splits = ["Train", "Validation", "Test"]
label_columns = ["Boredom", "Engagement", "Confusion", "Frustration"]

FRAME_SKIP = 10  # extract every 10th frame
IMG_SIZE = (64, 64)

os.makedirs("datasets/processed", exist_ok=True)
processed = {}

for split in splits:
    print(f"\n🔹 Processing {split} split...")
    labels_path = os.path.join(data_dir, "Labels", f"{split}Labels.csv")
    if not os.path.exists(labels_path):
        print(f"⚠️ Missing label file: {labels_path}")
        continue

    df_labels = pd.read_csv(labels_path)
    df_labels.columns = df_labels.columns.str.strip()  # remove spaces

    if not all(col in df_labels.columns for col in label_columns + ["ClipID"]):
        print(f"⚠️ Missing expected columns in {split} CSV: {df_labels.columns.tolist()}")
        continue

    X, y = [], []

    for _, row in tqdm(df_labels.iterrows(), total=len(df_labels)):
        clip_id_full = str(row["ClipID"]).strip()
        subject_folder = clip_id_full[:6]
        clip_name = clip_id_full.split(".")[0]
        clip_folder = os.path.join(data_dir, split, subject_folder, clip_name)

        # Support both .avi and .mp4
        video_path = os.path.join(clip_folder, clip_id_full)
        if not os.path.exists(video_path):
            alt_path = video_path.replace(".avi", ".mp4")
            if os.path.exists(alt_path):
                video_path = alt_path
            else:
                continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"⚠️ Skipping unreadable video: {video_path}")
            continue

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % FRAME_SKIP == 0:
                if len(frame.shape) == 2 or frame.shape[2] == 1:
                    frame = gray2rgb(frame)
                frame_resized = resize(frame, IMG_SIZE)
                X.append(frame_resized.astype("float32"))
                y.append(row[label_columns].values.astype(np.float32))
            frame_count += 1
        cap.release()

    X = np.array(X)
    y = np.array(y)
    print(f"✅ {split} processed: {X.shape}, {y.shape}")
    processed[split] = (X, y)

# Save all splits together
output_path = "datasets/processed/daisee_processed.npz"
np.savez_compressed(
    output_path,
    X_train=processed.get("Train", (np.array([]),))[0],
    y_train=processed.get("Train", (np.array([]),))[1],
    X_val=processed.get("Validation", (np.array([]),))[0],
    y_val=processed.get("Validation", (np.array([]),))[1],
    X_test=processed.get("Test", (np.array([]),))[0],
    y_test=processed.get("Test", (np.array([]),))[1],
)

print(f"\n🎯 DAiSEE preprocessing complete. Saved to {output_path}")
