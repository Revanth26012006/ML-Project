import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ===============================
# Load trained models
# ===============================
cnn_model = load_model("model/cnn_emotion_model_daisee.keras")
rf_model = joblib.load("model/rf_academic_model.pkl")

# ===============================
# Fusion weightage (tunable)
# ===============================
WEIGHT_EMOTION = 0.6   # emotional behavior importance
WEIGHT_ACADEMIC = 0.4  # academic pattern importance

def predict_final_risk(video_frames, academic_features):
    """
    Combine emotion model and academic model to predict ADHD risk.
    """
    # ----- 1️⃣ Emotion Prediction -----
    emotion_pred = cnn_model.predict(video_frames)
    engagement_score = np.mean(emotion_pred[:, 1])  # Engagement dimension (2nd output)
    
    # ----- 2️⃣ Academic Prediction -----
    academic_pred = rf_model.predict_proba(academic_features)[:, 1].mean()
    
    # ----- 3️⃣ Weighted Fusion -----
    final_score = (WEIGHT_EMOTION * engagement_score) + (WEIGHT_ACADEMIC * academic_pred)
    
    return final_score

if __name__ == "__main__":
    print("🚀 Fusion model ready for multimodal ADHD prediction.")
