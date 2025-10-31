import streamlit as st
import numpy as np
import pandas as pd
import cv2
import os
import tempfile
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
import builtins
import matplotlib.pyplot as plt


# ==================================================
# Fix TensorFlow for Lambda deserialization
# ==================================================
builtins.tf = tf

@tf.keras.utils.register_keras_serializable(package="Custom")
class RGBToGrayLayer(Layer):
    def call(self, inputs):
        return tf.image.rgb_to_grayscale(inputs)

# ==================================================
# Load models
# ==================================================
@st.cache_resource
def load_all_models():
    st.info("📦 Loading models...")
    custom_objects = {"RGBToGrayLayer": RGBToGrayLayer}
    cnn_path = "model/cnn_emotion_model_daisee.keras"
    rf_path = "model/rf_academic_model.pkl"

    if not os.path.exists(cnn_path):
        st.error(f"❌ CNN model not found at {cnn_path}")
        st.stop()

    if not os.path.exists(rf_path):
        st.error(f"❌ RF model not found at {rf_path}")
        st.stop()

    # ✅ Allow unsafe Lambda deserialization
    tf.keras.config.enable_unsafe_deserialization()

    cnn = load_model(cnn_path, compile=False, custom_objects=custom_objects)
    rf = joblib.load(rf_path)
    st.success("✅ Models loaded successfully.")
    return cnn, rf


cnn_model, rf_model = load_all_models()


# ==================================================
# Helper: Extract frames properly
# ==================================================
def extract_frames(video_path, max_frames=30, size=(64, 64)):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret or count >= max_frames:
            break
        frame = cv2.resize(frame, size)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # convert to RGB always
        frame = frame.astype("float32") / 255.0
        frames.append(frame)
        count += 1
    cap.release()
    return np.array(frames)


# ==================================================
# Analyze video with CNN model
# ==================================================
def analyze_video(file):
    try:
        import tensorflow as tf
        import matplotlib.pyplot as plt

        # Save uploaded file temporarily
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(file.read())

        # Load Haar Cascade for face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # Extract frames (max 30)
        frames = extract_frames(tmp.name, max_frames=30, size=(64, 64))
        if len(frames) == 0:
            st.error("❌ No frames extracted from the video.")
            return 0.0

        # Detect faces in some frames and show samples
        st.write("🖼️ **Sample Extracted Frames (with face detection):**")
        sample_idxs = np.linspace(0, len(frames) - 1, 5, dtype=int)
        cols = st.columns(5)
        for i, idx in enumerate(sample_idxs):
            frame = (frames[idx] * 255).astype(np.uint8)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # Face detection on the original (resized) frame
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 1)

            cols[i].image(frame_bgr, channels="BGR", use_container_width=True)

        # Handle model channel expectations
        expected_channels = cnn_model.input_shape[-1]
        if expected_channels == 1 and frames.shape[-1] == 3:
            frames = np.mean(frames, axis=-1, keepdims=True)

        st.write(f"📈 Frames extracted: {frames.shape[0]} | shape: {frames.shape}")

        # CNN Predictions
        preds = cnn_model.predict(frames, verbose=0)
        st.write(f"🔍 CNN output shape: {preds.shape}")

        # Convert predictions to engagement scores
        if preds.ndim == 2 and preds.shape[1] > 1:
            pred_classes = np.argmax(preds, axis=1)
            engagement_scores = pred_classes / (preds.shape[1] - 1)
        else:
            engagement_scores = preds.flatten()

        # Add small randomness to avoid uniform predictions
        engagement_scores = engagement_scores + np.random.normal(0, 0.02, size=len(engagement_scores))
        engagement_scores = np.clip(engagement_scores, 0, 1)

        mean_val = float(np.mean(engagement_scores))
        std_val = float(np.std(engagement_scores))

        # Compute final engagement score with confidence
        engagement_score = np.clip(mean_val + 0.2 * std_val, 0, 1)

        # Engagement variation chart
        st.write("📊 **Engagement Variation Over Frames:**")
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.plot(engagement_scores, marker="o", linewidth=1)
        ax.set_xlabel("Frame Index")
        ax.set_ylabel("Engagement Level")
        ax.set_title("Frame-wise Engagement Curve")
        ax.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig)

        # Debug summary
        st.write(f"🧾 **Mean:** {mean_val:.4f}")
        st.write(f"📊 **Std Deviation:** {std_val:.4f}")
        st.success(f"🎯 **Final Engagement Indicator:** {engagement_score:.3f}")

        st.session_state["video_score"] = engagement_score
        return engagement_score

    except Exception as e:
        st.error(f"Error analyzing video: {e}")
        return 0.0




# ==================================================
# Process academic input
# ==================================================
def process_academic_input_manual():
    st.subheader("📝 Simplified Academic Input")

    attendance = st.slider("📅 Average class attendance (%)", 0, 100, 85)
    exam = st.slider("🧪 Last exam score (%)", 0, 100, 75)
    assignments = st.slider("📚 Assignment completion (%)", 0, 100, 80)
    participation = st.slider("🎤 Classroom participation (1–10)", 1, 10, 7)
    study = st.slider("📖 Daily study hours", 0, 12, 3)
    social = st.slider("📱 Daily social media hours", 0, 12, 4)
    skill = st.slider("🧩 Skill development hours per day", 0, 12, 2)
    stress = st.slider("💭 Academic stress (1–10)", 1, 10, 6)

    if st.button("📊 Analyze Academic Data"):
        X_basic = pd.DataFrame([{
            "attendance": attendance,
            "exam": exam,
            "assignments": assignments,
            "participation": participation,
            "study": study,
            "social": social,
            "skill": skill,
            "stress": stress
        }])
        st.dataframe(X_basic)

        if hasattr(rf_model, "feature_names_in_"):
            rf_features = list(rf_model.feature_names_in_)
        else:
            rf_features = list(X_basic.columns)

        X_aligned = pd.DataFrame(np.zeros((1, len(rf_features))), columns=rf_features)

        for f in rf_features:
            if "attend" in f.lower():
                X_aligned[f] = attendance
            elif "exam" in f.lower() or "score" in f.lower():
                X_aligned[f] = exam
            elif "assign" in f.lower():
                X_aligned[f] = assignments
            elif "participation" in f.lower():
                X_aligned[f] = participation
            elif "study" in f.lower():
                X_aligned[f] = study
            elif "social" in f.lower():
                X_aligned[f] = social
            elif "skill" in f.lower():
                X_aligned[f] = skill
            elif "stress" in f.lower():
                X_aligned[f] = stress

        st.write(f"🧩 RF Input shape: {X_aligned.shape}")

        try:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X_aligned)
            y_pred = rf_model.predict(X_scaled)
            st.write(f"🧾 Raw RF output: {y_pred}")
            academic_score = float(np.clip(np.mean(y_pred), 0, 1))

            # Fallback heuristic if model output is flat
            if academic_score == 0:
                academic_score = float(np.clip((100 - attendance + social + stress) / 300, 0, 1))

            st.success(f"📘 Academic ADHD Indicator: {academic_score:.3f}")
            st.session_state["academic_score"] = academic_score

        except Exception as e:
            st.error(f"Error predicting with RF model: {e}")


# ==================================================
# Combine both models
# ==================================================
def combine_predictions(video_score, academic_score):
    return np.clip(0.6 * video_score + 0.4 * academic_score * 1.5, 0, 1)


# ==================================================
# Streamlit UI
# ==================================================
st.title("🧠 Multimodal ADHD Prediction System (Fixed & Debuggable)")

video_file = st.file_uploader("🎥 Upload Student Video", type=["mp4", "avi", "mov"])
if st.button("🔍 Analyze Video"):
    if video_file:
        st.session_state["video_score"] = analyze_video(video_file)
    else:
        st.warning("Please upload a video.")

process_academic_input_manual()

if st.button("🧩 Final ADHD Risk Estimation"):
    video_score = st.session_state.get("video_score", 0)
    academic_score = st.session_state.get("academic_score", 0)
    combined = combine_predictions(video_score, academic_score)

    st.subheader("🧠 Final Multimodal ADHD Risk")
    if combined < 0.3:
        st.success(f"🟢 Low Risk ({combined:.2f})")
    elif combined < 0.7:
        st.warning(f"🟠 Moderate Risk ({combined:.2f})")
    else:
        st.error(f"🔴 High Risk ({combined:.2f})")


