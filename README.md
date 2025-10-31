# 🎯 Multimodal ADHD Prediction System

### 🧠 Overview
This project predicts **potential ADHD risk** using **multimodal data**:
- 🎓 **Academic dataset** — cognitive, attendance, and performance features.
- 😀 **FER-2013 dataset** — facial expression emotion recognition.
- 🎥 **DAiSEE dataset** — engagement and attention from student videos.

Combining these models, the system provides an **attention risk probability**.

---

## 🗂️ Folder Structure

multimodal_adhd_prediction/
│
├── app/ # Streamlit web interface
│ ├── streamlit_app.py
│ ├── templates/
│ └── init.py
│
├── datasets/
│ ├── Students_Performance_data_set.xlsx
│ ├── fer2013/
│ │ ├── train/
│ │ │ ├── angry/
│ │ │ ├── happy/
│ │ │ └── ...
│ │ └── val/
│ ├── daisee/
│ │ ├── train/
│ │ ├── test/
│ │ └── validation/
│ └── processed/
│ ├── fer_train.npz
│ ├── daisee_train.npz
│ └── academic_cleaned.csv
│
├── preprocessing/
│ ├── preprocess_fer2013.py
│ ├── preprocess_daisee.py
│ ├── preprocess_academic.py
│ └── init.py
│
├── model/
│ ├── cnn_emotion_model_fer2013.py
│ ├── cnn_emotion_model_daisee.py
│ ├── rf_academic_model.py
│ ├── fusion_model.py
│ └── init.py
│
├── utils/
│ ├── video_utils.py
│ ├── fusion_utils.py
│ ├── academic_utils.py
│ ├── emotion_labels.json
│ └── init.py
│
├── notebooks/
│ ├── 1_FER_Training.ipynb
│ ├── 2_DAiSEE_FineTuning.ipynb
│ ├── 3_Academic_RF_Training.ipynb
│ └── 4_Fusion_Testing.ipynb
│
├── requirements.txt
├── main.py
└── README.md


---

## 🔄 Workflow

1. **Preprocessing**
   - `preprocess_academic.py` → cleans & encodes `Students_Performance_data_set.xlsx`
   - `preprocess_fer2013.py` → prepares 48×48 grayscale emotion images
   - `preprocess_daisee.py` → extracts video frames and labels from DAiSEE clips

   Output: `datasets/processed/`

2. **Model Training**
   - `cnn_emotion_model_fer2013.py` → trains base emotion CNN (7 classes)
   - `cnn_emotion_model_daisee.py` → fine-tunes on attention (Engagement)
   - `rf_academic_model.py` → trains academic performance regressor
   - `fusion_model.py` → merges both predictions (weighted fusion)

3. **Prediction**
   - Streamlit app accepts:
     - 🎥 Student video (`.avi`, `.mp4`)
     - 📘 Academic dataset (`.csv`, `.xlsx`)
   - Extracts features → runs both models → displays risk probability.

---

## ⚖️ Fusion Logic (Final ADHD Risk)

| Component | Model | Weight |
|------------|--------|---------|
| Academic Risk | Random Forest (academic) | **0.6** |
| Emotion Attention | CNN (DAiSEE fine-tuned) | **0.4** |
| **Final Score** | Weighted Sum | `0.6*A + 0.4*E` |

If final score > 0.5 → ⚠️ **Potential ADHD Risk**

---

## 🧮 Attribute Importance (Academic Model)
Top influential attributes from Random Forest (example importance):
| Attribute | Importance |
|------------|-------------|
| Average Attendance | 0.28 |
| Current CGPA | 0.25 |
| Number of Credits Completed | 0.18 |
| Co-curricular Activities | 0.12 |
| Internet Usage | 0.09 |
| Probation History | 0.08 |

*(These are automatically extracted from model feature importance plot.)*

---

## ▶️ Run Instructions

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Preprocess all datasets
python preprocessing/preprocess_academic.py
python preprocessing/preprocess_fer2013.py
python preprocessing/preprocess_daisee.py

# Step 3: Train models
python model/cnn_emotion_model_fer2013.py
python model/cnn_emotion_model_daisee.py
python model/rf_academic_model.py

# Step 4: Launch app
python -m streamlit run app/streamlit_app.py
