def fuse_predictions(emotion_score, academic_score, weight_emotion=0.6, weight_academic=0.4):
    return (weight_emotion * emotion_score) + (weight_academic * academic_score)
