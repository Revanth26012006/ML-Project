import cv2

def extract_frames(video_path, img_size=(64, 64), skip_frames=10):
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % skip_frames == 0:
            frame = cv2.resize(frame, img_size)
            frames.append(frame)
        frame_idx += 1
    cap.release()
    return frames
