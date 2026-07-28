import os
from collections import deque

import cv2
import numpy as np
from tensorflow import keras
import training_data_prep as tdp

classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATHS = [
    os.path.join(BASE_DIR, "models", "best_model.keras"),
    os.path.join(BASE_DIR, "models", "final_model.keras"),
    os.path.join(BASE_DIR, "models", "third_model.keras"),
    os.path.join(BASE_DIR, "models", "second_model.h5"),
    os.path.join(BASE_DIR, "models", "first_model.h5"),
]

def load_model():
    for model_path in MODEL_PATHS:
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}...")
            return keras.models.load_model(model_path)
    return None

def main():
    model = load_model()
    if model is None:
        print("No model found. Please train the model first.")
        return
        
    path = 'haarcascade_frontalface_default.xml'
    faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + path)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        raise IOError("Cannot open webcam")

    # --- TEMPORAL SLIDING WINDOW CONFIG ---
    WINDOW_SIZE = 10
    # Sliding window for raw probability distributions
    prob_window = deque(maxlen=WINDOW_SIZE)
    # --------------------------------------
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(grey, 1.1, 4, minSize=(60, 60))
        face_roi = None

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            pad = int(0.12 * max(w, h))
            x0 = max(x - pad, 0)
            y0 = max(y - pad, 0)
            x2 = min(x + w + pad, frame.shape[1])
            y2 = min(y + h + pad, frame.shape[0])

            cv2.rectangle(frame, (x0, y0), (x2, y2), (255, 0, 0), 2)
            face_roi = frame[y0:y2, x0:x2]
        else:
            prob_window.clear()

        if face_roi is not None:
            # Preprocessing
            final_image = tdp.preprocess_image(face_roi)
            final_image = np.expand_dims(final_image, axis=0)

            # Prediction
            preds = model.predict(final_image, verbose=0)[0]
            prob_window.append(preds)
            
            # --- TEMPORAL VELOCITY & SLIDING WINDOW LOGIC ---
            # 1. Compute Average Probabilities (Sliding Window)
            avg_preds = np.mean(prob_window, axis=0)
            
            # 2. Compute Velocity (Delta between current and previous average)
            if len(prob_window) > 1:
                # Difference between current frame and the window's average before this frame
                previous_avg = np.mean(list(prob_window)[:-1], axis=0)
                velocity = preds - previous_avg
                # Find which emotion is "surging" the fastest
                fastest_rising = classes[np.argmax(velocity)]
                velocity_magnitude = np.max(velocity)
            else:
                velocity_magnitude = 0
            
            # 3. Final Smoothed Decision
            emotion_idx = np.argmax(avg_preds)
            confidence = avg_preds[emotion_idx]
            sorted_preds = np.sort(avg_preds)
            margin = sorted_preds[-1] - sorted_preds[-2]
            
            # Heuristic: Require higher confidence for more stable results
            if confidence > 0.45 and margin > 0.08:
                status = classes[emotion_idx]
            elif confidence > 0.30:
                status = f"Uncertain: {classes[emotion_idx]}"
            else:
                status = "Searching..."

            # Display status on top left
            x1, y1, w1, h1 = 0, 0, 260, 85
            cv2.rectangle(frame, (x1, y1), (x1 + w1, y1 + h1), (0, 0, 0), -1)
            cv2.putText(frame, f"Emotion: {status}", (x1 + 10, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Conf: {confidence:.2f}", (x1 + 10, y1 + 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1)
            
            # Display velocity warning if a change is very sudden
            if velocity_magnitude > 0.15:
                cv2.putText(frame, "Sudden Change!", (x2+10, y0+20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255), 2)

            # Display probability bars for all classes (Smoothed)
            for i, (emotion, prob) in enumerate(zip(classes, avg_preds)):
                text = f"{emotion}: {prob:.2f}"
                width = int(prob * 150)
                # Background bar
                cv2.rectangle(frame, (10, 120 + i * 25), (10 + 150, 140 + i * 25), (50, 50, 50), -1)
                # Active bar
                color = (0, 255, 0) if i == emotion_idx else (200, 200, 200)
                cv2.rectangle(frame, (10, 120 + i * 25), (10 + width, 140 + i * 25), color, -1)
                cv2.putText(frame, text, (170, 138 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Facial Emotion Recognition (Temporal)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
