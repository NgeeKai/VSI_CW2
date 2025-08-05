import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

mp_face = mp.solutions.face_detection

# Load pre-trained model (7 classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
model = load_model("facial_expression_model.h5")
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

def detect_expression(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.7).process(rgb)
    
    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            ih, iw, _ = frame.shape
            x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                         int(bboxC.width * iw), int(bboxC.height * ih)
            
            face_img = frame[y:y+h, x:x+w]
            if face_img.size == 0:
                continue

            face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            face_resized = cv2.resize(face_gray, (48, 48)) / 255.0
            face_input = np.expand_dims(face_resized, axis=[0, -1])

            prediction = model.predict(face_input)[0]
            emotion = labels[np.argmax(prediction)]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return frame
