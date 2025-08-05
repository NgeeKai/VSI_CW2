import streamlit as st
import cv2
from facial_expression import detect_expression
from asl_detection import detect_sign_letter

st.title("🧠 Facial & Gesture Recognition Interface")

mode = st.radio("Select Mode", ["Facial Expression", "ASL Letter Detection"])
run = st.checkbox("Activate Camera")

FRAME_WINDOW = st.image([])

cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    if mode == "Facial Expression":
        frame = detect_expression(frame)
    else:
        frame = detect_sign_letter(frame)

    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

cap.release()
