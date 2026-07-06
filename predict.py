import cv2 as cv
import mediapipe as mp
import pickle
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Load trained model
with open('gesture_model.pkl', 'rb') as f:
    model = pickle.load(f)

capture = cv.VideoCapture(0)
cv.namedWindow("Gesture Recognition", cv.WINDOW_NORMAL)
cv.resizeWindow("Gesture Recognition", 960, 540)

def extract_landmarks(hand_landmarks):
    landmarks = []
    wrist = hand_landmarks.landmark[0]  # use wrist as reference point
    for lm in hand_landmarks.landmark:
        landmarks.append(lm.x - wrist.x)  # relative x
        landmarks.append(lm.y - wrist.y)  # relative y
        landmarks.append(lm.z - wrist.z)  # relative z
    return landmarks

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while True:
        isTrue, frame = capture.read()
        if not isTrue:
            break

        frame = cv.flip(frame, 1)
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                features = extract_landmarks(hand_landmarks)
                prediction = model.predict([features])[0]

                cv.putText(frame, f'Gesture: {prediction}', (10, 60),
                           cv.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

        cv.imshow("Gesture Recognition", frame)

        if cv.waitKey(20) & 0xFF == ord('q'):
            break

capture.release()
cv.destroyAllWindows()