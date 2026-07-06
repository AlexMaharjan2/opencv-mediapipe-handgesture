import cv2 as cv
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

capture = cv.VideoCapture(0)
cv.namedWindow("Collect Data", cv.WINDOW_NORMAL)
cv.resizeWindow("Collect Data", 960, 540)

gestures = {
    'h': 'hello',
    's': 'stop',
    'g': 'good',
    'm': 'my',
    'n': 'name',
    'i': 'is',
    'a': 'alex',
    'p': 'peace',
    'o': 'out'
}

# Create CSV file if it doesn't exist
csv_file = 'gesture_data.csv'
if not os.path.exists(csv_file):
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        header = [f'x{i}' for i in range(21)] + [f'y{i}' for i in range(21)] + [f'z{i}' for i in range(21)] + ['label']
        writer.writerow(header)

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

        # Instructions on screen
        cv.putText(frame, "H=Hello M=my N=name I=is A=Alex P=peace O=out", (10, 40),
           cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv.putText(frame, "Q=quit", (10, 70),
           cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv.imshow("Collect Data", frame)

        key = cv.waitKey(20) & 0xFF

        if key == ord('q'):
            break

        if key in [ord('h'), ord('m'), ord('n'), ord('i'), ord('a'), ord('p'), ord('o')]:
            if results.multi_hand_landmarks:
                gesture_label = gestures[chr(key)]
                features = extract_landmarks(results.multi_hand_landmarks[0])
                with open(csv_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(features + [gesture_label])
                print(f"Saved: {gesture_label}")
                # Flash green to confirm save
                cv.putText(frame, f"SAVED: {gesture_label}", (300, 300),
                           cv.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
                cv.imshow("Collect Data", frame)
                cv.waitKey(300)

capture.release()
cv.destroyAllWindows()