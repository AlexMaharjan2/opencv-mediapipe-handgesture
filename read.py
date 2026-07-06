import cv2 as cv
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

capture = cv.VideoCapture(0)


def count_fingers(hand_landmarks, hand_label):
    landmarks = hand_landmarks.landmark
    fingers = []

    # Thumb - direction depends on which hand
    if hand_label == "Right":
            if landmarks[4].x < landmarks[2].x:
                fingers.append(1)
            else:
                fingers.append(0)
    else:  # Left
        if landmarks[4].x > landmarks[2].x:
            fingers.append(1)
        else:
            fingers.append(0)


    # Four fingers (same for both hands)
    tips = [8, 12, 16, 20]
    joints = [6, 10, 14, 18]
    for tip, joint in zip(tips, joints):
        if landmarks[tip].y < landmarks[joint].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)

def extract_landmarks(hand_landmarks):
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.append(lm.x)
        landmarks.append(lm.y)
        landmarks.append(lm.z)
    return landmarks

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=2) as hands:
    while True:
        isTrue, frame = capture.read()
        cv.putText
        if not isTrue:
            break

        frame = cv.flip(frame, 1)
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for i, (hand_landmarks, hand_info) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    hand_label = hand_info.classification[0].label
                    count = count_fingers(hand_landmarks, hand_label)

                    features = extract_landmarks(hand_landmarks)

                    y_pos = 80 + i * 100  # bigger gap

                    cv.putText(frame, f'{hand_label}: {count}', (10, y_pos),
                        cv.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        



        cv.imshow("Feed", frame)
        cv.setWindowProperty("Feed", cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)

        if cv.waitKey(20)&  0xFF==ord('q'):
            break

capture.release()
cv.destroyAllWindows()