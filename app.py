import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

pyautogui.FAILSAFE = False

screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

prev_x, prev_y = 0, 0
smoothening = 7
last_click_time = 0

while True:
    success, frame = cap.read()

    if not success:
        print("Camera not found. Try changing VideoCapture(0) to VideoCapture(1).")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        lm = hand.landmark

        index_x = int(lm[8].x * w)
        index_y = int(lm[8].y * h)

        thumb_x = int(lm[4].x * w)
        thumb_y = int(lm[4].y * h)

        screen_x = np.interp(index_x, [80, w - 80], [0, screen_w])
        screen_y = np.interp(index_y, [80, h - 80], [0, screen_h])

        curr_x = prev_x + (screen_x - prev_x) / smoothening
        curr_y = prev_y + (screen_y - prev_y) / smoothening

        pyautogui.moveTo(curr_x, curr_y)
        prev_x, prev_y = curr_x, curr_y

        cv2.circle(frame, (index_x, index_y), 12, (255, 0, 255), cv2.FILLED)

        distance = np.hypot(index_x - thumb_x, index_y - thumb_y)

        if distance < 35 and time.time() - last_click_time > 0.8:
            pyautogui.click()
            last_click_time = time.time()
            cv2.putText(frame, "CLICK", (40, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    cv2.putText(frame, "Index finger = Move | Thumb + Index = Click | Q = Exit",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Hand Cursor AI", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()