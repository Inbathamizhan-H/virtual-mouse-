import cv2
import math
import os
import time
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ----------------- SETUP -----------------

pyautogui.FAILSAFE = False

# Camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)

screen_w, screen_h = pyautogui.size()

# Load model safely
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)

# Mouse state
dragging = False
last_click_time = 0

# ----------------- HELPERS -----------------

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

# ----------------- MAIN LOOP -----------------

print("🖱️ Virtual Mouse Started (Press Q to Quit)")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        index_tip = hand[8]
        thumb_tip = hand[4]
        middle_tip = hand[12]

        # Move mouse
        mouse_x = int(index_tip.x * screen_w)
        mouse_y = int(index_tip.y * screen_h)
        pyautogui.moveTo(mouse_x, mouse_y, duration=0.01)

        pinch = distance(index_tip, thumb_tip)
        right_pinch = distance(middle_tip, thumb_tip)

        # LEFT CLICK (pinch)
        if pinch < 0.04 and time.time() - last_click_time > 0.5:
            pyautogui.click()
            last_click_time = time.time()

        # DRAG
        if pinch < 0.035:
            if not dragging:
                pyautogui.mouseDown()
                dragging = True
        else:
            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # RIGHT CLICK
        if right_pinch < 0.04:
            pyautogui.rightClick()
            time.sleep(0.4)

        # Visual feedback
        ix, iy = int(index_tip.x * w), int(index_tip.y * h)
        cv2.circle(frame, (ix, iy), 10, (0, 255, 0), -1)

    cv2.putText(frame, "Virtual Mouse (Mac) - Q to Quit",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (255, 255, 255), 2)

    cv2.imshow("Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------- CLEANUP -----------------

cap.release()
cv2.destroyAllWindows()
