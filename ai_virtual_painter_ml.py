import cv2
import numpy as np
import mediapipe as mp
import joblib

# ==============================
# LOAD ML MODEL
# ==============================
model = joblib.load("gesture_model.pkl")

# ==============================
# MEDIAPIPE SETUP
# ==============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# ==============================
# VIDEO CAPTURE
# ==============================
cap = cv2.VideoCapture(0)

# ==============================
# VARIABLES
# ==============================
canvas = None
xp, yp = 0, 0

colors = [(255, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255)]
color_index = 0
draw_color = colors[color_index]

brush_thickness = 7
eraser_thickness = 50

# ==============================
# SMOOTHING FUNCTION
# ==============================
def smooth(prev, curr, alpha=0.2):
    return int(prev + alpha * (curr - prev))

# ==============================
# MAIN LOOP
# ==============================
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            h, w, c = frame.shape

            # Index finger tip
            x1 = int(hand_landmarks.landmark[8].x * w)
            y1 = int(hand_landmarks.landmark[8].y * h)

            # ==============================
            # PREPARE INPUT FOR ML MODEL
            # ==============================
            row = []
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

            prediction = model.predict([row])[0]

            # ==============================
            # GESTURE ACTIONS
            # ==============================

            # SELECT MODE
            if prediction == "select":
                xp, yp = 0, 0

                if y1 < 100:
                    if 0 < x1 < 160:
                        color_index = 0
                    elif 160 < x1 < 320:
                        color_index = 1
                    elif 320 < x1 < 480:
                        color_index = 2
                    elif 480 < x1 < 640:
                        color_index = 3

                    draw_color = colors[color_index]

            # DRAW MODE
            elif prediction == "draw":

                cv2.circle(frame, (x1, y1), 10, draw_color, cv2.FILLED)

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                x1_s = smooth(xp, x1)
                y1_s = smooth(yp, y1)

                cv2.line(frame, (xp, yp), (x1_s, y1_s), draw_color, brush_thickness)
                cv2.line(canvas, (xp, yp), (x1_s, y1_s), draw_color, brush_thickness)

                xp, yp = x1_s, y1_s

            # ERASE MODE
            elif prediction == "erase":
                cv2.circle(canvas, (x1, y1), eraser_thickness, (0, 0, 0), cv2.FILLED)

            # CLEAR SCREEN
            elif prediction == "clear":
                canvas = np.zeros_like(frame)

    # ==============================
    # MERGE CANVAS
    # ==============================
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    # ==============================
    # UI BAR
    # ==============================
    for i, col in enumerate(colors):
        cv2.rectangle(frame, (i * 160, 0), ((i + 1) * 160, 100), col, cv2.FILLED)

    cv2.putText(frame, "ML Gestures: draw | select | erase | clear",
                (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("AI Virtual Painter (ML)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()