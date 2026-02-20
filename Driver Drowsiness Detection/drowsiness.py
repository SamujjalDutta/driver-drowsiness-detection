import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from playsound import playsound

# Configuration
EAR_THRESHOLD = 0.23       # Eye closure threshold
ALARM_TIME = 2             # Seconds eyes must remain closed
ALARM_SOUND = "alarm.wav"  # Ensure this file exists in same folder

# MediaPipe Setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark indices (MediaPipe FaceMesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Variables
closed_start = None
alarm_playing = False
prev_time = 0

cap = cv2.VideoCapture(0)


# Helper Functions
def euclidean(p1, p2):
    """Compute Euclidean distance between two points."""
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye):
    """Compute Eye Aspect Ratio (EAR)."""
    p1 = (landmarks[eye[0]].x, landmarks[eye[0]].y)
    p2 = (landmarks[eye[1]].x, landmarks[eye[1]].y)
    p3 = (landmarks[eye[2]].x, landmarks[eye[2]].y)
    p4 = (landmarks[eye[3]].x, landmarks[eye[3]].y)
    p5 = (landmarks[eye[4]].x, landmarks[eye[4]].y)
    p6 = (landmarks[eye[5]].x, landmarks[eye[5]].y)

    vertical1 = euclidean(p2, p6)
    vertical2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)

    if horizontal == 0:
        return 0.0

    return (vertical1 + vertical2) / (2.0 * horizontal)


def play_alarm():
    """Play alarm sound in separate thread."""
    global alarm_playing
    playsound(ALARM_SOUND)
    alarm_playing = False


# Main Loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # FPS Calculation
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    drowsy = False
    ear_value = 0

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Face Bounding Box
            xs = [int(lm.x * w) for lm in landmarks]
            ys = [int(lm.y * h) for lm in landmarks]
            cv2.rectangle(frame, (min(xs), min(ys)),
                          (max(xs), max(ys)), (0, 255, 0), 2)

            # EAR Calculation
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
            ear_value = (left_ear + right_ear) / 2.0

            # Drowsiness Logic
            if ear_value < EAR_THRESHOLD:
                if closed_start is None:
                    closed_start = time.time()

                if time.time() - closed_start >= ALARM_TIME:
                    drowsy = True
                    if not alarm_playing:
                        alarm_playing = True
                        threading.Thread(
                            target=play_alarm,
                            daemon=True
                        ).start()
            else:
                closed_start = None
                alarm_playing = False

    # Display UI
    status_text = "DROWSY!" if drowsy else "FOCUSED"
    color = (0, 0, 255) if drowsy else (0, 255, 0)

    cv2.putText(frame, status_text, (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    cv2.putText(frame, f"EAR: {ear_value:.2f}", (40, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(frame, f"FPS: {int(fps)}", (40, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    # ESC key to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
