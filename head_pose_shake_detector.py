#!/usr/bin/env python3
"""
Head Pose + Head Shake / Nod Detector (MediaPipe 1.x compatible)
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from collections import deque
import time
import sys
import urllib.request
import os

# -------------------------------------------------
# Configuration
# -------------------------------------------------
MAX_HISTORY = 25
SHAKE_AMPLITUDE = 14
NOD_AMPLITUDE = 12
MIN_CROSSINGS = 2
COOLDOWN_SEC = 1.2
SMOOTH_ALPHA = 0.35

LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)


def download_model():
    model_path = "face_landmarker.task"
    if not os.path.exists(model_path):
        print("Downloading face landmarker model (one-time)...")
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded successfully!")
    return model_path


def create_face_landmarker():
    model_path = download_model()
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return vision.FaceLandmarker.create_from_options(options)


def get_head_pose(image_shape, landmarks):
    h, w = image_shape[:2]

    image_points = np.array([
        (landmarks[idx].x * w, landmarks[idx].y * h)
        for idx in LANDMARK_IDS
    ], dtype=np.float64)

    focal_length = float(w)
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))

    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        yaw = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
    else:
        yaw = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll = 0.0

    return float(yaw), float(pitch), float(roll)


def detect_oscillation(history, amplitude_thresh, min_crossings=2):
    if len(history) < 12:
        return False

    values = np.array(history, dtype=np.float32)
    amplitude = float(np.max(values) - np.min(values))
    if amplitude < amplitude_thresh:
        return False

    diffs = np.diff(values)
    signs = np.sign(diffs)
    signs[np.abs(diffs) < 1.5] = 0
    nonzero = signs[signs != 0]
    if len(nonzero) < 2:
        return False

    crossings = np.sum(np.diff(nonzero) != 0)
    return crossings >= min_crossings


class GestureDetector:
    def __init__(self):
        self.yaw_hist = deque(maxlen=MAX_HISTORY)
        self.pitch_hist = deque(maxlen=MAX_HISTORY)
        self.smoothed = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        self.last_shake_time = 0.0
        self.last_nod_time = 0.0
        self.shake_active = False
        self.nod_active = False

    def update(self, yaw, pitch, roll):
        a = SMOOTH_ALPHA
        self.smoothed["yaw"] = a * yaw + (1 - a) * self.smoothed["yaw"]
        self.smoothed["pitch"] = a * pitch + (1 - a) * self.smoothed["pitch"]
        self.smoothed["roll"] = a * roll + (1 - a) * self.smoothed["roll"]

        self.yaw_hist.append(self.smoothed["yaw"])
        self.pitch_hist.append(self.smoothed["pitch"])

        now = time.time()

        if detect_oscillation(self.yaw_hist, SHAKE_AMPLITUDE, MIN_CROSSINGS):
            if now - self.last_shake_time > COOLDOWN_SEC:
                self.shake_active = True
                self.last_shake_time = now
        else:
            if now - self.last_shake_time > 0.8:
                self.shake_active = False

        if detect_oscillation(self.pitch_hist, NOD_AMPLITUDE, MIN_CROSSINGS):
            if now - self.last_nod_time > COOLDOWN_SEC:
                self.nod_active = True
                self.last_nod_time = now
        else:
            if now - self.last_nod_time > 0.8:
                self.nod_active = False

    def reset(self):
        self.yaw_hist.clear()
        self.pitch_hist.clear()
        self.smoothed = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        self.shake_active = False
        self.nod_active = False


def draw_hud(frame, detector, fps):
    h, w = frame.shape[:2]
    y = detector.smoothed["yaw"]
    p = detector.smoothed["pitch"]
    r = detector.smoothed["roll"]

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (320, 160), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"Yaw   : {y:6.1f}", (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)
    cv2.putText(frame, f"Pitch : {p:6.1f}", (25, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)
    cv2.putText(frame, f"Roll  : {r:6.1f}", (25, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)
    cv2.putText(frame, f"FPS   : {fps:4.1f}", (25, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    if detector.shake_active:
        cv2.rectangle(frame, (w // 2 - 160, 30), (w // 2 + 160, 90), (0, 0, 200), -1)
        cv2.putText(frame, "SHAKE DETECTED", (w // 2 - 130, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    if detector.nod_active:
        cv2.rectangle(frame, (w // 2 - 140, 100), (w // 2 + 140, 160), (0, 140, 0), -1)
        cv2.putText(frame, "NOD DETECTED", (w // 2 - 110, 142),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    cv2.putText(frame, "ESC/Q = quit   |   R = reset", (15, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)


def main():
    print("=" * 55)
    print("  Head Pose + Shake / Nod Detector")
    print("=" * 55)
    print("Starting webcam... look at the camera and move your head.")
    print("Press ESC or Q to quit, R to reset detection buffers.\n")

    landmarker = create_face_landmarker()
    detector = GestureDetector()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("ERROR: Could not open any webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            pose = get_head_pose(frame.shape, landmarks)

            if pose is not None:
                yaw, pitch, roll = pose
                detector.update(yaw, pitch, roll)

                h, w = frame.shape[:2]
                for idx in LANDMARK_IDS:
                    x = int(landmarks[idx].x * w)
                    y = int(landmarks[idx].y * h)
                    cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)

        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        draw_hud(frame, detector, fps)
        cv2.imshow("Head Pose + Shake Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q') or key == ord('Q'):
            break
        if key == ord('r') or key == ord('R'):
            detector.reset()
            print("History reset.")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("Stopped. Goodbye!")


if __name__ == "__main__":
    main()