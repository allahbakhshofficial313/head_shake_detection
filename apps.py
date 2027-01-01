import time
import urllib.request
from pathlib import Path

import cv2
import customtkinter as ctk
import mediapipe as mp
import numpy as np
from PIL import Image
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).with_name("face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
FACE_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)


def ensure_model():
    if MODEL_PATH.exists():
        return
    temporary_path = MODEL_PATH.with_suffix(".task.download")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        temporary_path.replace(MODEL_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)


class GestureDetector:
    def __init__(self, threshold, cooldown=1.2):
        self.threshold = threshold
        self.cooldown = cooldown
        self.last_value = None
        self.last_direction = 0
        self.last_turn = None
        self.qualifying_swings = 0
        self.last_event = float("-inf")

    def update(self, value, now):
        if self.last_value is None:
            self.last_value = value
            return False

        delta = value - self.last_value
        direction = 1 if delta > 0 else -1 if delta < 0 else 0
        detected = False
        if direction and self.last_direction and direction != self.last_direction:
            if self.last_turn is not None and abs(self.last_value - self.last_turn) >= self.threshold:
                self.qualifying_swings += 1
                if self.qualifying_swings >= 2 and now - self.last_event >= self.cooldown:
                    detected = True
                    self.last_event = now
                    self.qualifying_swings = 0
            else:
                self.qualifying_swings = 0
            self.last_turn = self.last_value

        if direction:
            self.last_direction = direction
        self.last_value = value
        return detected

    def reset(self):
        self.last_value = None
        self.last_direction = 0
        self.last_turn = None
        self.qualifying_swings = 0
        self.last_event = float("-inf")


class HeadPoseEstimator:
    def __init__(self):
        ensure_model()
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.last_timestamp = -1
        self.smoothed_angles = None
        self.shake_detector = GestureDetector(threshold=18)
        self.nod_detector = GestureDetector(threshold=12)

    def process(self, frame):
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp = max(time.monotonic_ns() // 1_000_000, self.last_timestamp + 1)
        self.last_timestamp = timestamp
        result = self.landmarker.detect_for_video(image, timestamp)

        if not result.face_landmarks:
            self.smoothed_angles = None
            self.shake_detector.reset()
            self.nod_detector.reset()
            return frame, None, False, False

        landmarks = result.face_landmarks[0]
        image_points = np.array(
            [(landmarks[index].x * width, landmarks[index].y * height) for index in LANDMARK_IDS],
            dtype=np.float64,
        )
        focal_length = width
        camera_matrix = np.array(
            [
                [focal_length, 0.0, width / 2],
                [0.0, focal_length, height / 2],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        success, rotation_vector, _ = cv2.solvePnP(
            FACE_MODEL_POINTS,
            image_points,
            camera_matrix,
            np.zeros((4, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return frame, None, False, False

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        pitch, yaw, roll = cv2.RQDecomp3x3(rotation_matrix)[0]
        angles = np.array([yaw, pitch, roll], dtype=np.float64)
        if self.smoothed_angles is None:
            self.smoothed_angles = angles
        else:
            self.smoothed_angles = 0.35 * angles + 0.65 * self.smoothed_angles

        for landmark in landmarks:
            point = (int(landmark.x * width), int(landmark.y * height))
            cv2.circle(frame, point, 1, (90, 210, 255), -1)

        yaw, pitch, roll = self.smoothed_angles
        current_time = time.monotonic()
        shake = self.shake_detector.update(float(yaw), current_time)
        nod = self.nod_detector.update(float(pitch), current_time)
        return frame, (yaw, pitch, roll), shake, nod

    def close(self):
        self.landmarker.close()


class HeadGestureApp:
    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.root = ctk.CTk()
        self.root.title("Head Pose & Gesture Detection")
        self.root.geometry("1100x720")
        self.root.minsize(850, 600)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.capture = None
        self.estimator = None
        self.running = False
        self.shake_count = 0
        self.nod_count = 0
        self.video_image = ctk.CTkLabel(self.root, text="Camera is stopped", font=ctk.CTkFont(size=18))
        self.video_image.pack(fill="both", expand=True, padx=24, pady=(24, 12))

        self.status = ctk.CTkLabel(self.root, text="Camera stopped", text_color="#9ca3af")
        self.status.pack(pady=4)
        self.angles = ctk.CTkLabel(self.root, text="Yaw  --°     Pitch  --°     Roll  --°", font=ctk.CTkFont(size=20))
        self.angles.pack(pady=8)

        counters = ctk.CTkFrame(self.root)
        counters.pack(fill="x", padx=24, pady=10)
        self.shakes = ctk.CTkLabel(counters, text="Shakes: 0", font=ctk.CTkFont(size=18))
        self.shakes.pack(side="left", expand=True, pady=14)
        self.nods = ctk.CTkLabel(counters, text="Nods: 0", font=ctk.CTkFont(size=18))
        self.nods.pack(side="left", expand=True, pady=14)

        controls = ctk.CTkFrame(self.root, fg_color="transparent")
        controls.pack(pady=(4, 20))
        self.camera_button = ctk.CTkButton(controls, text="Start Camera", command=self.toggle_camera)
        self.camera_button.pack(side="left", padx=8)
        ctk.CTkButton(controls, text="Reset Counters", command=self.reset_counters).pack(side="left", padx=8)

    def toggle_camera(self):
        if self.running:
            self.stop_camera()
            return
        try:
            self.capture = cv2.VideoCapture(0)
            if not self.capture.isOpened():
                raise RuntimeError("Could not open the webcam.")
            self.status.configure(text="Loading face landmark model…")
            self.root.update_idletasks()
            self.estimator = HeadPoseEstimator()
            self.running = True
            self.camera_button.configure(text="Stop Camera")
            self.status.configure(text="Camera running")
            self.update_frame()
        except Exception as error:
            self.stop_camera()
            self.status.configure(text=f"Unable to start: {error}", text_color="#f87171")

    def update_frame(self):
        if not self.running:
            return
        success, frame = self.capture.read()
        if success:
            frame = cv2.flip(frame, 1)
            frame, angles, shake, nod = self.estimator.process(frame)
            if angles is None:
                self.status.configure(text="No face detected — move into view", text_color="#fbbf24")
                self.angles.configure(text="Yaw  --°     Pitch  --°     Roll  --°")
            else:
                self.status.configure(text="Face detected", text_color="#4ade80")
                yaw, pitch, roll = angles
                self.angles.configure(
                    text=f"Yaw  {yaw:+.1f}°     Pitch  {pitch:+.1f}°     Roll  {roll:+.1f}°"
                )
                if shake:
                    self.shake_count += 1
                    self.shakes.configure(text=f"Shakes: {self.shake_count}")
                if nod:
                    self.nod_count += 1
                    self.nods.configure(text=f"Nods: {self.nod_count}")

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            image.thumbnail((1000, 500))
            display_image = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
            self.video_image.configure(image=display_image, text="")
            self.video_image.image = display_image
        else:
            self.status.configure(text="Unable to read from the webcam", text_color="#f87171")
        self.root.after(15, self.update_frame)

    def stop_camera(self):
        self.running = False
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.estimator is not None:
            self.estimator.close()
            self.estimator = None
        if hasattr(self, "camera_button"):
            self.camera_button.configure(text="Start Camera")
        if hasattr(self, "status"):
            self.status.configure(text="Camera stopped", text_color="#9ca3af")
        if hasattr(self, "video_image"):
            self.video_image.configure(image=None, text="Camera is stopped")
        if hasattr(self, "angles"):
            self.angles.configure(text="Yaw  --°     Pitch  --°     Roll  --°")

    def reset_counters(self):
        self.shake_count = 0
        self.nod_count = 0
        self.shakes.configure(text="Shakes: 0")
        self.nods.configure(text="Nods: 0")

    def close(self):
        self.stop_camera()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    HeadGestureApp().run()
