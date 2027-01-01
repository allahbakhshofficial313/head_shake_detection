import customtkinter as ctk
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image, ImageTk
from collections import deque
import time
import urllib.request
import os
import threading

# ------------------ Appearance ------------------
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# ------------------ Config ------------------
MAX_HISTORY = 30
SHAKE_AMPLITUDE = 13
NOD_AMPLITUDE = 11
MIN_CROSSINGS = 2
COOLDOWN = 1.1

LANDMARK_IDS = [1, 152, 33, 263, 61, 291]
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)


class HeadPoseApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Head Pose + Shake / Nod Detector")
        self.geometry("1280x780")
        self.minsize(1100, 700)

        # State
        self.running = False
        self.cap = None
        self.landmarker = None
        self.detector = GestureDetector()
        self.shake_count = 0
        self.nod_count = 0
        self.last_shake = False
        self.last_nod = False
        self.fps = 0
        self.prev_time = time.time()

        self.create_ui()
        self.after(100, self.download_model_async)

    def create_ui(self):
        # ========== LEFT SIDE (Camera) ==========
        left_frame = ctk.CTkFrame(self, corner_radius=16)
        left_frame.pack(side="left", fill="both", expand=True, padx=15, pady=15)

        title = ctk.CTkLabel(left_frame, text="🎥  Live Camera", font=ctk.CTkFont(size=20, weight="bold"))
        title.pack(pady=(15, 8))

        self.video_label = ctk.CTkLabel(left_frame, text="", corner_radius=12)
        self.video_label.pack(padx=15, pady=5, fill="both", expand=True)

        self.status_label = ctk.CTkLabel(left_frame, text="Camera is Off", font=ctk.CTkFont(size=14))
        self.status_label.pack(pady=8)

        # ========== RIGHT SIDE (Dashboard) ==========
        right_frame = ctk.CTkFrame(self, width=380, corner_radius=16)
        right_frame.pack(side="right", fill="y", padx=(0, 15), pady=15)
        right_frame.pack_propagate(False)

        # Header
        header = ctk.CTkLabel(right_frame, text="📊  HEAD POSE", font=ctk.CTkFont(size=22, weight="bold"))
        header.pack(pady=(20, 15))

        # --- Angles Card ---
        angles_card = ctk.CTkFrame(right_frame, corner_radius=12)
        angles_card.pack(fill="x", padx=15, pady=8)

        self.yaw_label = ctk.CTkLabel(angles_card, text="Yaw:  0.0°", font=ctk.CTkFont(size=16))
        self.yaw_label.pack(anchor="w", padx=15, pady=(12, 2))
        self.yaw_bar = ctk.CTkProgressBar(angles_card, height=8, progress_color="#00D2FF")
        self.yaw_bar.pack(fill="x", padx=15, pady=(0, 8))
        self.yaw_bar.set(0.5)

        self.pitch_label = ctk.CTkLabel(angles_card, text="Pitch: 0.0°", font=ctk.CTkFont(size=16))
        self.pitch_label.pack(anchor="w", padx=15, pady=(4, 2))
        self.pitch_bar = ctk.CTkProgressBar(angles_card, height=8, progress_color="#FF6B6B")
        self.pitch_bar.pack(fill="x", padx=15, pady=(0, 8))
        self.pitch_bar.set(0.5)

        self.roll_label = ctk.CTkLabel(angles_card, text="Roll:  0.0°", font=ctk.CTkFont(size=16))
        self.roll_label.pack(anchor="w", padx=15, pady=(4, 2))
        self.roll_bar = ctk.CTkProgressBar(angles_card, height=8, progress_color="#4ECDC4")
        self.roll_bar.pack(fill="x", padx=15, pady=(0, 12))
        self.roll_bar.set(0.5)

        # --- Detection Cards ---
        self.shake_card = ctk.CTkFrame(right_frame, corner_radius=12, fg_color="#2b2b2b")
        self.shake_card.pack(fill="x", padx=15, pady=8)
        self.shake_status = ctk.CTkLabel(self.shake_card, text="⚪  SHAKE  •  Waiting", font=ctk.CTkFont(size=16, weight="bold"))
        self.shake_status.pack(pady=14)

        self.nod_card = ctk.CTkFrame(right_frame, corner_radius=12, fg_color="#2b2b2b")
        self.nod_card.pack(fill="x", padx=15, pady=8)
        self.nod_status = ctk.CTkLabel(self.nod_card, text="⚪  NOD  •  Waiting", font=ctk.CTkFont(size=16, weight="bold"))
        self.nod_status.pack(pady=14)

        # --- Counters ---
        counter_frame = ctk.CTkFrame(right_frame, corner_radius=12)
        counter_frame.pack(fill="x", padx=15, pady=8)

        self.shake_count_label = ctk.CTkLabel(counter_frame, text="Shakes: 0", font=ctk.CTkFont(size=15))
        self.shake_count_label.pack(side="left", expand=True, pady=12)

        self.nod_count_label = ctk.CTkLabel(counter_frame, text="Nods: 0", font=ctk.CTkFont(size=15))
        self.nod_count_label.pack(side="right", expand=True, pady=12)

        # --- FPS ---
        self.fps_label = ctk.CTkLabel(right_frame, text="FPS: 0.0", font=ctk.CTkFont(size=14))
        self.fps_label.pack(pady=6)

        # --- Buttons ---
        btn_frame = ctk.CTkFrame(right_frame, fg_color="transparent")
        btn_frame.pack(fill="x", padx=15, pady=15)

        self.start_btn = ctk.CTkButton(btn_frame, text="▶  Start Camera", height=42,
                                       font=ctk.CTkFont(size=15, weight="bold"),
                                       command=self.toggle_camera)
        self.start_btn.pack(fill="x", pady=(0, 8))

        self.reset_btn = ctk.CTkButton(btn_frame, text="↺  Reset Counters", height=38,
                                       fg_color="#444", hover_color="#555",
                                       command=self.reset_counters)
        self.reset_btn.pack(fill="x")

        # Footer
        footer = ctk.CTkLabel(right_frame, text="MediaPipe + OpenCV + CustomTkinter",
                              font=ctk.CTkFont(size=11), text_color="gray")
        footer.pack(side="bottom", pady=12)

    def download_model_async(self):
        def task():
            model_path = "face_landmarker.task"
            if not os.path.exists(model_path):
                self.status_label.configure(text="Downloading model...")
                url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
                urllib.request.urlretrieve(url, model_path)
            self.status_label.configure(text="Ready • Click Start Camera")
        threading.Thread(target=task, daemon=True).start()

    def create_landmarker(self):
        base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        return vision.FaceLandmarker.create_from_options(options)

    def toggle_camera(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.status_label.configure(text="❌ Camera not found")
                return
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.landmarker = self.create_landmarker()
            self.running = True
            self.start_btn.configure(text="⏹  Stop Camera", fg_color="#E74C3C", hover_color="#C0392B")
            self.status_label.configure(text="🟢 Camera Running")
            self.update_frame()
        else:
            self.running = False
            if self.cap:
                self.cap.release()
            if self.landmarker:
                self.landmarker.close()
            self.start_btn.configure(text="▶  Start Camera", fg_color=["#3B8ED0", "#1F6AA5"])
            self.status_label.configure(text="Camera Stopped")
            self.video_label.configure(image=None)

    def reset_counters(self):
        self.shake_count = 0
        self.nod_count = 0
        self.detector.reset()
        self.shake_count_label.configure(text="Shakes: 0")
        self.nod_count_label.configure(text="Nods: 0")
        self.shake_status.configure(text="⚪  SHAKE  •  Waiting")
        self.nod_status.configure(text="⚪  NOD  •  Waiting")
        self.shake_card.configure(fg_color="#2b2b2b")
        self.nod_card.configure(fg_color="#2b2b2b")

    def get_head_pose(self, shape, landmarks):
        h, w = shape[:2]
        image_points = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in LANDMARK_IDS], dtype=np.float64)
        focal = float(w)
        cam_matrix = np.array([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]], dtype=np.float64)
        success, rvec, _ = cv2.solvePnP(MODEL_POINTS, image_points, cam_matrix, np.zeros((4,1)), flags=cv2.SOLVEPNP_ITERATIVE)
        if not success:
            return None
        rmat, _ = cv2.Rodrigues(rvec)
        sy = np.sqrt(rmat[0,0]**2 + rmat[1,0]**2)
        if sy > 1e-6:
            yaw = np.degrees(np.arctan2(rmat[1,0], rmat[0,0]))
            pitch = np.degrees(np.arctan2(-rmat[2,0], sy))
            roll = np.degrees(np.arctan2(rmat[2,1], rmat[2,2]))
        else:
            yaw = np.degrees(np.arctan2(-rmat[1,2], rmat[1,1]))
            pitch = np.degrees(np.arctan2(-rmat[2,0], sy))
            roll = 0
        return yaw, pitch, roll

    def update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.after(15, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        yaw = pitch = roll = 0.0

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            pose = self.get_head_pose(frame.shape, landmarks)
            if pose:
                yaw, pitch, roll = pose
                self.detector.update(yaw, pitch, roll)

                # Draw landmarks
                h, w = frame.shape[:2]
                for lm in landmarks:
                    x, y = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (x, y), 1, (0, 255, 180), -1)

        # Update UI values
        self.yaw_label.configure(text=f"Yaw:  {yaw:6.1f}°")
        self.pitch_label.configure(text=f"Pitch: {pitch:6.1f}°")
        self.roll_label.configure(text=f"Roll:  {roll:6.1f}°")

        self.yaw_bar.set(np.clip((yaw + 45) / 90, 0, 1))
        self.pitch_bar.set(np.clip((pitch + 45) / 90, 0, 1))
        self.roll_bar.set(np.clip((roll + 45) / 90, 0, 1))

        # Shake / Nod status
        if self.detector.shake_active:
            self.shake_status.configure(text="🔴  SHAKE DETECTED")
            self.shake_card.configure(fg_color="#8B0000")
            if not self.last_shake:
                self.shake_count += 1
                self.shake_count_label.configure(text=f"Shakes: {self.shake_count}")
            self.last_shake = True
        else:
            self.shake_status.configure(text="⚪  SHAKE  •  Waiting")
            self.shake_card.configure(fg_color="#2b2b2b")
            self.last_shake = False

        if self.detector.nod_active:
            self.nod_status.configure(text="🟢  NOD DETECTED")
            self.nod_card.configure(fg_color="#006400")
            if not self.last_nod:
                self.nod_count += 1
                self.nod_count_label.configure(text=f"Nods: {self.nod_count}")
            self.last_nod = True
        else:
            self.nod_status.configure(text="⚪  NOD  •  Waiting")
            self.nod_card.configure(fg_color="#2b2b2b")
            self.last_nod = False

        # FPS
        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 * (1 / (now - self.prev_time + 1e-6))
        self.prev_time = now
        self.fps_label.configure(text=f"FPS: {self.fps:.1f}")

        # Show frame
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = img.resize((640, 480), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.after(10, self.update_frame)


class GestureDetector:
    def __init__(self):
        self.yaw_hist = deque(maxlen=MAX_HISTORY)
        self.pitch_hist = deque(maxlen=MAX_HISTORY)
        self.smoothed = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        self.last_shake_time = 0
        self.last_nod_time = 0
        self.shake_active = False
        self.nod_active = False

    def update(self, yaw, pitch, roll):
        a = 0.35
        self.smoothed["yaw"] = a * yaw + (1 - a) * self.smoothed["yaw"]
        self.smoothed["pitch"] = a * pitch + (1 - a) * self.smoothed["pitch"]
        self.yaw_hist.append(self.smoothed["yaw"])
        self.pitch_hist.append(self.smoothed["pitch"])

        now = time.time()
        if self._is_oscillation(self.yaw_hist, SHAKE_AMPLITUDE):
            if now - self.last_shake_time > COOLDOWN:
                self.shake_active = True
                self.last_shake_time = now
        elif now - self.last_shake_time > 0.7:
            self.shake_active = False

        if self._is_oscillation(self.pitch_hist, NOD_AMPLITUDE):
            if now - self.last_nod_time > COOLDOWN:
                self.nod_active = True
                self.last_nod_time = now
        elif now - self.last_nod_time > 0.7:
            self.nod_active = False

    def _is_oscillation(self, hist, thresh):
        if len(hist) < 12:
            return False
        vals = np.array(hist)
        if np.max(vals) - np.min(vals) < thresh:
            return False
        diffs = np.diff(vals)
        signs = np.sign(diffs)
        signs[np.abs(diffs) < 1.5] = 0
        nonzero = signs[signs != 0]
        return len(nonzero) >= 2 and np.sum(np.diff(nonzero) != 0) >= MIN_CROSSINGS

    def reset(self):
        self.yaw_hist.clear()
        self.pitch_hist.clear()
        self.shake_active = False
        self.nod_active = False


if __name__ == "__main__":
    app = HeadPoseApp()
    app.mainloop()