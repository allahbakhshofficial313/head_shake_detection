# Head Pose + Shake / Nod Detection

A real-time computer vision application that estimates head orientation (yaw,
pitch, and roll) from a webcam and detects head shakes (No) and head nods
(Yes). The dashboard is built with CustomTkinter and uses MediaPipe Face
Landmarker and OpenCV.

## Features

- Real-time head-pose estimation using facial landmarks and OpenCV `solvePnP`
- Rule-based shake and nod detection with smoothed angles, amplitude thresholds,
  and cooldowns
- Live facial-landmark visualization
- Dark dashboard with live angles and shake/nod counters
- Automatic download of the MediaPipe Face Landmarker model on first launch

## Requirements

- Python 3.11 or newer
- A webcam
- The packages listed in `requirements.txt`

## Installation and launch

```bash
git clone https://github.com/allahbakhshofficial313/head_shake_detection.git
cd head_shake_detection
python -m pip install -r requirements.txt
python apps.py
```

The first launch downloads `face_landmarker.task` from Google's MediaPipe model
hosting to the project directory. The model file is generated locally and does
not need to be committed to the repository.

## How it works

1. OpenCV captures frames from the default webcam.
2. MediaPipe Face Landmarker detects facial landmarks in each frame.
3. Six facial points are passed to OpenCV `solvePnP` to estimate the head's
   rotation.
4. Yaw, pitch, and roll are smoothed with an exponential filter.
5. Temporal angle changes identify oscillating head gestures.

| Angle | Head movement | Gesture |
| --- | --- | --- |
| Yaw | Left and right rotation | Shake (No) |
| Pitch | Up and down movement | Nod (Yes) |
| Roll | Tilt toward a shoulder | — |

Gesture detection is geometric and rule-based; this project does not train a
custom model or use a custom dataset. Detection thresholds are tuned for
demonstration and may need adjustment for different cameras or users.

## Controls

| Action | How |
| --- | --- |
| Start or stop the webcam | Use the dashboard button |
| Reset gesture counts | Select **Reset Counters** |
| Quit | Close the window |

The camera is accessed locally by the application. Gesture counts are kept in
memory and are not exported.

## Technology

- Python
- MediaPipe Face Landmarker Tasks API
- OpenCV and NumPy
- CustomTkinter
- Pillow

## Possible applications

Accessibility and non-verbal communication, hands-free interfaces, interactive
education, gaming, and virtual meetings. This demonstration is not a medical or
driver-safety system.
