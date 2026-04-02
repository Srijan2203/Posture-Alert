# 🧍 Posture Alert System

A real-time Computer Vision tool that monitors your sitting posture via webcam and alerts you when you start hunching. Built using **Python**, **OpenCV**, and **MediaPipe Pose** as part of the Computer Vision course (CSE3010) at VIT Bhopal.

---

## 🎯 Problem Statement

Students and professionals spend hours sitting at laptops without realising they are slowly hunching forward. Sustained forward head posture and rounded shoulders cause chronic neck and spinal pain — a widespread, underappreciated health issue. This system passively monitors posture in real time and alerts the user before the bad habit sets in.

---

## 🧠 How It Works

```
Webcam Frame
    │
    ▼
[1] MediaPipe Pose Estimation        ← detect 33 body landmarks
    │
    ▼
[2] Landmark Extraction              ← extract ears, shoulders, hips
    │
    ▼
[3] Geometric Angle Computation      ← neck angle, shoulder tilt, torso lean
    │
    ▼
[4] Threshold Comparison             ← compare against sensitivity presets
    │
    ▼
[5] HUD Overlay + Alert              ← visual feedback, border flash, console log
```

### Posture Checks

| Check | Landmarks Used | What It Detects |
|---|---|---|
| **Neck angle** | Ear → Shoulder → Vertical | Forward head posture |
| **Shoulder tilt** | Left shoulder ↔ Right shoulder | Raised / uneven shoulders |
| **Torso inclination** | Shoulder midpoint → Hip midpoint | Leaning / slouching forward |

### CV Concepts Applied

| Concept | Where Used |
|---|---|
| Real-time frame capture | OpenCV VideoCapture loop |
| Pose estimation | MediaPipe Pose (33-point skeleton) |
| Landmark pixel extraction | Normalised → pixel coordinate mapping |
| Geometric angle computation | Vector dot product, atan2 |
| Visual overlay rendering | cv2.putText, cv2.line, cv2.rectangle |
| Frame mirroring | cv2.flip for natural interaction |

---

## 🗂️ Project Structure

```
posture-alert/
├── posture_alert.py    # Main script — full pipeline
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### Prerequisites
- Python 3.8+
- A working webcam

### Install

```bash
git clone https://github.com/<your-username>/posture-alert.git
cd posture-alert
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run with default settings

```bash
python posture_alert.py
```

### Choose sensitivity level

```bash
python posture_alert.py --sensitivity high    # strict — good for dedicated focus sessions
python posture_alert.py --sensitivity low     # lenient — good for casual use
```

### Use a different camera

```bash
python posture_alert.py --cam 1
```

### Quit
Press **Q** in the video window.

---

## 🖥️ What You See

- **Green skeleton + GREEN banner** → Good posture
- **Yellow banner** → One issue detected (warning)
- **Red skeleton + RED border flash** → Multiple issues, alert triggered
- **Angle readouts** (neck, shoulder, torso) shown top-left
- **Session stats** — percentage of time in good posture shown bottom bar

---

## 📐 Sensitivity Presets

| Sensitivity | Neck threshold | Shoulder threshold | Torso threshold |
|---|---|---|---|
| `low` | 25° | 12° | 20° |
| `medium` (default) | 18° | 8° | 15° |
| `high` | 12° | 5° | 10° |

---

## 📌 Tips for Best Results

- Sit facing the camera with your full torso visible
- Ensure adequate lighting (MediaPipe works poorly in the dark)
- Position the camera at approximately eye level
- Wear clothing that contrasts with the background for better detection

---

## 🛠️ Possible Extensions

- Sound alert (beep) on bad posture detection
- Session logging to CSV for long-term posture trend analysis
- Calibration mode that learns your "personal good posture" baseline
- Mobile deployment via phone camera + Flask API

---

## 📚 References

- MediaPipe Pose Documentation: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
- OpenCV Documentation: https://docs.opencv.org
- National Institute of Neurological Disorders: Forward Head Posture and Cervical Health

---

## 👤 Author

Ishaan — VIT Bhopal | Computer Vision (CSE3010)
