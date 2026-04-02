"""
Posture Alert System
====================
Real-time webcam-based posture monitoring using MediaPipe Pose.
Detects forward head posture and shoulder imbalance, and alerts the user.

Usage:
    python posture_alert.py                  # run with webcam
    python posture_alert.py --cam 1          # use alternate camera index
    python posture_alert.py --sensitivity high   # stricter angle thresholds
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import time
import math


# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────

SENSITIVITY_PRESETS = {
    "low":    {"neck": 25, "shoulder": 12, "torso": 20},
    "medium": {"neck": 18, "shoulder": 8,  "torso": 15},
    "high":   {"neck": 12, "shoulder": 5,  "torso": 10},
}

# Alert cooldown: minimum seconds between repeated alerts
ALERT_COOLDOWN_SEC = 5

# Colours (BGR)
GREEN  = (50, 205, 50)
RED    = (0, 60, 220)
YELLOW = (0, 200, 255)
WHITE  = (255, 255, 255)
BLACK  = (0, 0, 0)
BLUE   = (220, 100, 30)


# ──────────────────────────────────────────────
# GEOMETRY HELPERS
# ──────────────────────────────────────────────

def calculate_angle(a, b, c):
    """
    Calculate the angle at point B formed by rays B→A and B→C.
    Points are (x, y) tuples. Returns angle in degrees.
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = math.degrees(math.acos(np.clip(cosine, -1.0, 1.0)))
    return angle


def angle_with_vertical(p1, p2):
    """
    Calculate the angle (in degrees) between the line p1→p2 and the vertical axis.
    Used for checking if shoulders are level or the torso is upright.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    # Angle from vertical: atan2(|dx|, |dy|)
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def midpoint(p1, p2):
    return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)


# ──────────────────────────────────────────────
# LANDMARK EXTRACTION
# ──────────────────────────────────────────────

def extract_landmarks(results, frame_w, frame_h):
    """
    Extract key body landmarks from MediaPipe Pose results.
    Returns a dict of (x_px, y_px) tuples, or None if not detected.

    Key landmark indices (MediaPipe Pose):
      0  = NOSE
      7  = LEFT_EAR
      8  = RIGHT_EAR
      11 = LEFT_SHOULDER
      12 = RIGHT_SHOULDER
      23 = LEFT_HIP
      24 = RIGHT_HIP
    """
    if not results.pose_landmarks:
        return None

    lm = results.pose_landmarks.landmark

    def to_px(idx):
        return (int(lm[idx].x * frame_w), int(lm[idx].y * frame_h))

    return {
        "nose":            to_px(0),
        "left_ear":        to_px(7),
        "right_ear":       to_px(8),
        "left_shoulder":   to_px(11),
        "right_shoulder":  to_px(12),
        "left_hip":        to_px(23),
        "right_hip":       to_px(24),
    }


# ──────────────────────────────────────────────
# POSTURE ANALYSIS
# ──────────────────────────────────────────────

def analyse_posture(lm, thresholds):
    """
    Compute posture angles and evaluate against thresholds.

    Checks:
      1. Neck angle: angle at shoulder between ear and a point directly above.
         Smaller = more upright head. Large angle = forward head posture.
      2. Shoulder tilt: angle of shoulder line from horizontal.
         Non-zero = uneven/raised shoulders.
      3. Torso inclination: angle of spine (shoulder-mid → hip-mid) from vertical.
         Non-zero = leaning forward.

    Returns:
        angles  : dict of computed angles (float, degrees)
        issues  : list of string descriptions of detected problems
        status  : "GOOD" | "WARNING" | "BAD"
    """
    angles = {}
    issues = []

    # 1. Neck / forward head angle
    # Use the ear, shoulder, and a reference point directly above the shoulder
    ear   = lm["left_ear"]
    lsho  = lm["left_shoulder"]
    above = (lsho[0], lsho[1] - 100)   # virtual point straight up from shoulder
    neck_angle = calculate_angle(ear, lsho, above)
    angles["neck"] = round(neck_angle, 1)

    if neck_angle > thresholds["neck"]:
        issues.append(f"Forward head posture (neck angle: {angles['neck']}°)")

    # 2. Shoulder tilt
    lsho_pt = lm["left_shoulder"]
    rsho_pt = lm["right_shoulder"]
    sho_tilt = angle_with_vertical(lsho_pt, rsho_pt)
    # Convert: shoulder line angle from vertical → from horizontal
    sho_tilt_from_horiz = abs(90 - sho_tilt) if sho_tilt <= 90 else abs(sho_tilt - 90)
    angles["shoulder"] = round(sho_tilt_from_horiz, 1)

    if sho_tilt_from_horiz > thresholds["shoulder"]:
        issues.append(f"Uneven shoulders (tilt: {angles['shoulder']}°)")

    # 3. Torso inclination
    sho_mid = midpoint(lsho_pt, rsho_pt)
    hip_mid = midpoint(lm["left_hip"], lm["right_hip"])
    torso_angle = angle_with_vertical(sho_mid, hip_mid)
    angles["torso"] = round(torso_angle, 1)

    if torso_angle > thresholds["torso"]:
        issues.append(f"Leaning forward (torso angle: {angles['torso']}°)")

    # Determine overall status
    if len(issues) == 0:
        status = "GOOD"
    elif len(issues) == 1:
        status = "WARNING"
    else:
        status = "BAD"

    return angles, issues, status


# ──────────────────────────────────────────────
# DRAWING / HUD
# ──────────────────────────────────────────────

def draw_hud(frame, lm, angles, issues, status, alert_active, good_seconds, total_seconds):
    """Draw skeleton, angles, status banner, and stats overlay onto the frame."""

    # ── Skeleton lines ──────────────────────────────
    skel_colour = GREEN if status == "GOOD" else (YELLOW if status == "WARNING" else RED)
    pairs = [
        ("left_ear",      "left_shoulder"),
        ("right_ear",     "right_shoulder"),
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder","right_hip"),
        ("left_hip",      "right_hip"),
    ]
    for a, b in pairs:
        cv2.line(frame, lm[a], lm[b], skel_colour, 2)

    # ── Landmark dots ───────────────────────────────
    for name, pt in lm.items():
        cv2.circle(frame, pt, 5, skel_colour, -1)
        cv2.circle(frame, pt, 5, WHITE, 1)

    # ── Status banner ────────────────────────────────
    h, w = frame.shape[:2]
    banner_colour = (30, 140, 30) if status == "GOOD" else (0, 100, 220) if status == "BAD" else (0, 140, 200)
    cv2.rectangle(frame, (0, 0), (w, 50), banner_colour, -1)
    status_text = f"Posture: {status}"
    if alert_active and status != "GOOD":
        status_text += "  ⚠ SIT STRAIGHT!"
    cv2.putText(frame, status_text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2)

    # ── Angle readouts ──────────────────────────────
    y = 70
    cv2.putText(frame, f"Neck:     {angles.get('neck', 0):5.1f} deg", (12, y),      cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
    cv2.putText(frame, f"Shoulder: {angles.get('shoulder', 0):5.1f} deg", (12, y+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
    cv2.putText(frame, f"Torso:    {angles.get('torso', 0):5.1f} deg",  (12, y+44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)

    # ── Issues list ─────────────────────────────────
    if issues:
        for i, issue in enumerate(issues):
            cv2.putText(frame, f"• {issue}", (12, h - 60 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1)

    # ── Session stats ────────────────────────────────
    pct = int((good_seconds / max(total_seconds, 1)) * 100)
    stats = f"Good posture: {pct}%  ({int(good_seconds)}s / {int(total_seconds)}s)"
    cv2.putText(frame, stats, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

    # ── Alert flash border ────────────────────────────
    if alert_active and status == "BAD":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 6)

    return frame


# ──────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────

def run(cam_index=0, sensitivity="medium"):
    thresholds = SENSITIVITY_PRESETS[sensitivity]
    print(f"[INFO] Starting Posture Alert System | Sensitivity: {sensitivity}")
    print(f"[INFO] Thresholds → neck: {thresholds['neck']}°  shoulder: {thresholds['shoulder']}°  torso: {thresholds['torso']}°")
    print("[INFO] Press Q to quit.")

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {cam_index}.")
        return

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1
    )

    last_alert_time = 0
    alert_active = False
    session_start = time.time()
    good_seconds = 0.0
    last_tick = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        frame = cv2.flip(frame, 1)  # Mirror for natural interaction
        frame_h, frame_w = frame.shape[:2]

        # Run MediaPipe Pose inference
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True

        now = time.time()
        total_seconds = now - session_start
        tick_delta = now - last_tick
        last_tick = now

        lm = extract_landmarks(results, frame_w, frame_h)

        if lm is None:
            cv2.putText(frame, "No person detected — move into frame", (20, frame_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
        else:
            angles, issues, status = analyse_posture(lm, thresholds)

            # Track good posture time
            if status == "GOOD":
                good_seconds += tick_delta

            # Trigger alert if bad posture and cooldown elapsed
            alert_active = False
            if status == "BAD" and (now - last_alert_time) > ALERT_COOLDOWN_SEC:
                alert_active = True
                last_alert_time = now
                print(f"[ALERT] Bad posture detected at {time.strftime('%H:%M:%S')}: {', '.join(issues)}")

            frame = draw_hud(frame, lm, angles, issues, status, alert_active, good_seconds, total_seconds)

        cv2.imshow("Posture Alert System — press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Session summary
    total = time.time() - session_start
    pct = int((good_seconds / max(total, 1)) * 100)
    print(f"\n[SESSION SUMMARY]")
    print(f"  Total time    : {int(total)}s")
    print(f"  Good posture  : {int(good_seconds)}s  ({pct}%)")
    print(f"  Poor posture  : {int(total - good_seconds)}s  ({100 - pct}%)")

    cap.release()
    pose.close()
    cv2.destroyAllWindows()


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time Posture Alert System using MediaPipe Pose")
    parser.add_argument("--cam", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--sensitivity", choices=["low", "medium", "high"], default="medium",
                        help="Alert sensitivity — high = stricter angle thresholds (default: medium)")
    args = parser.parse_args()
    run(cam_index=args.cam, sensitivity=args.sensitivity)
