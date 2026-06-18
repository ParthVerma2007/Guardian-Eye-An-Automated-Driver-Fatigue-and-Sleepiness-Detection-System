"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          GUARDIAN EYE — Driver Fatigue Monitoring & Alert System            ║
║          Production Build  |  VIT Pune, Maharashtra  |  ASEP2 Project       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Architecture  :  NIR Preprocessing → YOLOv8-style ROI → MediaPipe 478-pt  ║
║                   FaceLandmarker → EAR / MAR / PERCLOS / Head-Pose →        ║
║                   Causal LSTM + Self-Attention → Alert State Machine         ║
║  Deployment    :  Pure local, single file — Twilio alerts in deploy mode     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  CLI USAGE                                                                   ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║  Live spatial visualiser (webcam, debug HUD + mesh overlay):                 ║
║    python guardian_eye.py --mode live                                        ║
║    python guardian_eye.py --mode live --cam 1                                ║
║                                                                              ║
║  Video snippet analyser (headless, audit log to console + CSV):              ║
║    python guardian_eye.py --mode test --input /path/to/video.mp4            ║
║                                                                              ║
║  Jury demonstration (clean display + Twilio WhatsApp / Voice alerts):       ║
║    python guardian_eye.py --mode deploy                                      ║
║    python guardian_eye.py --mode deploy --cam 1                              ║
║                                                                              ║
║  Simulated NIR feed (no camera hardware required, any mode):                 ║
║    python guardian_eye.py --mode live  --sim                                 ║
║    python guardian_eye.py --mode deploy --sim                                ║
║                                                                              ║
║  Install:                                                                    ║
║    pip install opencv-python numpy torch mediapipe twilio                    ║
║                                                                              ║
║  Twilio env vars (required for --mode deploy alerts):                        ║
║    export TWILIO_ACCOUNT_SID="ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"            ║
║    export TWILIO_AUTH_TOKEN="your_auth_token"                                ║
║    export TWILIO_WHATSAPP_FROM="whatsapp:+14155238886"                       ║
║    export TO_PHONE_NUMBER="+919XXXXXXXXX"                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# STDLIB IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import csv
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# THIRD-PARTY IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import cv2
import numpy as np
import torch
import torch.nn as nn


# ══════════════════════════════════════════════════════════════════════════════
# TWILIO ENVIRONMENT CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
# Set the four variables below via shell environment before running --mode deploy.
# You may also hard-code values here for local testing only — never commit
# credentials to source control.
#
#   Windows PowerShell:
#     $env:TWILIO_ACCOUNT_SID   = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
#     $env:TWILIO_AUTH_TOKEN    = "your_auth_token_here"
#     $env:TWILIO_WHATSAPP_FROM = "whatsapp:+14155238886"
#     $env:TO_PHONE_NUMBER      = "+919XXXXXXXXX"
#
#   Linux / macOS bash:
#     export TWILIO_ACCOUNT_SID="ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
#     export TWILIO_AUTH_TOKEN="your_auth_token_here"
#     export TWILIO_WHATSAPP_FROM="whatsapp:+14155238886"
#     export TO_PHONE_NUMBER="+919XXXXXXXXX"
#
# TWILIO_ACCOUNT_SID   : Twilio account SID — starts with "AC".
# TWILIO_AUTH_TOKEN     : Twilio auth token from console.twilio.com.
# TWILIO_WHATSAPP_FROM  : Your Twilio WhatsApp sender in "whatsapp:+1XXXXXXXXXX"
#                         format.  Sandbox default: "whatsapp:+14155238886".
# TWILIO_VOICE_FROM     : A Twilio voice-capable phone number in E.164 format
#                         used as the caller ID for outbound calls (optional —
#                         falls back to stripping "whatsapp:" from WHATSAPP_FROM).
# TO_PHONE_NUMBER       : Fleet manager / emergency contact in E.164 format.
#                         Receives both WhatsApp messages AND voice calls.
#
# If TWILIO_ACCOUNT_SID or TO_PHONE_NUMBER are empty, Twilio alerts are silently
# disabled with a console warning at startup — all other features continue normally.
# ──────────────────────────────────────────────────────────────────────────────
TWILIO_ACCOUNT_SID   = "AC8e196bf287c9cde1ca775784217582e5"
TWILIO_AUTH_TOKEN    = "1f3b3f57e13420a10e010bf9b7ae0da2"
TWILIO_WHATSAPP_FROM = "whatsapp:+16598370505"
TO_PHONE_NUMBER      = "+9199309751759"
# TWILIO_VOICE_FROM is read inline in TwilioAlertDispatcher._place_voice_call()

# Derived: Twilio requires the "whatsapp:" scheme prefix on the destination too
_TWILIO_WHATSAPP_TO  = f"whatsapp:{TO_PHONE_NUMBER}" if TO_PHONE_NUMBER else ""


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — SYSTEM CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

class Config:
    """Central configuration registry.  All numeric tuning knobs live here."""

    # ── Camera & frame timing ─────────────────────────────────────────────────
    FRAME_WIDTH   = 640
    FRAME_HEIGHT  = 480
    TARGET_FPS    = 20                  # Also sets LSTM temporal resolution

    # ── MediaPipe Tasks model ─────────────────────────────────────────────────
    MODEL_URL  = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    MODEL_PATH = "face_landmarker.task"

    # ── 478-point FaceMesh landmark indices ───────────────────────────────────
    # 6-point EAR rings (Soukupová & Čech 2016, mapped to MediaPipe mesh)
    LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
    # 20-point MAR ring (upper + lower lip contour)
    MOUTH_IDX     = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
                     291, 375, 321, 405, 314, 17,  84, 181,  91, 146]
    # 6 stable anatomical landmarks for solvePnP head-pose
    # [nose-tip, chin, L-eye-outer, R-eye-outer, L-mouth-corner, R-mouth-corner]
    POSE_IDX      = [1, 152, 33, 263, 61, 291]

    # ── 3-D canonical face model (mm) for solvePnP ───────────────────────────
    FACE_3D = np.array([
        (  0.0,   0.0,   0.0),
        (  0.0, -63.6, -12.5),
        (-43.3,  32.7, -26.0),
        ( 43.3,  32.7, -26.0),
        (-28.9, -28.9, -24.1),
        ( 28.9, -28.9, -24.1),
    ], dtype=np.float64)

    # ── NIR Preprocessing ─────────────────────────────────────────────────────
    CLAHE_CLIP_LIMIT    = 2.0
    CLAHE_TILE_GRID     = (8, 8)
    GLARE_THRESHOLD     = 240           # Pixel intensity treated as blown-out
    BILATERAL_D         = 9             # Bilateral filter diameter
    BILATERAL_SIGMA     = 75
    LOW_LUMI_THRESHOLD  = 80            # Mean frame brightness → trigger gamma
    GAMMA_VALUE         = 1.4           # Gamma expansion exponent

    # ── PERCLOS ───────────────────────────────────────────────────────────────
    PERCLOS_WINDOW_SEC  = 30            # Sliding window length (seconds)
    EAR_CLOSURE_RATIO   = 0.70          # Fraction of baseline EAR = "closed"
    CALIBRATION_SEC     = 5             # Open-eye baseline measurement window

    # ── Head-pose fatigue thresholds (degrees) ────────────────────────────────
    PITCH_NOD_THRESHOLD = -20.0
    YAW_DRIFT_THRESHOLD =  40.0

    # ── LSTM temporal model architecture ─────────────────────────────────────
    SEQ_LEN      = 60                   # 3 seconds @ 20 FPS
    INPUT_FEATS  = 9
    LSTM_HIDDEN  = 64
    LSTM_LAYERS  = 2

    # ── Alert thresholds (PERCLOS fractions, not percent) ─────────────────────
    ALERT_1_PERCLOS     = 0.15          # 15 %  → Level 1 Warning
    ALERT_2_PERCLOS     = 0.25          # 25 %  → Level 2 Danger
    ALERT_3_PERCLOS     = 0.35          # 35 %  → Level 3 Critical
    ALERT_2_MICROSLEEP  = 0.70          # LSTM probability gate for L2
    ALERT_3_MICROSLEEP  = 0.85          # LSTM probability gate for L3

    # ── Alert hysteresis — level must persist this long before firing ─────────
    ALERT_1_HOLD = 1.5
    ALERT_2_HOLD = 0.8
    ALERT_3_HOLD = 0.3

    # ── Cooldown between repeat alerts of the same level (seconds) ────────────
    ALERT_COOLDOWN = {1: 5.0, 2: 3.0, 3: 1.0}

    # ── Visual overlay colours (BGR) ─────────────────────────────────────────
    COLOR_NORMAL   = ( 70, 200,  70)    # Green
    COLOR_WARNING  = (  0, 200, 240)    # Amber-yellow
    COLOR_DANGER   = (  0, 130, 255)    # Orange
    COLOR_CRITICAL = (  0,  40, 255)    # Red
    COLOR_MESH     = ( 60, 220, 120)    # Eye / mouth ring colour
    COLOR_EYE_RING = ( 30, 200, 255)    # Highlighted eyelid ring
    COLOR_MOUTH    = (200,  80, 255)    # Highlighted mouth ring

    # ── Fleet event log CSV ───────────────────────────────────────────────────
    LOG_FILE   = "fatigue_events.csv"
    LOG_FIELDS = ["Timestamp", "Confirmed_Alert_Level",
                  "PERCLOS_Score", "Microsleep_Probability"]

    # ── Audio beep frequencies per level (Hz) — cross-platform ───────────────
    BEEP_FREQ = {1: 880, 2: 1320, 3: 1760}
    BEEP_DUR  = {1: 300, 2: 500,  3: 700}   # milliseconds


cfg = Config()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — MODEL AUTO-DOWNLOAD
# ══════════════════════════════════════════════════════════════════════════════

def ensure_model() -> None:
    """Download face_landmarker.task (~30 MB) if not already cached locally."""
    if os.path.exists(cfg.MODEL_PATH):
        return
    print("[Model] Downloading face_landmarker.task (~30 MB) …")
    try:
        urllib.request.urlretrieve(cfg.MODEL_URL, cfg.MODEL_PATH)
        print(f"[Model] Saved → {cfg.MODEL_PATH}")
    except Exception as exc:
        sys.exit(
            f"[Model] Download failed: {exc}\n"
            f"[Model] Manual: wget {cfg.MODEL_URL}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — NIR PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class IRPreprocessor:
    """
    4-stage illumination-invariant pipeline for 850 nm NIR grayscale video.

    Stage 1 — Glare Suppression (Inpainting)
        Detects blown-out headlight / windshield reflection pixels above
        GLARE_THRESHOLD.  Morphologically dilates the mask and heals the
        region with Navier-Stokes inpainting (cv2.INPAINT_NS), preserving
        surrounding eyelid texture needed for EAR computation.

    Stage 2 — Bilateral Filter
        Edge-preserving noise reduction.  Unlike Gaussian blur, bilateral
        filtering maintains sharp eyelid boundaries — critical for accurate
        MediaPipe landmark localisation.

    Stage 3 — CLAHE (Contrast Limited Adaptive Histogram Equalisation)
        Locally boosts contrast in dark cabin regions without over-amplifying
        already-bright areas.  Operates on 8 × 8 tile grid.

    Stage 4 — Adaptive Gamma Correction
        Applied only when mean frame luminance < LOW_LUMI_THRESHOLD (night
        driving).  Uses a LUT-based power-law transform to recover mid-tones
        without clipping highlights.
    """

    def __init__(self) -> None:
        self._clahe  = cv2.createCLAHE(
            clipLimit    = cfg.CLAHE_CLIP_LIMIT,
            tileGridSize = cfg.CLAHE_TILE_GRID,
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        # Pre-compute gamma LUT once (avoids per-frame alloc)
        self._gamma_lut = np.array(
            [(i / 255.0) ** (1.0 / cfg.GAMMA_VALUE) * 255 for i in range(256)],
            dtype=np.uint8,
        )

    def _suppress_glare(self, gray: np.ndarray) -> np.ndarray:
        _, mask = cv2.threshold(gray, cfg.GLARE_THRESHOLD, 255, cv2.THRESH_BINARY)
        mask    = cv2.dilate(mask, self._kernel, iterations=1)
        if cv2.countNonZero(mask) == 0:
            return gray
        return cv2.inpaint(gray, mask, 3, cv2.INPAINT_NS)

    def process(self, raw: np.ndarray) -> np.ndarray:
        """
        Args:
            raw: BGR or grayscale uint8 frame from camera / video source.
        Returns:
            Preprocessed single-channel uint8 grayscale frame ready for
            MediaPipe inference.
        """
        gray  = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw.copy()
        frame = self._suppress_glare(gray)           # Stage 1 — Glare
        frame = cv2.bilateralFilter(                 # Stage 2 — Bilateral
            frame, cfg.BILATERAL_D,
            cfg.BILATERAL_SIGMA, cfg.BILATERAL_SIGMA,
        )
        frame = self._clahe.apply(frame)             # Stage 3 — CLAHE
        if np.mean(frame) < cfg.LOW_LUMI_THRESHOLD:  # Stage 4 — Gamma (conditional)
            frame = cv2.LUT(frame, self._gamma_lut)
        return frame


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — MEDIAPIPE TASKS FACE LANDMARKER
# ══════════════════════════════════════════════════════════════════════════════

class TasksFaceLandmarker:
    """
    MediaPipe Tasks FaceLandmarker — VIDEO running mode (synchronous).

    Why VIDEO mode (not LIVE_STREAM)?
    LIVE_STREAM is async: results are delivered via a callback and the caller
    continues immediately.  VIDEO mode blocks detect_for_video() until the
    result is ready — giving us deterministic per-frame results that are
    required for the PERCLOS sliding window and LSTM temporal buffer.

    Timestamp design:
    detect_for_video() requires strictly monotonically increasing integer
    millisecond timestamps.  We derive them from frame_index × (1000/FPS)
    rather than wall-clock time to stay stable even when a preprocessing burst
    (e.g. large glare inpainting) causes transient frame-rate dips.

    Output:
    np.ndarray of shape (478, 2) — pixel-space [x, y] coordinates for the
    full FaceLandmarker 478-point mesh, or None if no face is detected.
    """

    def __init__(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python        import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )
        self._mp      = mp
        self._img_fmt = mp.ImageFormat.SRGB
        opts = FaceLandmarkerOptions(
            base_options                          = BaseOptions(model_asset_path=cfg.MODEL_PATH),
            running_mode                          = RunningMode.VIDEO,
            num_faces                             = 1,
            min_face_detection_confidence         = 0.45,
            min_face_presence_confidence          = 0.45,
            min_tracking_confidence               = 0.45,
            output_face_blendshapes               = False,
            output_facial_transformation_matrixes = False,
        )
        self._detector  = FaceLandmarker.create_from_options(opts)
        self._frame_idx = 0
        print("[MediaPipe] FaceLandmarker Tasks API (VIDEO mode) — ready.")

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Detect 478 landmarks in one BGR frame.  Returns (478,2) or None."""
        rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._img_fmt, data=rgb)
        ts_ms    = int(self._frame_idx * (1000.0 / cfg.TARGET_FPS))
        self._frame_idx += 1
        result   = self._detector.detect_for_video(mp_image, ts_ms)
        if not result.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        return np.array(
            [[lm.x * w, lm.y * h] for lm in result.face_landmarks[0]],
            dtype=np.float32,
        )  # shape: (478, 2)

    def close(self) -> None:
        self._detector.close()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — LANDMARK GEOMETRY UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def compute_ear(pts: np.ndarray) -> float:
    """
    Eye Aspect Ratio (Soukupová & Čech, 2016).

    EAR = (‖p2-p6‖ + ‖p3-p5‖) / (2 · ‖p1-p4‖)

    pts: (6, 2) ordered ring — [outer, upper-L, upper-R, inner, lower-R, lower-L]
    Returns scalar EAR; approaches 0 as the eye closes.
    Typical open-eye range: 0.25 – 0.35
    """
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return float((A + B) / (2.0 * C + 1e-6))


def compute_mar(pts: np.ndarray) -> float:
    """
    Mouth Aspect Ratio — analogous to EAR for yawn detection.

    pts: (20, 2) lip landmark ring.
    Sustained high MAR values indicate fatigue-related yawning.
    """
    A = np.linalg.norm(pts[13] - pts[19])
    B = np.linalg.norm(pts[14] - pts[18])
    C = np.linalg.norm(pts[15] - pts[17])
    D = np.linalg.norm(pts[12] - pts[16])
    return float((A + B + C) / (2.0 * D + 1e-6))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — PERCLOS CALCULATOR
# ══════════════════════════════════════════════════════════════════════════════

class PERCLOSCalculator:
    """
    Percentage of Eye Closure (PERCLOS) — primary clinical fatigue indicator.

    PERCLOS = T_closed / T_total × 100

    T_closed : frames where EAR < (baseline_EAR × EAR_CLOSURE_RATIO)
    T_total  : total frames in the sliding observation window

    Per-driver personalised baseline calibration is performed during the first
    CALIBRATION_SEC seconds.  The median open-eye EAR is recorded and used as
    the individual reference, preventing false positives for drivers with
    anatomically lower natural EAR (deep-set eyes, partial ptosis).

    The PERCLOS value is returned as a fraction [0.0 – 1.0].
    Threshold reference: 0.15 (15 %) = onset of drowsiness.
    """

    def __init__(self) -> None:
        n                = cfg.PERCLOS_WINDOW_SEC * cfg.TARGET_FPS
        self._ear_buf    = deque(maxlen=n)
        self._calib_buf  = deque(maxlen=cfg.CALIBRATION_SEC * cfg.TARGET_FPS)
        self._threshold  = 0.20         # Default; overwritten after calibration
        self._calibrated = False

    def calibrate(self, ear: float) -> None:
        self._calib_buf.append(ear)
        if (not self._calibrated
                and len(self._calib_buf) == self._calib_buf.maxlen):
            baseline         = float(np.median(list(self._calib_buf)))
            self._threshold  = baseline * cfg.EAR_CLOSURE_RATIO
            self._calibrated = True
            print(f"[PERCLOS] Calibrated — baseline EAR={baseline:.3f}  "
                  f"closure threshold={self._threshold:.3f}")

    def update(self, ear: float) -> float:
        self._ear_buf.append(ear)
        if len(self._ear_buf) < 10:
            return 0.0
        closed = sum(1 for e in self._ear_buf if e < self._threshold)
        return closed / len(self._ear_buf)

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def threshold(self) -> float:
        return self._threshold


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — HEAD POSE ESTIMATOR (solvePnP + Kalman)
# ══════════════════════════════════════════════════════════════════════════════

class HeadPoseEstimator:
    """
    3-D head pose estimation via solvePnP + Kalman filter smoothing.

    Uses 6 anatomically stable landmarks (visible at up to ±45° yaw) matched
    against a canonical 3-D face model.  Euler angles (pitch, yaw, roll) are
    extracted from the rotation matrix via the Rodrigues transform.

    A 6-state Kalman filter [pitch, yaw, roll, Δpitch, Δyaw, Δroll] smooths
    the output at 20 FPS, compensating for transient landmark jitter and
    brief occlusions without introducing noticeable lag.

    Fatigue indicators:
    • pitch < −20°  → head nodding forward (falling asleep)
    • |yaw|  > 40°  → extreme head turn (distraction or near-collapse)
    """

    def __init__(self) -> None:
        focal   = float(cfg.FRAME_WIDTH)
        cx, cy  = cfg.FRAME_WIDTH / 2.0, cfg.FRAME_HEIGHT / 2.0
        self._cam  = np.array([[focal, 0, cx],
                                [0, focal, cy],
                                [0,     0,  1]], dtype=np.float64)
        self._dist = np.zeros((4, 1))
        self._kf   = self._build_kalman()

    @staticmethod
    def _build_kalman() -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(6, 3)     # state=[p,y,r,Δp,Δy,Δr]  meas=[p,y,r]
        dt = 1.0 / cfg.TARGET_FPS
        kf.transitionMatrix = np.eye(6, dtype=np.float32)
        for i in range(3):
            kf.transitionMatrix[i, i + 3] = dt
        kf.measurementMatrix   = np.zeros((3, 6), dtype=np.float32)
        np.fill_diagonal(kf.measurementMatrix, 1.0)
        kf.processNoiseCov     = np.eye(6, dtype=np.float32) * 1e-5
        kf.measurementNoiseCov = np.eye(3, dtype=np.float32) * 1e-2
        kf.errorCovPost        = np.eye(6, dtype=np.float32)
        return kf

    def estimate(self, pts_2d: np.ndarray) -> tuple[float, float, float] | None:
        """
        Args:
            pts_2d: (6, 2) pixel landmarks in POSE_IDX order.
        Returns:
            (pitch, yaw, roll) in degrees, Kalman-smoothed, or None on failure.
        """
        ok, rvec, _ = cv2.solvePnP(
            cfg.FACE_3D, pts_2d.astype(np.float64),
            self._cam, self._dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None
        R, _  = cv2.Rodrigues(rvec)
        sy    = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        pitch = math.degrees(math.atan2(-R[2, 0], sy))
        yaw   = math.degrees(math.atan2( R[1, 0], R[0, 0]))
        roll  = math.degrees(math.atan2( R[2, 1], R[2, 2]))
        meas  = np.array([[pitch], [yaw], [roll]], np.float32)
        self._kf.correct(meas)
        pred  = self._kf.predict()
        return float(pred[0][0]), float(pred[1][0]), float(pred[2][0])

    @staticmethod
    def is_nodding_off(pitch: float, yaw: float) -> bool:
        return (pitch < cfg.PITCH_NOD_THRESHOLD
                or abs(yaw) > cfg.YAW_DRIFT_THRESHOLD)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — CAUSAL LSTM + SELF-ATTENTION TEMPORAL MODEL
# ══════════════════════════════════════════════════════════════════════════════

class FatigueTemporalModel(nn.Module):
    """
    Two-layer causal LSTM with Multi-Head Self-Attention for microsleep
    probability estimation.

    Input  : (batch=1, SEQ_LEN=60, INPUT_FEATS=9)
    Output : (batch=1, 1) — microsleep probability ∈ [0, 1]

    9-dimensional feature vector per frame:
      [ear_l, ear_r, mar,
       pitch/90, yaw/90, roll/90,
       blink_velocity, head_velocity, perclos_local]

    Why self-attention on top of LSTM?
    The LSTM hidden state weights all 60 frames equally at the final timestep.
    The Multi-Head Attention layer allows the model to focus on the most
    diagnostically significant moments — typically the closure-onset ramp and
    the snap-back recovery — which is essential for distinguishing genuine
    micro-sleep from deliberate long blinks or reading-gaze depression.

    bidirectional=False enforces causality: on-device inference has no
    access to future frames, so the model may only attend to the past.

    NOTE: This model ships with random initialised weights.  To load a
    pre-trained checkpoint, uncomment and call:
        model.load_state_dict(torch.load("fatigue_lstm.pth", map_location="cpu"))
    """

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size    = cfg.INPUT_FEATS,
            hidden_size   = cfg.LSTM_HIDDEN,
            num_layers    = cfg.LSTM_LAYERS,
            batch_first   = True,
            dropout       = 0.3,
            bidirectional = False,          # Causal — no future frames on device
        )
        self.attn = nn.MultiheadAttention(
            embed_dim   = cfg.LSTM_HIDDEN,
            num_heads   = 4,
            batch_first = True,
            dropout     = 0.1,
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.LSTM_HIDDEN, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _  = self.lstm(x)
        att, _  = self.attn(out, out, out)
        return self.head(att[:, -1, :])     # Classify at last timestep


class TemporalFeatureBuffer:
    """Rolling deque that assembles the 60-frame input tensor for the LSTM."""

    def __init__(self) -> None:
        self._buf: deque[list[float]] = deque(maxlen=cfg.SEQ_LEN)

    def push(self, ear_l: float, ear_r: float, mar: float,
             pitch: float, yaw: float, roll: float,
             blink_vel: float, head_vel: float, perclos_local: float) -> None:
        self._buf.append([
            float(ear_l), float(ear_r), float(mar),
            pitch / 90.0, yaw / 90.0, roll / 90.0,
            float(blink_vel), float(head_vel), float(perclos_local),
        ])

    def ready(self) -> bool:
        return len(self._buf) == cfg.SEQ_LEN

    def as_tensor(self) -> torch.Tensor:
        return torch.tensor(list(self._buf), dtype=torch.float32).unsqueeze(0)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — ALERT STATE MACHINE
# ══════════════════════════════════════════════════════════════════════════════

class AlertStateMachine:
    """
    Two-stage filter preventing false / oscillating alerts.

    Stage 1 — Hysteresis:
        A raw alert level must be held continuously for N seconds before
        being promoted to a confirmed alert.  This filters out transient
        single-frame EAR dips caused by deliberate blinks or camera jitter.

    Stage 2 — Cooldown:
        Once a level is confirmed and fired, the same level is silenced for
        M seconds.  Prevents repetitive alarm fatigue in sustained events.

    Returns the confirmed alert level (0 = normal, 1/2/3 = escalating severity)
    or 0 during hysteresis hold or cooldown periods.
    """

    _HOLD = {1: cfg.ALERT_1_HOLD, 2: cfg.ALERT_2_HOLD, 3: cfg.ALERT_3_HOLD}

    def __init__(self) -> None:
        self._candidate  = 0
        self._since: float | None = None
        self._last_fired = {1: 0.0, 2: 0.0, 3: 0.0}

    def update(self, raw: int) -> int:
        now = time.monotonic()
        if raw != self._candidate:
            self._candidate = raw
            self._since     = now if raw > 0 else None
        if self._candidate == 0 or self._since is None:
            return 0
        if now - self._since < self._HOLD.get(self._candidate, 999):
            return 0                         # Still in hysteresis hold
        lvl = self._candidate
        if now - self._last_fired[lvl] < cfg.ALERT_COOLDOWN[lvl]:
            return 0                         # In cooldown
        self._last_fired[lvl] = now
        return lvl


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — CROSS-PLATFORM SOFTWARE AUDIO ALERT ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class SoftwareAlertEngine:
    """
    Non-blocking, multi-threaded audio alert system.

    All alert tones are fired on background daemon threads so the main 20 FPS
    CV loop is never stalled by audio I/O.  A private queue + worker thread
    ensures tones are serialised without piling up (requests beyond the queue
    capacity are dropped to prevent latency buildup).

    Platform support:
      Windows  — winsound.Beep(freq, duration_ms)
      macOS    — `afplay /System/Library/Sounds/Ping.aiff`  (or system beep)
      Linux    — `paplay` (PulseAudio) or `aplay` (ALSA) with a generated WAV

    The cross-platform WAV generator synthesises a pure sine wave at the
    target frequency, written to /tmp, and played with the appropriate
    platform command — no third-party audio library required.
    """

    _SYSTEM = platform.system()

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[int, int]] = queue.Queue(maxsize=2)
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def trigger(self, level: int) -> None:
        """Non-blocking: enqueue an audio tone for the given alert level."""
        freq = cfg.BEEP_FREQ.get(level, 880)
        dur  = cfg.BEEP_DUR.get(level,  300)
        try:
            self._q.put_nowait((freq, dur))
        except queue.Full:
            pass  # Drop tone rather than block the CV loop

    def _run(self) -> None:
        while True:
            freq, dur = self._q.get()
            self._play(freq, dur)

    def _play(self, freq: int, dur_ms: int) -> None:
        try:
            if self._SYSTEM == "Windows":
                import winsound
                winsound.Beep(freq, dur_ms)
            elif self._SYSTEM == "Darwin":
                # macOS: use afplay on a generated WAV file
                wav_path = self._generate_wav(freq, dur_ms)
                subprocess.run(["afplay", wav_path],
                               check=False, capture_output=True)
                os.unlink(wav_path)
            else:
                # Linux: try paplay → aplay → terminal bell fallback
                wav_path = self._generate_wav(freq, dur_ms)
                played   = False
                for cmd in (["paplay", wav_path], ["aplay", "-q", wav_path]):
                    try:
                        subprocess.run(cmd, check=True, capture_output=True,
                                       timeout=dur_ms / 1000.0 + 1.0)
                        played = True
                        break
                    except (FileNotFoundError, subprocess.CalledProcessError,
                            subprocess.TimeoutExpired):
                        pass
                if not played:
                    print("\a", end="", flush=True)   # Terminal bell fallback
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass
        except Exception as exc:
            print(f"[Audio] Tone error (non-fatal): {exc}")

    @staticmethod
    def _generate_wav(freq: int, dur_ms: int) -> str:
        """Write a pure-sine WAV to /tmp and return its path."""
        import struct, wave, tempfile
        sample_rate = 44100
        n_samples   = int(sample_rate * dur_ms / 1000)
        amplitude   = 24000
        samples     = [
            int(amplitude * math.sin(2 * math.pi * freq * i / sample_rate))
            for i in range(n_samples)
        ]
        fd, path = tempfile.mkstemp(suffix=".wav")
        with os.fdopen(fd, "wb") as f:
            with wave.open(f, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
        return path


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — FLEET EVENT LOGGER (ASYNC CSV)
# ══════════════════════════════════════════════════════════════════════════════

class FleetEventLogger:
    """
    Persistent asynchronous CSV logger for Level 2 and Level 3 alerts.

    Logging is performed on a dedicated background daemon thread driven by an
    internal queue.  File I/O never blocks the main CV loop.

    Output file: fatigue_events.csv (appended across sessions).
    Columns: Timestamp, Confirmed_Alert_Level, PERCLOS_Score, Microsleep_Probability
    """

    def __init__(self) -> None:
        self._q: queue.Queue[dict] = queue.Queue()
        self._init_csv()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _init_csv(self) -> None:
        file_exists = os.path.isfile(cfg.LOG_FILE)
        with open(cfg.LOG_FILE, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cfg.LOG_FIELDS)
            if not file_exists:
                writer.writeheader()

    def log(self, level: int, perclos: float, micro: float) -> None:
        """Non-blocking enqueue of a log entry (only for Level 2+)."""
        if level < 2:
            return
        self._q.put({
            "Timestamp":               datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "Confirmed_Alert_Level":   level,
            "PERCLOS_Score":           f"{perclos:.4f}",
            "Microsleep_Probability":  f"{micro:.4f}",
        })

    def _run(self) -> None:
        while True:
            entry = self._q.get()
            try:
                with open(cfg.LOG_FILE, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=cfg.LOG_FIELDS)
                    writer.writerow(entry)
            except OSError as exc:
                print(f"[Logger] Write error: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — TWILIO ALERT DISPATCHER  (deploy mode only)
# ══════════════════════════════════════════════════════════════════════════════

class TwilioAlertDispatcher:
    """
    Asynchronous Twilio WhatsApp & Voice Call alert engine for --mode deploy.

    Responsibilities
    ────────────────
    1. Immediate WhatsApp alert
       Fired the instant the AlertStateMachine first confirms a Level 3
       (Critical) transition.  A background daemon thread calls the Twilio
       Messages API and returns immediately — the main CV loop is never stalled.

    2. Escalated voice call
       If the system remains continuously at Level 3 for VOICE_CALL_HOLD_SEC
       (30 seconds), an outbound voice call is placed via the Twilio Calls API.
       The call plays a custom TwiML voice message to the fleet manager /
       emergency contact.  A thread-safe flag prevents multiple concurrent calls
       from being placed during the same sustained event.

    Thread-safety design
    ────────────────────
    • All Twilio API calls run on daemon threads — they are fire-and-forget from
      the perspective of the caller.
    • A bounded queue (maxsize=1) for WhatsApp and a threading.Event for voice
      ensure that rapid repeated Level 3 confirmations do not pile up redundant
      API requests.
    • Both the WhatsApp cooldown and the voice-call cooldown are tracked via
      monotonic timestamps so they survive across multiple alert cycles within
      the same session.

    Graceful degradation
    ────────────────────
    If the twilio package is not installed, or if the required environment
    variables (TWILIO_ACCOUNT_SID, TO_PHONE_NUMBER) are missing, the dispatcher
    initialises in DISABLED mode.  Every dispatch call is a no-op, and a single
    console warning is printed at startup.  All other system features continue
    to operate normally — Twilio is completely optional.

    TwiML voice message
    ───────────────────
    The outbound call uses a TwiML <Say> verb delivered inline via a data: URL
    so no external TwiML web server is required.  Twilio fetches the TwiML from
    the URL supplied in the call creation payload.  We use Twilio's own
    twiml.VoiceResponse helper to build and URL-encode the XML safely.
    """

    # Seconds a Level 3 alert must be held before a voice call fires
    VOICE_CALL_HOLD_SEC: float = 30.0

    # Minimum gap between successive WhatsApp messages (seconds)
    WHATSAPP_COOLDOWN_SEC: float = 60.0

    # Minimum gap between successive voice calls (seconds)
    VOICE_COOLDOWN_SEC: float = 120.0

    def __init__(self) -> None:
        self._enabled       = self._check_credentials()
        self._client        = None
        self._l3_start: float | None = None   # Monotonic time L3 became active
        self._last_wa_time  = 0.0             # Last WhatsApp send (monotonic)
        self._last_vc_time  = 0.0             # Last voice call (monotonic)
        self._call_in_flight = threading.Event()   # Guards concurrent call attempts
        self._wa_q: queue.Queue[str] = queue.Queue(maxsize=1)  # WhatsApp job queue

        if self._enabled:
            self._client = self._build_client()
            # Single background worker serialises WhatsApp API calls
            t = threading.Thread(target=self._wa_worker, daemon=True)
            t.start()
            print("[Twilio] Alert dispatcher initialised.")
            print(f"[Twilio] WhatsApp → {_TWILIO_WHATSAPP_TO}")
            print(f"[Twilio] Voice    → {TO_PHONE_NUMBER}")
        else:
            print("[Twilio] DISABLED — set TWILIO_ACCOUNT_SID and "
                  "TO_PHONE_NUMBER env vars to enable alerts.")

    # ── Public API ────────────────────────────────────────────────────────────

    def on_alert_state(self, level: int, perclos: float, micro: float) -> None:
        """
        Called once per frame from the deploy loop with the current confirmed
        alert level.  Handles both the WhatsApp trigger (on L3 onset) and the
        sustained-30-second voice call escalation.

        Args:
            level   : Confirmed alert level from AlertStateMachine (0 – 3).
            perclos : Current PERCLOS fraction for message body context.
            micro   : Current LSTM microsleep probability for context.
        """
        if not self._enabled:
            return

        now = time.monotonic()

        if level == 3:
            # ── Track how long we've been continuously at L3 ─────────────────
            if self._l3_start is None:
                self._l3_start = now
                # Immediate WhatsApp alert on first L3 transition
                self._trigger_whatsapp(perclos, micro, now)

            # ── Escalate to voice call after 30 s of unbroken L3 ──────────────
            sustained_sec = now - self._l3_start
            if (sustained_sec >= self.VOICE_CALL_HOLD_SEC
                    and not self._call_in_flight.is_set()
                    and (now - self._last_vc_time) >= self.VOICE_COOLDOWN_SEC):
                self._trigger_voice_call()
        else:
            # Alert cleared — reset L3 continuity tracker
            self._l3_start = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _check_credentials() -> bool:
        """Return True only when both mandatory credentials are present."""
        if not TWILIO_ACCOUNT_SID:
            return False
        if not TO_PHONE_NUMBER:
            return False
        try:
            from twilio.rest import Client  # noqa: F401
            return True
        except ImportError:
            print("[Twilio] Package not found — run: pip install twilio")
            return False

    @staticmethod
    def _build_client():
        """Instantiate and return an authenticated Twilio REST client."""
        from twilio.rest import Client
        return Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

    def _trigger_whatsapp(self, perclos: float, micro: float, now: float) -> None:
        """Enqueue a WhatsApp send job if outside cooldown window."""
        if (now - self._last_wa_time) < self.WHATSAPP_COOLDOWN_SEC:
            return
        self._last_wa_time = now
        ts      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        body    = (
            f"🚨 *GUARDIAN EYE — CRITICAL ALERT* 🚨\n"
            f"Driver micro-sleep event detected at {ts}.\n"
            f"PERCLOS: {perclos*100:.1f}%  |  "
            f"Microsleep probability: {micro*100:.0f}%\n"
            f"Immediate intervention required."
        )
        try:
            self._wa_q.put_nowait(body)
        except queue.Full:
            pass  # A message is already queued — do not double-send

    def _wa_worker(self) -> None:
        """Background daemon: dequeue and send WhatsApp messages via Twilio."""
        while True:
            body = self._wa_q.get()
            try:
                msg = self._client.messages.create(
                    from_=TWILIO_WHATSAPP_FROM,
                    to   =_TWILIO_WHATSAPP_TO,
                    body =body,
                )
                print(f"[Twilio] WhatsApp sent — SID: {msg.sid}")
            except Exception as exc:
                print(f"[Twilio] WhatsApp send failed: {exc}")

    def _trigger_voice_call(self) -> None:
        """Fire a background thread to place the escalated voice call."""
        self._call_in_flight.set()
        self._last_vc_time = time.monotonic()
        t = threading.Thread(target=self._place_voice_call, daemon=True)
        t.start()

    def _place_voice_call(self) -> None:
        """
        Place an outbound Twilio voice call with an inline TwiML message.

        TwiML is built with twilio.twiml.VoiceResponse so the XML is always
        well-formed.  It is passed to Twilio as a 'twiml' parameter directly
        (no external webhook server required — Twilio accepts inline TwiML on
        the Calls API since API version 2010-04-01).
        """
        try:
            from twilio.twiml.voice_response import VoiceResponse
            vr = VoiceResponse()
            vr.pause(length=1)
            vr.say(
                "Emergency. Guardian Eye has detected a prolonged driver "
                "micro-sleep event. Immediate intervention required. "
                "Please contact the driver immediately.",
                voice="Polly.Matthew",   # AWS Polly neural voice — clear & authoritative
                language="en-US",
            )
            vr.pause(length=1)
            # Repeat the message once for clarity
            vr.say(
                "This is an automated safety alert from Guardian Eye. "
                "The driver requires immediate assistance.",
                voice="Polly.Matthew",
                language="en-US",
            )

            # TWILIO_VOICE_FROM: a Twilio-purchased voice-capable number in E.164
            # format (e.g. "+12015551234").  Falls back to stripping the WhatsApp
            # prefix from TWILIO_WHATSAPP_FROM if not explicitly set.
            voice_from = os.getenv(
                "TWILIO_VOICE_FROM",
                TWILIO_WHATSAPP_FROM.replace("whatsapp:", ""),
            )
            call = self._client.calls.create(
                to   = TO_PHONE_NUMBER,
                from_= voice_from,
                twiml= str(vr),
            )
            print(f"[Twilio] Voice call placed — SID: {call.sid}")
        except Exception as exc:
            print(f"[Twilio] Voice call failed: {exc}")
        finally:
            self._call_in_flight.clear()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 13 — SIMULATED NIR CAMERA
# ══════════════════════════════════════════════════════════════════════════════

class SimulatedCamera:
    """
    Synthetic 850 nm NIR-like grayscale face feed — no hardware required.

    10-second fatigue cycle:
      0.00 – 0.70  :  Alert driving, natural blink rhythm
      0.70 – 0.90  :  Micro-sleep onset, eyelids nearly closed
      0.80 – 0.95  :  Head-nod forward (downward pitch)
      0.95 – 1.00  :  Recovery snap-back

    Includes a periodic simulated headlight glare burst every 5 seconds to
    exercise the glare-inpainting stage of the NIR preprocessor.
    """

    def __init__(self) -> None:
        self._t = 0.0

    def read(self) -> tuple[bool, np.ndarray]:
        t         = self._t
        self._t  += 1.0 / cfg.TARGET_FPS
        W, H      = cfg.FRAME_WIDTH, cfg.FRAME_HEIGHT
        cx, cy    = W // 2, H // 2

        frame = np.full((H, W), 28, dtype=np.uint8)
        cv2.ellipse(frame, (cx, cy), (110, 140), 0, 0, 360, 118, -1)

        phase  = (t % 10.0) / 10.0
        open_r = (0.05 if 0.70 <= phase <= 0.90
                  else 0.85 + 0.15 * abs(math.sin(t * 0.7)))

        for ex in [cx - 38, cx + 38]:
            ey = cy - 20
            eh = max(2, int(18 * open_r))
            cv2.ellipse(frame, (ex, ey), (22, eh), 0, 0, 360, 195, -1)
            cv2.ellipse(frame, (ex, ey), (10, max(1, eh - 4)), 0, 0, 360, 35, -1)

        mh = max(3, int(14 * (0.10 + 0.05 * math.sin(t * 0.25))))
        cv2.ellipse(frame, (cx, cy + 60), (30, mh), 0, 0, 360, 155, -1)

        nod = int(25 * max(0.0, math.sin((phase - 0.80) * math.pi * 5))
                  if 0.80 <= phase <= 0.95 else 0.0)
        if nod:
            frame = np.roll(frame, nod, axis=0)

        frame = cv2.add(frame, np.random.randint(0, 16, frame.shape, np.uint8))
        if 0.45 <= (t % 5.0) / 5.0 <= 0.50:
            frame[cy - 60:cy - 40, cx - 25:cx + 25] = 252   # Headlight glare

        return True, frame

    def set(self, *_) -> None: pass
    def release(self)  -> None: pass


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 14 — VISUAL OVERLAY RENDERERS
# ══════════════════════════════════════════════════════════════════════════════

def _alert_color(level: int) -> tuple[int, int, int]:
    return {
        0: cfg.COLOR_NORMAL,
        1: cfg.COLOR_WARNING,
        2: cfg.COLOR_DANGER,
        3: cfg.COLOR_CRITICAL,
    }.get(level, cfg.COLOR_NORMAL)


def _alert_label(level: int) -> str:
    return {
        0: "NORMAL",
        1: "WARNING  — drowsiness detected",
        2: "DANGER   — sustained drowsiness",
        3: "CRITICAL — micro-sleep!",
    }.get(level, "NORMAL")


def draw_landmark_mesh(frame_bgr: np.ndarray,
                       lms: np.ndarray | None,
                       alert_level: int = 0) -> np.ndarray:
    """
    Draw colour-coded facial tracking mesh:
      • Eye rings (LEFT_EYE_IDX, RIGHT_EYE_IDX)  → bright cyan
      • Mouth ring (MOUTH_IDX)                    → purple
    """
    if lms is None or len(lms) != 478:
        return frame_bgr
    out = frame_bgr.copy()
    # Draw all 478 landmark dots as very small circles (semi-transparent feel)
    for pt in lms:
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(out, (x, y), 1, cfg.COLOR_MESH, -1, cv2.LINE_AA)
    # Highlight eyelid rings
    for ring_idx in (cfg.LEFT_EYE_IDX, cfg.RIGHT_EYE_IDX):
        pts = lms[ring_idx].astype(np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=cfg.COLOR_EYE_RING,
                      thickness=2, lineType=cv2.LINE_AA)
        for pt in pts:
            cv2.circle(out, tuple(pt), 3, cfg.COLOR_EYE_RING, -1, cv2.LINE_AA)
    # Highlight mouth ring
    pts = lms[cfg.MOUTH_IDX].astype(np.int32)
    cv2.polylines(out, [pts], isClosed=True, color=cfg.COLOR_MOUTH,
                  thickness=2, lineType=cv2.LINE_AA)
    return out


def draw_alert_border(frame_bgr: np.ndarray, level: int,
                      thickness: int = 8) -> np.ndarray:
    """Flash a full-perimeter coloured border for active alerts."""
    if level == 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    out  = frame_bgr.copy()
    color = _alert_color(level)
    # Draw multiple inset rectangles for a thick, impactful border
    for i in range(thickness // 2):
        o = i * 2
        cv2.rectangle(out, (o, o), (w - 1 - o, h - 1 - o), color, 2)
    return out


def draw_live_hud(frame_bgr: np.ndarray, state: dict,
                  lms: np.ndarray | None = None) -> np.ndarray:
    """
    Mode: --mode live
    Full debug HUD: landmark mesh + all diagnostic metrics overlay.
    """
    out   = draw_landmark_mesh(frame_bgr, lms, state["alert"])
    out   = draw_alert_border(out, state["alert"])
    h, w  = out.shape[:2]
    alert = state["alert"]
    color = _alert_color(alert)
    font  = cv2.FONT_HERSHEY_SIMPLEX

    # ── Banner bar ────────────────────────────────────────────────────────────
    cv2.rectangle(out, (0, 0), (w, 38), (18, 18, 18), -1)
    cv2.putText(out, _alert_label(alert), (12, 26),
                font, 0.65, color, 2, cv2.LINE_AA)

    # ── PERCLOS vertical progress bar (right edge) ────────────────────────────
    bx, by, bh, bw2 = w - 32, 50, h - 80, 14
    pct    = min(1.0, state["perclos"])
    filled = int(pct * bh)
    bc = (0, 200, 80) if pct < 0.15 else ((0, 180, 255) if pct < 0.25 else (0, 40, 255))
    cv2.rectangle(out, (bx, by),               (bx + bw2, by + bh), (45, 45, 45), -1)
    cv2.rectangle(out, (bx, by + bh - filled), (bx + bw2, by + bh), bc, -1)
    cv2.rectangle(out, (bx, by),               (bx + bw2, by + bh), (110, 110, 110), 1)
    cv2.putText(out, "PERCLOS", (bx - 62, by - 8),        font, 0.36, (170, 170, 170), 1)
    cv2.putText(out, f"{pct*100:.0f}%", (bx - 28, by + bh + 16), font, 0.40, (200, 200, 200), 1)
    # Threshold markers
    for thresh, label in [(0.15, "L1"), (0.25, "L2"), (0.35, "L3")]:
        ty = by + bh - int(thresh * bh)
        cv2.line(out, (bx - 4, ty), (bx + bw2 + 4, ty), (180, 180, 180), 1)
        cv2.putText(out, label, (bx - 22, ty + 4), font, 0.30, (160, 160, 160), 1)

    # ── Metric rows (left panel) ───────────────────────────────────────────────
    mx, my = 12, 56

    def metric_row(label: str, value: str, dy: int, highlight: bool = False) -> None:
        lc = (0, 210, 255) if highlight else (150, 150, 150)
        cv2.putText(out, label,  (mx,       my + dy), font, 0.42, lc,           1, cv2.LINE_AA)
        cv2.putText(out, value,  (mx + 128, my + dy), font, 0.42, (215, 215, 215), 1, cv2.LINE_AA)

    metric_row("EAR",        f"{state['ear']:.3f}",        0)
    metric_row("Microsleep", f"{state['micro']:.2f}",       22, state["micro"] > 0.50)
    metric_row("Pitch",      f"{state['pitch']:+.1f} deg",  44, abs(state["pitch"]) > 15)
    metric_row("Yaw",        f"{state['yaw']:+.1f} deg",    66, abs(state["yaw"])   > 30)
    metric_row("Roll",       f"{state['roll']:+.1f} deg",   88)
    metric_row("FPS",        f"{state['fps']:.0f}",        110)

    # ── Calibration notice ────────────────────────────────────────────────────
    if not state["calibrated"]:
        remain = max(0.0, cfg.CALIBRATION_SEC - state["calib_elapsed"])
        cv2.putText(out, f"Calibrating … {remain:.0f}s",
                    (12, h - 16), font, 0.50, (0, 200, 255), 1, cv2.LINE_AA)

    return out


def draw_deploy_hud(frame_bgr: np.ndarray, state: dict) -> np.ndarray:
    """
    Mode: --mode deploy  (Jury Demonstration)
    Clean display: no diagnostic text, no raw coordinates.
    Shows only the status banner + alert border.
    """
    out   = frame_bgr.copy()
    out   = draw_alert_border(out, state["alert"], thickness=12)
    h, w  = out.shape[:2]
    alert = state["alert"]
    color = _alert_color(alert)
    font  = cv2.FONT_HERSHEY_SIMPLEX

    # Slim status banner
    cv2.rectangle(out, (0, 0), (w, 40), (12, 12, 12), -1)
    cv2.putText(out, "Guardian Eye  |  " + _alert_label(alert),
                (14, 28), font, 0.68, color, 2, cv2.LINE_AA)

    # Calibration notice only (relevant for jury to see)
    if not state["calibrated"]:
        remain = max(0.0, cfg.CALIBRATION_SEC - state["calib_elapsed"])
        cv2.rectangle(out, (0, h - 38), (w, h), (12, 12, 12), -1)
        cv2.putText(out, f"Calibrating driver baseline … {remain:.0f}s",
                    (12, h - 14), font, 0.52, (0, 200, 255), 1, cv2.LINE_AA)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 15 — CORE PROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class FatigueDetectionPipeline:
    """
    Stateful per-frame processing pipeline shared by all three run modes.

    Returns a 'state' dict on every call to process_frame(), containing:
        alert        : int   — confirmed alert level (0-3)
        raw_level    : int   — pre-hysteresis raw level
        perclos      : float — PERCLOS fraction [0,1]
        micro        : float — microsleep probability [0,1]
        ear          : float — mean EAR
        pitch/yaw/roll: float — head angles (degrees)
        fps          : float — rolling 30-frame FPS
        calibrated   : bool
        calib_elapsed: float — seconds since start
        frame_bgr    : np.ndarray — preprocessed BGR frame
        landmarks    : np.ndarray | None — (478,2) if detected
    """

    def __init__(self, landmarker: TasksFaceLandmarker | None = None) -> None:
        self._preprocessor = IRPreprocessor()
        self._perclos      = PERCLOSCalculator()
        self._pose_est     = HeadPoseEstimator()
        self._feat_buf     = TemporalFeatureBuffer()
        self._alert_sm     = AlertStateMachine()
        self._landmarker   = landmarker

        # LSTM — load pre-trained weights here if available:
        #   self._lstm.load_state_dict(torch.load("fatigue_lstm.pth", map_location="cpu"))
        self._lstm = FatigueTemporalModel().eval()

        self._frame_idx = 0
        self._prev_ear  = 0.0
        self._prev_pose = (0.0, 0.0, 0.0)
        self._fps_buf   = deque(maxlen=30)

    def process_frame(self, raw: np.ndarray) -> dict:
        t0 = time.monotonic()

        # 1. NIR 4-stage preprocessing
        proc_gray = self._preprocessor.process(raw)
        frame_bgr = cv2.cvtColor(proc_gray, cv2.COLOR_GRAY2BGR)

        # 2. MediaPipe 478-point landmark detection
        lms = self._landmarker.detect(frame_bgr) if self._landmarker else None

        ear_l = ear_r = ear = mar = 0.0
        pitch = yaw = roll = 0.0
        nod   = False

        if lms is not None and len(lms) == 478:
            ear_l = compute_ear(lms[cfg.LEFT_EYE_IDX])
            ear_r = compute_ear(lms[cfg.RIGHT_EYE_IDX])
            ear   = float(np.clip((ear_l + ear_r) / 2.0, 0.0, 1.0))
            mar   = compute_mar(lms[cfg.MOUTH_IDX])
            pose_result = self._pose_est.estimate(lms[cfg.POSE_IDX])
            if pose_result:
                pitch, yaw, roll = pose_result
                nod = HeadPoseEstimator.is_nodding_off(pitch, yaw)
        else:
            # Fallback: pixel-brightness proxy when no landmark model present
            ear = self._pixel_ear_fallback(proc_gray)

        # 3. PERCLOS calibration (first CALIBRATION_SEC seconds)
        if self._frame_idx < cfg.CALIBRATION_SEC * cfg.TARGET_FPS:
            self._perclos.calibrate(ear)
        perclos_score = self._perclos.update(ear)

        # 4. Derivative features (blink velocity, head velocity)
        blink_vel = abs(ear - self._prev_ear)
        head_vel  = float(np.linalg.norm([
            pitch - self._prev_pose[0],
            yaw   - self._prev_pose[1],
            roll  - self._prev_pose[2],
        ]))
        self._prev_ear  = ear
        self._prev_pose = (pitch, yaw, roll)

        # 5. Push to LSTM temporal feature buffer
        self._feat_buf.push(ear_l, ear_r, mar, pitch, yaw, roll,
                            blink_vel, head_vel, perclos_score)

        # 6. LSTM inference (skipped during cold-start)
        micro = 0.0
        if self._feat_buf.ready():
            with torch.no_grad():
                micro = float(self._lstm(self._feat_buf.as_tensor()).item())

        # 7. Composite raw alert level
        raw_level = 0
        if micro > cfg.ALERT_3_MICROSLEEP or perclos_score > cfg.ALERT_3_PERCLOS:
            raw_level = 3
        elif micro > cfg.ALERT_2_MICROSLEEP or perclos_score > cfg.ALERT_2_PERCLOS:
            raw_level = 2
        elif perclos_score > cfg.ALERT_1_PERCLOS or nod:
            raw_level = 1

        # 8. Hysteresis + cooldown confirmation
        confirmed = self._alert_sm.update(raw_level)

        self._fps_buf.append(time.monotonic() - t0)
        fps = 1.0 / (sum(self._fps_buf) / max(1, len(self._fps_buf)) + 1e-9)
        self._frame_idx += 1

        return {
            "alert":         confirmed,
            "raw_level":     raw_level,
            "perclos":       perclos_score,
            "micro":         micro,
            "ear":           ear,
            "pitch":         pitch,
            "yaw":           yaw,
            "roll":          roll,
            "fps":           fps,
            "calibrated":    self._perclos.calibrated,
            "calib_elapsed": self._frame_idx / cfg.TARGET_FPS,
            "frame_bgr":     frame_bgr,
            "landmarks":     lms,
        }

    @staticmethod
    def _pixel_ear_fallback(gray: np.ndarray) -> float:
        """Rough EAR proxy via pixel brightness when no landmark model available."""
        h, w  = gray.shape
        cx, cy = w // 2, h // 2
        roi = gray[max(0, cy - 40):cy, max(0, cx - 80):cx + 80]
        return float(np.clip(np.mean(roi) / 180.0, 0.05, 0.45)) if roi.size else 0.25


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 16 — RUN MODE IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════════════════════

_ALERT_LABELS = {0: "NORMAL", 1: "WARNING", 2: "DANGER", 3: "CRITICAL"}


def _open_camera(sim_mode: bool, cam_index: int, input_path: str | None = None):
    """Open and configure the video capture source."""
    if sim_mode:
        print("[Camera] Simulated NIR feed active.")
        return SimulatedCamera()
    if input_path:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            sys.exit(f"[Error] Cannot open video file: {input_path}")
        return cap
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          cfg.TARGET_FPS)
    if not cap.isOpened():
        sys.exit(f"[Error] Cannot open camera index {cam_index}.")
    return cap


def _init_pipeline(sim_mode: bool) -> FatigueDetectionPipeline:
    """Initialise the detection pipeline with optional MediaPipe landmarker."""
    landmarker = None
    if not sim_mode:
        ensure_model()
        try:
            landmarker = TasksFaceLandmarker()
        except Exception as exc:
            print(f"[MediaPipe] Init failed: {exc}")
            print("[MediaPipe] Continuing with pixel-brightness EAR fallback.")
    return FatigueDetectionPipeline(landmarker)


# ─────────────────────────────────────────────────────────────────────────────
# MODE A — LIVE  (Enhanced Spatial Visualiser)
# ─────────────────────────────────────────────────────────────────────────────

def run_live(sim_mode: bool, cam_index: int) -> None:
    """
    Real-time webcam feed with:
      • Full 478-point landmark mesh overlay
      • Colour-coded eyelid rings (LEFT_EYE_IDX, RIGHT_EYE_IDX) and mouth ring
      • All diagnostic metrics (EAR, PERCLOS, Microsleep prob, Pitch/Yaw/Roll, FPS)
      • Flashing coloured border on active alerts
      • Non-blocking audio tones
      • CSV logging for Level 2+ events
    """
    print("\n╔══ GUARDIAN EYE — LIVE SPATIAL VISUALISER ══╗")
    print("  Press Q to quit.")
    cap      = _open_camera(sim_mode, cam_index)
    pipeline = _init_pipeline(sim_mode)
    audio    = SoftwareAlertEngine()
    logger   = FleetEventLogger()

    try:
        while True:
            t_start = time.monotonic()
            ok, raw = cap.read()
            if not ok:
                print("[Camera] Frame read failed — exiting.")
                break

            state = pipeline.process_frame(raw)

            # Audio + logging on confirmed alerts
            if state["alert"] > 0:
                audio.trigger(state["alert"])
                logger.log(state["alert"], state["perclos"], state["micro"])

            display = draw_live_hud(state["frame_bgr"], state, state["landmarks"])
            cv2.imshow("Guardian Eye — Live", display)

            elapsed = time.monotonic() - t_start
            wait_ms = max(1, int((1.0 / cfg.TARGET_FPS - elapsed) * 1000))
            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if pipeline._landmarker:
            pipeline._landmarker.close()
        cv2.destroyAllWindows()
        print(f"\n[Logger] Fleet events written to: {cfg.LOG_FILE}")
        print("Guardian Eye stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# MODE B — TEST  (Video Snippet Analyser — Headless)
# ─────────────────────────────────────────────────────────────────────────────

def run_test(input_path: str, sim_mode: bool) -> None:
    """
    Headless batch analysis of a pre-recorded .mp4 / .avi file.

    Processing is as fast as the CPU allows (no wall-clock sleep delays).
    On completion, prints a full audit log to stdout and writes fatigue_events.csv.
    """
    print("\n╔══ GUARDIAN EYE — VIDEO SNIPPET ANALYSER ══╗")
    if sim_mode:
        print("  [Test mode] --sim ignored; use --input for file analysis.")
    print(f"  Input: {input_path}")

    cap = _open_camera(sim_mode=False, cam_index=0, input_path=input_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or cfg.TARGET_FPS
    total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    pipeline = _init_pipeline(sim_mode=False)
    logger   = FleetEventLogger()

    breach_log: list[dict] = []     # Timestamped breach events
    frame_count  = 0
    t_wall_start = time.monotonic()

    print(f"  Video FPS: {video_fps:.1f}  |  Total frames: {total_vid_frames}")
    print("  Processing …\n")

    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                break

            state = pipeline.process_frame(raw)
            frame_count += 1
            video_time_sec = frame_count / video_fps

            if state["alert"] > 0:
                ts_str = _format_video_ts(video_time_sec)
                label  = _ALERT_LABELS[state["alert"]]
                entry  = {
                    "video_ts":   ts_str,
                    "level":      state["alert"],
                    "label":      label,
                    "perclos":    state["perclos"],
                    "micro":      state["micro"],
                    "pitch":      state["pitch"],
                }
                breach_log.append(entry)
                logger.log(state["alert"], state["perclos"], state["micro"])
                print(f"  [{ts_str}]  {label:<8}  "
                      f"PERCLOS={state['perclos']*100:.1f}%  "
                      f"Micro={state['micro']:.2f}  "
                      f"Pitch={state['pitch']:+.1f}°")

    finally:
        cap.release()
        if pipeline._landmarker:
            pipeline._landmarker.close()

    # ── Audit Summary ─────────────────────────────────────────────────────────
    wall_elapsed = time.monotonic() - t_wall_start
    avg_fps      = frame_count / max(wall_elapsed, 1e-9)
    video_dur    = frame_count / video_fps

    print("\n" + "═" * 60)
    print("  GUARDIAN EYE — AUDIT SUMMARY")
    print("═" * 60)
    print(f"  Video file        : {os.path.basename(input_path)}")
    print(f"  Video duration    : {_format_video_ts(video_dur)}")
    print(f"  Frames processed  : {frame_count}")
    print(f"  Wall time         : {wall_elapsed:.1f}s  ({avg_fps:.1f} FPS actual)")
    print(f"  Fatigue events    : {len(breach_log)}")

    if breach_log:
        for lvl in (1, 2, 3):
            count = sum(1 for b in breach_log if b["level"] == lvl)
            if count:
                print(f"    Level {lvl} ({_ALERT_LABELS[lvl]:<8}) : {count} events")

        print("\n  Breach timeline:")
        for b in breach_log:
            print(f"    {b['video_ts']}  {b['label']:<8}  "
                  f"PERCLOS={b['perclos']*100:.1f}%  "
                  f"Micro={b['micro']:.2f}")

    print("═" * 60)
    print(f"\n[Logger] Fleet events written to: {cfg.LOG_FILE}")


def _format_video_ts(seconds: float) -> str:
    """Format fractional seconds as HH:MM:SS.mmm for the audit log."""
    ms  = int((seconds % 1) * 1000)
    s   = int(seconds) % 60
    m   = (int(seconds) // 60) % 60
    h   = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


# ─────────────────────────────────────────────────────────────────────────────
# MODE C — DEPLOY  (Jury Demonstration Mode)
# ─────────────────────────────────────────────────────────────────────────────

def run_deploy(sim_mode: bool, cam_index: int) -> None:
    """
    Clean, jury-ready live display with full Twilio emergency alerting.

    What's shown on screen:
      • Preprocessed video feed (NIR-corrected, not raw)
      • Minimal status banner (Guardian Eye + alert label)
      • Full-screen coloured border flash on active alerts
      • Calibration progress notice for the first 5 seconds

    What's NOT shown (intentionally hidden for demo cleanliness):
      • Raw coordinate arrays or landmark mesh
      • Debug metric text (EAR, pitch, yaw, FPS, etc.)

    Background engine fires all of:
      • Non-blocking cross-platform audio tones
      • Async CSV fleet event logging
      • Twilio WhatsApp message  — on Level 3 onset
      • Twilio voice call        — after 30 consecutive seconds at Level 3
    """
    print("\n╔══ GUARDIAN EYE — JURY DEMONSTRATION MODE ══╗")
    print("  Press Q to quit.\n")

    cap      = _open_camera(sim_mode, cam_index)
    pipeline = _init_pipeline(sim_mode)
    audio    = SoftwareAlertEngine()
    logger   = FleetEventLogger()
    twilio   = TwilioAlertDispatcher()         # Twilio — deploy mode only

    try:
        while True:
            t_start = time.monotonic()
            ok, raw = cap.read()
            if not ok:
                print("[Camera] Frame read failed — exiting.")
                break

            state = pipeline.process_frame(raw)

            if state["alert"] > 0:
                audio.trigger(state["alert"])
                logger.log(state["alert"], state["perclos"], state["micro"])

            # ── Twilio dispatch (non-blocking — all API calls on daemon threads)
            twilio.on_alert_state(
                level   = state["alert"],
                perclos = state["perclos"],
                micro   = state["micro"],
            )

            display = draw_deploy_hud(state["frame_bgr"], state)
            cv2.imshow("Guardian Eye — Demonstration", display)

            elapsed = time.monotonic() - t_start
            wait_ms = max(1, int((1.0 / cfg.TARGET_FPS - elapsed) * 1000))
            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if pipeline._landmarker:
            pipeline._landmarker.close()
        cv2.destroyAllWindows()
        print(f"\n[Logger] Fleet events written to: {cfg.LOG_FILE}")
        print("Guardian Eye stopped.")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 17 — ENTRY POINT & CLI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(
        prog        = "guardian_eye.py",
        description = "Guardian Eye — Driver Fatigue Monitoring & Alert System",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python guardian_eye.py --mode live\n"
            "  python guardian_eye.py --mode live --sim\n"
            "  python guardian_eye.py --mode test --input dashcam.mp4\n"
            "  python guardian_eye.py --mode deploy --cam 1\n"
        ),
    )
    ap.add_argument(
        "--mode", required=True,
        choices=["live", "test", "deploy"],
        help=(
            "live   : Real-time webcam + full debug HUD + mesh overlay\n"
            "test   : Headless video file analyser (requires --input)\n"
            "deploy : Jury demonstration — clean display, no debug text"
        ),
    )
    ap.add_argument(
        "--input", type=str, default=None,
        metavar="PATH",
        help="Path to video file for --mode test (e.g. /path/to/video.mp4)",
    )
    ap.add_argument(
        "--cam", type=int, default=0,
        metavar="INDEX",
        help="Camera device index for live / deploy modes (default: 0)",
    )
    ap.add_argument(
        "--sim", action="store_true",
        help="Use simulated synthetic NIR feed instead of a real camera",
    )
    args = ap.parse_args()

    # ── Validation ────────────────────────────────────────────────────────────
    if args.mode == "test" and not args.input and not args.sim:
        ap.error("--mode test requires --input <video_path>  "
                 "(or add --sim for a synthetic feed)")

    # ── Startup banner ────────────────────────────────────────────────────────
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║        GUARDIAN EYE — Driver Fatigue Monitoring System      ║")
    print("║        VIT Pune, Maharashtra  |  ASEP2 College Project      ║")
    print(f"║        Mode: {args.mode.upper():<47}║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    if args.mode == "live":
        run_live(sim_mode=args.sim, cam_index=args.cam)
    elif args.mode == "test":
        run_test(input_path=args.input or "", sim_mode=args.sim)
    elif args.mode == "deploy":
        run_deploy(sim_mode=args.sim, cam_index=args.cam)


if __name__ == "__main__":
    main()
