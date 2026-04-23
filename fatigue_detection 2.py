"""
Driver Fatigue Detection System — Single Runnable File
Uses MediaPipe Tasks API (FaceLandmarker) — NOT the deprecated mp.solutions
======================================================
Key upgrade from mp.solutions → Tasks API:
  IMPORT  : mediapipe.tasks.python.vision.FaceLandmarker
  MODEL   : .task file (auto-downloaded ~30 MB on first run)
  MODE    : RunningMode.VIDEO  →  detect_for_video(mp_image, timestamp_ms)
  IMAGE   : mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)
  OUTPUT  : result.face_landmarks[0][i].x/y  (normalized → multiply by W/H)

Run modes:
  python fatigue_detection.py              # real webcam (index 0)
  python fatigue_detection.py --sim        # simulated feed (no camera needed)
  python fatigue_detection.py --cam 1      # camera index 1
  python fatigue_detection.py --no-display # headless / Jetson deployment

Install:
  pip install opencv-python numpy torch mediapipe
"""

import argparse
import math
import os
import sys
import time
import urllib.request
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────
# SECTION 1 — CONFIGURATION
# ─────────────────────────────────────────────────────────────

class Config:
    # ── Camera ──────────────────────────────────────────────
    FRAME_WIDTH   = 640
    FRAME_HEIGHT  = 480
    TARGET_FPS    = 20

    # ── MediaPipe Tasks model ────────────────────────────────
    # Tasks API requires a .task bundle, not a bare .tflite
    MODEL_URL  = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    MODEL_PATH = "face_landmarker.task"

    # ── 478-point FaceMesh landmark indices ─────────────────
    LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
    MOUTH_IDX     = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
                     291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    # 6 stable anatomical landmarks for solvePnP head pose
    # [nose-tip, chin, L-eye-outer, R-eye-outer, L-mouth, R-mouth]
    POSE_IDX      = [1, 152, 33, 263, 61, 291]

    # ── 3-D canonical face model (mm) ───────────────────────
    FACE_3D = np.array([
        (  0.0,   0.0,   0.0),
        (  0.0, -63.6, -12.5),
        (-43.3,  32.7, -26.0),
        ( 43.3,  32.7, -26.0),
        (-28.9, -28.9, -24.1),
        ( 28.9, -28.9, -24.1),
    ], dtype=np.float64)

    # ── NIR Preprocessing ────────────────────────────────────
    CLAHE_CLIP_LIMIT   = 2.0
    CLAHE_TILE_GRID    = (8, 8)
    GLARE_THRESHOLD    = 240
    BILATERAL_D        = 9
    BILATERAL_SIGMA    = 75
    LOW_LUMI_THRESHOLD = 80
    GAMMA_VALUE        = 1.4

    # ── PERCLOS ──────────────────────────────────────────────
    PERCLOS_WINDOW_SEC = 30
    EAR_CLOSURE_RATIO  = 0.70
    CALIBRATION_SEC    = 5

    # ── Head-pose thresholds (degrees) ──────────────────────
    PITCH_NOD_THRESHOLD = -20.0
    YAW_DRIFT_THRESHOLD  = 40.0

    # ── LSTM temporal model ──────────────────────────────────
    SEQ_LEN     = 60     # 3 seconds at 20 fps
    INPUT_FEATS = 9
    LSTM_HIDDEN = 64
    LSTM_LAYERS = 2

    # ── Alert thresholds ─────────────────────────────────────
    ALERT_1_PERCLOS    = 0.15
    ALERT_2_PERCLOS    = 0.25
    ALERT_3_PERCLOS    = 0.35
    ALERT_2_MICROSLEEP = 0.70
    ALERT_3_MICROSLEEP = 0.85

    # ── Alert hysteresis (seconds before firing) ─────────────
    ALERT_1_HOLD = 1.5
    ALERT_2_HOLD = 0.8
    ALERT_3_HOLD = 0.3

    # ── Cooldown between same-level alerts ───────────────────
    ALERT_COOLDOWN = {1: 5.0, 2: 3.0, 3: 1.0}


cfg = Config()


# ─────────────────────────────────────────────────────────────
# SECTION 2 — MODEL AUTO-DOWNLOAD
# ─────────────────────────────────────────────────────────────

def ensure_model():
    """Download face_landmarker.task if not already cached locally."""
    if os.path.exists(cfg.MODEL_PATH):
        return
    print("[Model] Downloading face_landmarker.task (~30 MB) …")
    try:
        urllib.request.urlretrieve(cfg.MODEL_URL, cfg.MODEL_PATH)
        print(f"[Model] Saved → {cfg.MODEL_PATH}")
    except Exception as exc:
        print(f"[Model] Download failed: {exc}")
        print(f"[Model] Manual download:\n  wget {cfg.MODEL_URL}")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────
# SECTION 3 — NIR PREPROCESSOR
# ─────────────────────────────────────────────────────────────

class IRPreprocessor:
    """
    Adaptive preprocessing for 850 nm NIR grayscale feed.

    Pipeline:
      1. Glare suppression  — inpaint blown-out headlight regions
      2. Bilateral filter   — remove shot noise, preserve eye-lid edges
      3. CLAHE              — local contrast enhancement (not global)
      4. Gamma lift         — recover mid-tones in very dark scenes
    """
    def __init__(self):
        self.clahe   = cv2.createCLAHE(clipLimit=cfg.CLAHE_CLIP_LIMIT,
                                        tileGridSize=cfg.CLAHE_TILE_GRID)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def _suppress_glare(self, gray: np.ndarray) -> np.ndarray:
        _, mask = cv2.threshold(gray, cfg.GLARE_THRESHOLD, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, self._kernel, iterations=1)
        if cv2.countNonZero(mask) == 0:
            return gray
        return cv2.inpaint(gray, mask, 3, cv2.INPAINT_NS)

    def process(self, raw: np.ndarray) -> np.ndarray:
        """Input: BGR or grayscale frame. Output: processed grayscale uint8."""
        gray  = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
        frame = self._suppress_glare(gray)
        frame = cv2.bilateralFilter(frame, cfg.BILATERAL_D,
                                    cfg.BILATERAL_SIGMA, cfg.BILATERAL_SIGMA)
        frame = self.clahe.apply(frame)
        if np.mean(frame) < cfg.LOW_LUMI_THRESHOLD:
            lut   = np.array(
                [(i / 255.0) ** (1.0 / cfg.GAMMA_VALUE) * 255 for i in range(256)],
                dtype=np.uint8,
            )
            frame = cv2.LUT(frame, lut)
        return frame


# ─────────────────────────────────────────────────────────────
# SECTION 4 — MEDIAPIPE TASKS FACE LANDMARKER
# ─────────────────────────────────────────────────────────────

class TasksFaceLandmarker:
    """
    MediaPipe Tasks FaceLandmarker in VIDEO running mode.

    Why VIDEO (not LIVE_STREAM):
      - VIDEO mode is synchronous: detect_for_video() blocks until done
        and returns the result directly — no callback needed.
      - LIVE_STREAM mode is async with a result_callback; it's designed
        for cases where you cannot afford to block the capture thread.
        For our edge pipeline, synchronous VIDEO mode is simpler and
        gives deterministic per-frame results.

    Tasks API vs old mp.solutions:
      OLD:  mp.solutions.face_mesh.FaceMesh(...)
              result = mesh.process(rgb_frame)
              lm = result.multi_face_landmarks[0].landmark[i]
              x, y = lm.x * W, lm.y * H

      NEW:  mediapipe.tasks.python.vision.FaceLandmarker.create_from_options(opts)
              mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_arr)
              result = landmarker.detect_for_video(mp_img, timestamp_ms)
              lm = result.face_landmarks[0][i]     # NormalizedLandmark
              x, y = lm.x * W, lm.y * H
    """

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python        import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )
        self._mp       = mp
        self._img_fmt  = mp.ImageFormat.SRGB

        options = FaceLandmarkerOptions(
            base_options = BaseOptions(model_asset_path=cfg.MODEL_PATH),
            # VIDEO mode: call detect_for_video() once per frame with a
            # monotonically increasing timestamp_ms integer.
            running_mode                        = RunningMode.VIDEO,
            num_faces                           = 1,
            min_face_detection_confidence       = 0.45,
            min_face_presence_confidence        = 0.45,
            min_tracking_confidence             = 0.45,
            output_face_blendshapes             = False,
            output_facial_transformation_matrixes = False,
            # result_callback is NOT set — VIDEO mode is synchronous,
            # so results are returned directly from detect_for_video().
        )
        self._detector  = FaceLandmarker.create_from_options(options)
        self._frame_idx = 0
        print("[MediaPipe] FaceLandmarker Tasks API (VIDEO mode) ready.")

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """
        Detect 478 face landmarks in one BGR frame.

        Returns:
            np.ndarray shape (478, 2) — pixel coordinates [x, y]
            None if no face detected.

        Timestamp design:
            detect_for_video() requires integer milliseconds that are
            strictly monotonically increasing across calls. We derive
            them from the frame index and target FPS rather than wall
            clock time — this stays stable even if the real frame rate
            fluctuates temporarily (e.g. during a glare-inpaint burst).
        """
        rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._img_fmt, data=rgb)

        # Monotonically increasing ms timestamp
        ts_ms = int(self._frame_idx * (1000.0 / cfg.TARGET_FPS))
        self._frame_idx += 1

        result = self._detector.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        # NormalizedLandmark.x / .y are in [0, 1] — convert to pixel coords
        return np.array(
            [[lm.x * w, lm.y * h] for lm in result.face_landmarks[0]],
            dtype=np.float32,
        )  # shape: (478, 2)

    def close(self):
        self._detector.close()


# ─────────────────────────────────────────────────────────────
# SECTION 5 — LANDMARK GEOMETRY UTILITIES
# ─────────────────────────────────────────────────────────────

def compute_ear(pts: np.ndarray) -> float:
    """
    Eye Aspect Ratio — Soukupova & Cech (2016).
    pts: (6, 2) ordered eye landmark ring.
    Returns scalar EAR; drops toward 0 as eye closes.
    """
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return float((A + B) / (2.0 * C + 1e-6))


def compute_mar(pts: np.ndarray) -> float:
    """Mouth Aspect Ratio — analogous to EAR. pts: (20, 2)."""
    A = np.linalg.norm(pts[13] - pts[19])
    B = np.linalg.norm(pts[14] - pts[18])
    C = np.linalg.norm(pts[15] - pts[17])
    D = np.linalg.norm(pts[12] - pts[16])
    return float((A + B + C) / (2.0 * D + 1e-6))


# ─────────────────────────────────────────────────────────────
# SECTION 6 — PERCLOS CALCULATOR
# ─────────────────────────────────────────────────────────────

class PERCLOSCalculator:
    """
    Percentage of Eye Closure over a sliding temporal window.

    PERCLOS is the clinical standard for drowsiness: the proportion
    of time in a window where the eye is ≥ 70–80% closed.
    Threshold > 0.15 (15%) over 30 s = drowsy onset.

    Per-driver calibration: the first CALIBRATION_SEC seconds of
    open-eye EAR values set a personal baseline. This prevents false
    alerts for drivers with naturally lower EAR (deep-set eyes, ptosis).
    """
    def __init__(self):
        n = cfg.PERCLOS_WINDOW_SEC * cfg.TARGET_FPS
        self._ear_buf    = deque(maxlen=n)
        self._calib_buf  = deque(maxlen=cfg.CALIBRATION_SEC * cfg.TARGET_FPS)
        self._threshold  = 0.20
        self._calibrated = False

    def calibrate(self, ear: float):
        self._calib_buf.append(ear)
        if len(self._calib_buf) == self._calib_buf.maxlen:
            baseline         = float(np.median(list(self._calib_buf)))
            self._threshold  = baseline * cfg.EAR_CLOSURE_RATIO
            self._calibrated = True
            print(f"[PERCLOS] Baseline EAR={baseline:.3f}  "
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


# ─────────────────────────────────────────────────────────────
# SECTION 7 — HEAD POSE ESTIMATOR
# ─────────────────────────────────────────────────────────────

class HeadPoseEstimator:
    """
    solvePnP + Kalman filter for pitch / yaw / roll estimation.

    Uses 6 anatomically stable landmarks (visible up to ±45° yaw)
    matched against a 3-D canonical face model. Kalman smoothing
    prevents jitter at 20 fps from triggering false nod detections.
    """
    def __init__(self):
        focal = float(cfg.FRAME_WIDTH)
        cx, cy = cfg.FRAME_WIDTH / 2.0, cfg.FRAME_HEIGHT / 2.0
        self._cam  = np.array([[focal, 0, cx],
                                [0, focal, cy],
                                [0,     0,  1]], dtype=np.float64)
        self._dist = np.zeros((4, 1))
        self._kf   = self._build_kalman()

    @staticmethod
    def _build_kalman() -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(6, 3)   # state: [p,y,r, dp,dy,dr]
        dt = 1.0 / cfg.TARGET_FPS
        kf.transitionMatrix = np.eye(6, dtype=np.float32)
        for i in range(3):
            kf.transitionMatrix[i, i + 3] = dt
        kf.measurementMatrix = np.zeros((3, 6), dtype=np.float32)
        np.fill_diagonal(kf.measurementMatrix, 1.0)
        kf.processNoiseCov = np.eye(6, dtype=np.float32) * 1e-5
        kf.measurementNoiseCov = np.eye(3, dtype=np.float32) * 1e-2
        kf.errorCovPost = np.eye(6, dtype=np.float32)
        return kf

    def estimate(self, pts_2d: np.ndarray):
        """
        pts_2d: (6, 2) pixel landmarks matching cfg.POSE_IDX order.
        Returns (pitch, yaw, roll) in degrees, Kalman-smoothed.
        Returns None if solvePnP fails (face too oblique / occluded).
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
        pred = self._kf.predict()
        return float(pred[0][0]), float(pred[1][0]), float(pred[2][0])

    @staticmethod
    def is_nodding_off(pitch: float, yaw: float) -> bool:
        return (pitch < cfg.PITCH_NOD_THRESHOLD
                or abs(yaw) > cfg.YAW_DRIFT_THRESHOLD)


# ─────────────────────────────────────────────────────────────
# SECTION 8 — LSTM TEMPORAL MODEL
# ─────────────────────────────────────────────────────────────

class FatigueTemporalModel(nn.Module):
    """
    Causal LSTM + self-attention fatigue classifier.

    Input:  (batch, SEQ_LEN=60, INPUT_FEATS=9)
    Output: (batch, 1)  fatigue probability in [0, 1]

    Feature vector per frame (9 dims):
      [ear_l, ear_r, mar, pitch/90, yaw/90, roll/90,
       blink_velocity, head_velocity, perclos_local]

    Why self-attention on top of LSTM?
      LSTM hidden state weights all history equally at the final step.
      The attention layer lets the model focus on the most diagnostically
      relevant frames — typically the closure-onset ramp and the snap-back
      recovery — which is key for micro-sleep vs. long-blink discrimination.
    """
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size    = cfg.INPUT_FEATS,
            hidden_size   = cfg.LSTM_HIDDEN,
            num_layers    = cfg.LSTM_LAYERS,
            batch_first   = True,
            dropout       = 0.3,
            bidirectional = False,  # causal — no future frames on device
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
        return self.head(att[:, -1, :])   # last timestep → classification


class TemporalFeatureBuffer:
    """Rolling deque that feeds feature vectors into the LSTM."""
    def __init__(self):
        self._buf = deque(maxlen=cfg.SEQ_LEN)

    def push(self, ear_l, ear_r, mar, pitch, yaw, roll,
             blink_vel, head_vel, perclos_local):
        self._buf.append([
            float(ear_l), float(ear_r), float(mar),
            pitch / 90.0, yaw / 90.0, roll / 90.0,
            float(blink_vel), float(head_vel), float(perclos_local),
        ])

    def ready(self) -> bool:
        return len(self._buf) == cfg.SEQ_LEN

    def as_tensor(self) -> torch.Tensor:
        return torch.tensor(list(self._buf), dtype=torch.float32).unsqueeze(0)


# ─────────────────────────────────────────────────────────────
# SECTION 9 — ALERT STATE MACHINE
# ─────────────────────────────────────────────────────────────

class AlertStateMachine:
    """
    Two-stage filter that prevents false alerts:

    1. Hysteresis  — a raw alert level must persist for N seconds
                     before being confirmed and output.
    2. Cooldown    — once fired, the same level is silenced for M seconds
                     to prevent repetitive alarm fatigue.
    """
    _HOLD = {1: cfg.ALERT_1_HOLD, 2: cfg.ALERT_2_HOLD, 3: cfg.ALERT_3_HOLD}

    def __init__(self):
        self._candidate  = 0
        self._since      = None
        self._last_fired = {1: 0.0, 2: 0.0, 3: 0.0}

    def update(self, raw: int) -> int:
        now = time.monotonic()
        if raw != self._candidate:
            self._candidate = raw
            self._since     = now if raw > 0 else None
        if self._candidate == 0 or self._since is None:
            return 0
        if now - self._since < self._HOLD.get(self._candidate, 999):
            return 0
        lvl = self._candidate
        if now - self._last_fired[lvl] < cfg.ALERT_COOLDOWN[lvl]:
            return 0
        self._last_fired[lvl] = now
        return lvl


# ─────────────────────────────────────────────────────────────
# SECTION 10 — SIMULATED NIR CAMERA
# ─────────────────────────────────────────────────────────────

class SimulatedCamera:
    """
    Synthetic grayscale NIR-like face frames — no hardware needed.

    10-second fatigue cycle:
      0.0–0.7  : eyes open (natural blink rhythm)
      0.7–0.9  : micro-sleep (eyes nearly shut)
      0.8–0.95 : head-nod onset
      0.95–1.0 : snap-back recovery
    """
    def __init__(self):
        self._t = 0.0

    def read(self):
        t   = self._t
        self._t += 1.0 / cfg.TARGET_FPS
        W, H = cfg.FRAME_WIDTH, cfg.FRAME_HEIGHT
        cx, cy = W // 2, H // 2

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

        # Simulated headlight glare burst
        if 0.45 <= (t % 5.0) / 5.0 <= 0.50:
            frame[cy - 60:cy - 40, cx - 25:cx + 25] = 252

        return True, frame

    def set(self, *_): pass
    def release(self):  pass


# ─────────────────────────────────────────────────────────────
# SECTION 11 — DEBUG HUD OVERLAY
# ─────────────────────────────────────────────────────────────

_ALERT_COLOR = {0: (70,200,70), 1: (0,200,240), 2: (0,130,255), 3: (0,40,255)}
_ALERT_TEXT  = {
    0: "NORMAL",
    1: "WARNING  — drowsiness detected",
    2: "DANGER   — sustained drowsiness",
    3: "CRITICAL — micro-sleep!",
}

def draw_overlay(frame_bgr: np.ndarray, state: dict) -> np.ndarray:
    out   = frame_bgr.copy()
    h, w  = out.shape[:2]
    alert = state["alert"]
    color = _ALERT_COLOR[alert]
    font  = cv2.FONT_HERSHEY_SIMPLEX

    # Banner
    cv2.rectangle(out, (0, 0), (w, 36), (18, 18, 18), -1)
    cv2.putText(out, _ALERT_TEXT[alert], (12, 24), font, 0.62, color, 2, cv2.LINE_AA)

    # PERCLOS vertical bar
    bx, by, bh, bw2 = w - 30, 50, h - 80, 14
    pct    = min(1.0, state["perclos"])
    filled = int(pct * bh)
    bc = (0,200,80) if pct < 0.15 else ((0,180,255) if pct < 0.25 else (0,40,255))
    cv2.rectangle(out, (bx, by), (bx + bw2, by + bh), (45, 45, 45), -1)
    cv2.rectangle(out, (bx, by + bh - filled), (bx + bw2, by + bh), bc, -1)
    cv2.rectangle(out, (bx, by), (bx + bw2, by + bh), (110,110,110), 1)
    cv2.putText(out, "PERCLOS", (bx - 62, by - 6),       font, 0.36, (170,170,170), 1)
    cv2.putText(out, f"{pct*100:.0f}%", (bx-26, by+bh+14), font, 0.40, (200,200,200), 1)

    # Metrics
    mx, my = 12, 52
    def row(lbl, val, dy, hi=False):
        lc = (0, 210, 255) if hi else (150, 150, 150)
        cv2.putText(out, lbl, (mx, my+dy),       font, 0.43, lc,          1, cv2.LINE_AA)
        cv2.putText(out, val, (mx+122, my+dy),   font, 0.43, (215,215,215), 1, cv2.LINE_AA)

    row("EAR",        f"{state['ear']:.3f}",        0)
    row("Microsleep", f"{state['micro']:.2f}",       22, state['micro'] > 0.50)
    row("Pitch",      f"{state['pitch']:+.1f} deg",  44, abs(state['pitch']) > 15)
    row("Yaw",        f"{state['yaw']:+.1f} deg",    66, abs(state['yaw'])   > 30)
    row("Roll",       f"{state['roll']:+.1f} deg",   88)
    row("FPS",        f"{state['fps']:.0f}",        110)

    if not state["calibrated"]:
        remain = max(0.0, cfg.CALIBRATION_SEC - state["calib_elapsed"])
        cv2.putText(out, f"Calibrating … {remain:.0f}s",
                    (12, h - 14), font, 0.48, (0, 200, 255), 1, cv2.LINE_AA)

    if alert >= 2:
        cv2.rectangle(out, (0, 0), (w-1, h-1), color, 4)

    return out


# ─────────────────────────────────────────────────────────────
# SECTION 12 — MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────

class FatigueDetectionSystem:

    def __init__(self, sim_mode=False, cam_index=0, show_display=True):
        self.show_display = show_display

        # Camera / simulated source
        if sim_mode:
            print("[Camera] Simulated NIR feed active.")
            self.cap = SimulatedCamera()
        else:
            self.cap = cv2.VideoCapture(cam_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg.FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS,          cfg.TARGET_FPS)

        # Core pipeline
        self.preprocessor = IRPreprocessor()
        self.perclos      = PERCLOSCalculator()
        self.pose_est     = HeadPoseEstimator()
        self.feat_buf     = TemporalFeatureBuffer()
        self.alert_sm     = AlertStateMachine()

        # LSTM — untrained weights give ~random ~0.5 output.
        # Load trained weights with:
        #   self.lstm.load_state_dict(
        #       torch.load("fatigue_lstm.pth", map_location="cpu"))
        self.lstm = FatigueTemporalModel().eval()

        # MediaPipe Tasks landmarker (real camera only)
        self._landmarker = None
        if not sim_mode:
            ensure_model()
            try:
                self._landmarker = TasksFaceLandmarker()
            except Exception as exc:
                print(f"[MediaPipe] Init failed: {exc}")
                print("[MediaPipe] Continuing without landmark detection.")

        # State
        self._frame_idx = 0
        self._prev_ear  = 0.0
        self._prev_pose = (0.0, 0.0, 0.0)
        self._fps_buf   = deque(maxlen=30)

    # ─────────────────────────────────────────────────────────
    def process_frame(self, raw: np.ndarray) -> dict:
        t0 = time.monotonic()

        # 1. NIR preprocessing
        proc_gray = self.preprocessor.process(raw)
        frame_bgr = cv2.cvtColor(proc_gray, cv2.COLOR_GRAY2BGR)

        # 2. MediaPipe Tasks landmark detection
        lms = self._landmarker.detect(frame_bgr) if self._landmarker else None

        ear_l = ear_r = ear = mar = 0.0
        pitch = yaw = roll = 0.0
        nod   = False

        if lms is not None and len(lms) == 478:
            # Extract eye / mouth geometry from 478-pt mesh
            ear_l = compute_ear(lms[cfg.LEFT_EYE_IDX])
            ear_r = compute_ear(lms[cfg.RIGHT_EYE_IDX])
            ear   = float(np.clip((ear_l + ear_r) / 2.0, 0.0, 1.0))
            mar   = compute_mar(lms[cfg.MOUTH_IDX])

            # Head pose from 6 stable landmarks
            pose_result = self.pose_est.estimate(lms[cfg.POSE_IDX])
            if pose_result:
                pitch, yaw, roll = pose_result
                nod = HeadPoseEstimator.is_nodding_off(pitch, yaw)
        else:
            # Fallback: derive rough EAR from pixel brightness
            ear = self._pixel_ear(proc_gray)

        # 3. PERCLOS calibration (first CALIBRATION_SEC seconds)
        if self._frame_idx < cfg.CALIBRATION_SEC * cfg.TARGET_FPS:
            self.perclos.calibrate(ear)
        perclos_score = self.perclos.update(ear)

        # 4. Feature velocities (finite differences)
        blink_vel = abs(ear - self._prev_ear)
        head_vel  = float(np.linalg.norm([
            pitch - self._prev_pose[0],
            yaw   - self._prev_pose[1],
            roll  - self._prev_pose[2],
        ]))
        self._prev_ear  = ear
        self._prev_pose = (pitch, yaw, roll)

        # 5. Build temporal feature vector
        self.feat_buf.push(ear_l, ear_r, mar, pitch, yaw, roll,
                           blink_vel, head_vel, perclos_score)

        # 6. LSTM inference (cold-start: first SEQ_LEN frames skipped)
        micro = 0.0
        if self.feat_buf.ready():
            with torch.no_grad():
                micro = float(self.lstm(self.feat_buf.as_tensor()).item())

        # 7. Raw alert level from composite score
        raw_level = 0
        if micro > cfg.ALERT_3_MICROSLEEP or perclos_score > cfg.ALERT_3_PERCLOS:
            raw_level = 3
        elif micro > cfg.ALERT_2_MICROSLEEP or perclos_score > cfg.ALERT_2_PERCLOS:
            raw_level = 2
        elif perclos_score > cfg.ALERT_1_PERCLOS or nod:
            raw_level = 1

        # 8. Hysteresis + cooldown filter
        confirmed = self.alert_sm.update(raw_level)

        self._fps_buf.append(time.monotonic() - t0)
        fps = 1.0 / (sum(self._fps_buf) / len(self._fps_buf) + 1e-9)
        self._frame_idx += 1
        
        

        return {
            "alert":         confirmed,
            "perclos":       perclos_score,
            "micro":         micro,
            "ear":           ear,
            "pitch":         pitch,
            "yaw":           yaw,
            "roll":          roll,
            "fps":           fps,
            "calibrated":    self.perclos.calibrated,
            "calib_elapsed": self._frame_idx / cfg.TARGET_FPS,
            "frame":         frame_bgr,
        }

    @staticmethod
    def _pixel_ear(gray: np.ndarray) -> float:
        """Rough EAR proxy from pixel brightness when no landmark model is available."""
        h, w  = gray.shape
        cx, cy = w // 2, h // 2
        roi = gray[max(0, cy - 40):cy, max(0, cx - 80):cx + 80]
        return float(np.clip(np.mean(roi) / 180.0, 0.05, 0.45)) if roi.size else 0.25

    # ─────────────────────────────────────────────────────────
    def run(self):
        print("System running. Press Q to quit.")
        try:
            while True:
                t_start = time.monotonic()
                ok, raw  = self.cap.read()
                if not ok:
                    print("[Camera] Frame read failed — exiting.")
                    break

                state = self.process_frame(raw)

                if self.show_display:
                    cv2.imshow("Driver Fatigue Detection",
                               draw_overlay(state["frame"], state))
                    elapsed = time.monotonic() - t_start
                    wait_ms = max(1, int((1.0 / cfg.TARGET_FPS - elapsed) * 1000))
                    if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
                        break
                else:
                    lvl = state["alert"]
                    if lvl:
                        tag = {1: "WARNING", 2: "DANGER", 3: "CRITICAL"}[lvl]
                        print(f"[{tag}] "
                              f"PERCLOS={state['perclos']:.2f}  "
                              f"Micro={state['micro']:.2f}  "
                              f"Pitch={state['pitch']:+.1f}  "
                              f"FPS={state['fps']:.0f}")
                    elapsed = time.monotonic() - t_start
                    time.sleep(max(0.0, 1.0 / cfg.TARGET_FPS - elapsed))
        finally:
            self.cap.release()
            if self._landmarker:
                self._landmarker.close()
            if self.show_display:
                cv2.destroyAllWindows()
            print("System stopped.")


# ─────────────────────────────────────────────────────────────
# SECTION 13 — ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Driver Fatigue Detection — MediaPipe Tasks API"
    )
    ap.add_argument("--sim",        action="store_true",
                    help="Simulated NIR feed (no camera / model file needed)")
    ap.add_argument("--cam",        type=int, default=0,
                    help="Camera device index (default 0)")
    ap.add_argument("--no-display", action="store_true",
                    help="Headless — print alerts to stdout only")
    args = ap.parse_args()

    FatigueDetectionSystem(
        sim_mode     = args.sim,
        cam_index    = args.cam,
        show_display = not args.no_display,
    ).run()


if __name__ == "__main__":
    main()
