"""Morpheus – Temporal Vision Web Demo
Interactive real-time webcam and video file drowsiness/engagement estimation powered by MorpheusLRCN.
"""
import base64
from collections import deque
import io
import os
from pathlib import Path
import tempfile
import time
from typing import Dict, List, Optional

# Enable pure-python protobuf shim only for protobuf 5+ (protobuf 3/4 work natively)
try:
    import importlib.metadata
    _pb_major = int(importlib.metadata.version("protobuf").split(".")[0])
except Exception:
    _pb_major = 0

if _pb_major >= 5:
    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    import google.protobuf.message_factory
    if not hasattr(google.protobuf.message_factory.MessageFactory, "GetPrototype"):
        google.protobuf.message_factory.MessageFactory.GetPrototype = lambda self, descriptor: google.protobuf.message_factory.GetMessageClass(descriptor)
    import google.protobuf.symbol_database
    if not hasattr(google.protobuf.symbol_database.SymbolDatabase, "GetPrototype"):
        google.protobuf.symbol_database.SymbolDatabase.GetPrototype = lambda self, descriptor: google.protobuf.message_factory.GetMessageClass(descriptor)
    import google.protobuf.descriptor
    if not hasattr(google.protobuf.descriptor.FieldDescriptor, "label"):
        google.protobuf.descriptor.FieldDescriptor.label = property(lambda self: self._label)

import cv2
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import mediapipe as mp
import numpy as np
from pydantic import BaseModel
import torch
import uvicorn

from morpheus.dataset import MEAN, STD
from morpheus.model import load_checkpoint

# Initialize FastAPI app
app = FastAPI(title="Morpheus – Temporal Vision Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model
DEVICE = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
if DEVICE.type == "cpu":
    torch.set_num_threads(1)
CKPT_PATH = Path("runs/exp1/morpheus_best.pt")

FATIGUE_THRESHOLD = 0.50
print(f"Loading Morpheus model from {CKPT_PATH} onto {DEVICE}...")
model, meta = load_checkpoint(str(CKPT_PATH), device=DEVICE)
model.eval()

CLASSES = meta["classes"]  # ['Engaged', 'Fatigued']
FRAME_COUNT = meta["frames"]  # 16
CROP_SIZE = meta["size"]  # 112

# MediaPipe FaceMesh for Eye Aspect Ratio (EAR), Yawn Detection & Face Tracking
FACE_MESH = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.35,
    min_tracking_confidence=0.35,
)
VIDEO_FACE_MESH = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.35,
)

# FaceMesh Landmark indices
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
MOUTH_INDICES = [61, 291, 13, 14]

# Haar Cascade fallback for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
CASCADE = cv2.CascadeClassifier(CASCADE_PATH)

# In-memory session buffers
session_buffers: Dict[str, deque] = {}           # cached CNN feature vectors per frame
session_boxes: Dict[str, Optional[List[int]]] = {} # smoothed face box [x, y, w, h]
session_alert_ear: Dict[str, float] = {}         # adaptive alert open-eye EAR baseline
session_ear_history: Dict[str, deque] = {}       # recent non-blink EAR observations
session_eye_scores: Dict[str, deque] = {}        # rolling instantaneous fatigue signals


def _extract_frame_feature(cropped_bgr: np.ndarray) -> torch.Tensor:
    """Runs the CNN spatial encoder once for a single 112x112 face crop."""
    cr_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    norm = (cr_rgb.astype(np.float32) / 255.0 - MEAN) / STD
    x1 = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if hasattr(model, "backbone"):
            feat = model.pool(model.backbone(x1)).flatten(1).squeeze(0)
        else:
            feat = model.proj(model.pool(model.features(x1)).flatten(1)).squeeze(0)
    return feat.cpu()


def _classify_features(feat_seq: torch.Tensor) -> np.ndarray:
    """Runs only the temporal LSTM + classification head on (1, T, D) features."""
    x_seq = feat_seq.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if hasattr(model, "backbone"):
            _, (h, _) = model.lstm(x_seq)
            logits = model.fc(model.drop(h[-1]))
        else:
            out, _ = model.lstm(x_seq)
            feat = out[:, -1] if model.pool_mode == "last" else out.mean(dim=1)
            logits = model.head(feat)
        return torch.softmax(logits, dim=1)[0].cpu().numpy()


def calculate_ear(landmarks, eye_indices, w: float, h: float) -> float:
    """Computes Eye Aspect Ratio (EAR) = (v1 + v2) / (2 * horiz)."""
    pts = [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in eye_indices]
    p1, p2, p3, p4, p5, p6 = pts
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    horiz = np.linalg.norm(p1 - p4)
    if horiz < 1e-5:
        return 0.0
    return float((v1 + v2) / (2.0 * horiz))


def calculate_mar(landmarks, mouth_indices, w: float, h: float) -> float:
    """Computes Mouth Aspect Ratio (MAR) for yawn detection."""
    p_left = np.array([landmarks[mouth_indices[0]].x * w, landmarks[mouth_indices[0]].y * h])
    p_right = np.array([landmarks[mouth_indices[1]].x * w, landmarks[mouth_indices[1]].y * h])
    p_top = np.array([landmarks[mouth_indices[2]].x * w, landmarks[mouth_indices[2]].y * h])
    p_bot = np.array([landmarks[mouth_indices[3]].x * w, landmarks[mouth_indices[3]].y * h])
    vert = np.linalg.norm(p_top - p_bot)
    horiz = np.linalg.norm(p_left - p_right)
    if horiz < 1e-5:
        return 0.0
    return float(vert / horiz)


def extract_face_box_from_landmarks(landmarks, w: int, h: int) -> List[int]:
    """Computes a stable, tight face box matching the Haar cascade training scale."""
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    fw = max_x - min_x
    fh = max_y - min_y
    pad_x = int(fw * 0.05)
    pad_y = int(fh * 0.05)
    bx = max(0, int(min_x - pad_x))
    by = max(0, int(min_y - pad_y))
    bw = min(w - bx, int(fw + 2 * pad_x))
    bh = min(h - by, int(fh + 2 * pad_y))
    return [bx, by, bw, bh]


def detect_face_box(frame):
    """Fallback: frontal face cascade -> [x, y, w, h]."""
    if CASCADE.empty():
        return None
    h, w = frame.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return [int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale)]


def crop_face_frame(frame, box, size=112):
    """Square crop centered on face box with margin, fallback to center crop."""
    h, w = frame.shape[:2]
    if box is None:
        cx, cy, side = w / 2.0, h / 2.0, min(h, w)
    else:
        fx, fy, fw, fh = box
        cx, cy, side = fx + fw / 2.0, fy + fh / 2.0, max(fw, fh) * 1.8
    side = int(min(side, h, w))
    x0 = int(np.clip(cx - side / 2.0, 0, w - side))
    y0 = int(np.clip(cy - side / 2.0, 0, h - side))
    cropped = frame[y0:y0 + side, x0:x0 + side]
    return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)


class FrameRequest(BaseModel):
    session_id: str
    image_base64: str  # JPEG data url or pure base64


@app.post("/api/process_frame")
async def process_frame(req: FrameRequest):
    sid = req.session_id
    if sid not in session_buffers:
        session_buffers[sid] = deque(maxlen=FRAME_COUNT)
        session_boxes[sid] = None
        session_alert_ear[sid] = 0.22
        session_ear_history[sid] = deque(maxlen=30)
        session_eye_scores[sid] = deque(maxlen=6)

    # Decode image
    try:
        raw_b64 = req.image_base64
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return JSONResponse({"error": "Failed to decode frame"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 1. MediaPipe FaceMesh: Self-Calibrated Eye Aspect Ratio (EAR), Yawn Detection & Face Box
    box = None
    frame_fatigue = 0.05

    try:
        mesh_results = FACE_MESH.process(rgb)
        if mesh_results.multi_face_landmarks:
            lms = mesh_results.multi_face_landmarks[0].landmark
            box = extract_face_box_from_landmarks(lms, w, h)
            session_boxes[sid] = box

            r_ear = calculate_ear(lms, RIGHT_EYE_INDICES, float(w), float(h))
            l_ear = calculate_ear(lms, LEFT_EYE_INDICES, float(w), float(h))
            avg_ear = (r_ear + l_ear) / 2.0
            mar = calculate_mar(lms, MOUTH_INDICES, float(w), float(h))

            # Calibrate open-eye baseline from the user's own session (handles glasses & camera angle)
            if avg_ear >= 0.145:
                session_ear_history[sid].append(avg_ear)
            if session_ear_history[sid]:
                alert_ref = float(np.clip(np.percentile(list(session_ear_history[sid]), 85), 0.18, 0.34))
            else:
                alert_ref = session_alert_ear.get(sid, 0.22)
            session_alert_ear[sid] = alert_ref

            open_th = alert_ref * 0.80
            closed_th = max(0.135, alert_ref * 0.65)

            if avg_ear >= open_th:
                frame_fatigue = 0.05
            elif avg_ear <= closed_th:
                frame_fatigue = 0.95
            else:
                ratio = (open_th - avg_ear) / max(open_th - closed_th, 1e-5)
                frame_fatigue = float(np.clip(0.05 + ratio * 0.65, 0.05, 0.70))

            # Yawn detection
            if mar > 0.60:
                frame_fatigue = max(frame_fatigue, 0.90)

            session_eye_scores[sid].append(frame_fatigue)
        else:
            # Fallback to Haar Cascade if mesh is temporarily lost
            box = detect_face_box(frame)
            if box is not None:
                session_boxes[sid] = box
            else:
                box = session_boxes.get(sid)

            if session_eye_scores.get(sid):
                session_eye_scores[sid].append(session_eye_scores[sid][-1])
            else:
                session_eye_scores[sid].append(0.10)
    except Exception as e:
        print("Mesh process warning:", e)
        box = detect_face_box(frame) or session_boxes.get(sid)
        if session_eye_scores.get(sid):
            session_eye_scores[sid].append(session_eye_scores[sid][-1])
        else:
            session_eye_scores[sid].append(0.10)

    # 2. Extract and cache single-frame 1280-D CNN feature (16x faster than re-encoding the window)
    cropped = crop_face_frame(frame, box, size=CROP_SIZE)
    frame_feat = _extract_frame_feature(cropped)
    session_buffers[sid].append(frame_feat)

    buf_len = len(session_buffers[sid])
    MIN_READY_FRAMES = 3

    # Fast start: require only 3 frames (<1 second) to start showing live inference!
    if buf_len < MIN_READY_FRAMES:
        return {
            "status": "buffering",
            "buffer_len": buf_len,
            "buffer_max": FRAME_COUNT,
            "face_box": box,
            "prediction": "Buffering...",
            "probabilities": {"Engaged": 0.5, "Fatigued": 0.5},
            "is_fatigued": False,
        }

    # Interpolate/tile cached features to 16 steps for the LSTM head
    if buf_len < FRAME_COUNT:
        idx = np.linspace(0, buf_len - 1, FRAME_COUNT).astype(int)
        feats_for_model = torch.stack([session_buffers[sid][i] for i in idx])
    else:
        feats_for_model = torch.stack(list(session_buffers[sid]))

    # Blink-immune temporal EAR smoothing (median suppresses single-frame blinks)
    scores = list(session_eye_scores[sid])
    weights = np.linspace(0.6, 1.0, len(scores))
    weights /= weights.sum()
    smooth_ear_fatigue = 0.5 * float(np.median(scores)) + 0.5 * float(np.dot(scores, weights))

    # 3. Temporal Model Inference (LSTM + Linear Head only)
    probs = _classify_features(feats_for_model)

    p_dict = {c: float(probs[i]) for i, c in enumerate(CLASSES)}
    model_p_fat = p_dict.get("Fatigued", float(probs[-1]))

    # 4. Calibrated Multi-Signal Blend:
    if smooth_ear_fatigue >= 0.55:
        p_fat = max(0.65, 0.75 * smooth_ear_fatigue + 0.25 * model_p_fat)
    elif smooth_ear_fatigue <= 0.22:
        p_fat = min(0.38, 0.45 * smooth_ear_fatigue + 0.35 * model_p_fat)
    else:
        p_fat = 0.60 * smooth_ear_fatigue + 0.40 * model_p_fat

    p_fat = float(np.clip(p_fat, 0.03, 0.97))
    is_fatigued = p_fat >= FATIGUE_THRESHOLD
    pred_label = "Fatigued" if is_fatigued else "Engaged"

    p_dict["Fatigued"] = round(p_fat, 3)
    p_dict["Engaged"] = round(1.0 - p_fat, 3)
    conf = round(p_fat if is_fatigued else (1.0 - p_fat), 3)

    return {
        "status": "ready",
        "buffer_len": buf_len,
        "buffer_max": FRAME_COUNT,
        "face_box": box,
        "prediction": pred_label,
        "probabilities": p_dict,
        "is_fatigued": is_fatigued,
        "confidence": conf,
    }


@app.post("/api/reset_session")
async def reset_session(req: Dict[str, str]):
    sid = req.get("session_id", "default")
    if sid in session_buffers:
        session_buffers[sid].clear()
        session_boxes[sid] = None
    if sid in session_eye_scores:
        session_eye_scores[sid].clear()
    if sid in session_ear_history:
        session_ear_history[sid].clear()
    session_alert_ear.pop(sid, None)
    return {"status": "cleared"}


@app.post("/api/analyze_video")
async def analyze_video(file: UploadFile = File(...)):
    """Processes an uploaded video file through Morpheus and returns timeline predictions."""
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            tmp.write(chunk)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        Path(tmp_path).unlink(missing_ok=True)
        return JSONResponse({"error": "Unable to open video"}, status_code=400)

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0 or fps > 120:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        Path(tmp_path).unlink(missing_ok=True)
        return JSONResponse({"error": "Video too short or unreadable"}, status_code=400)

    duration_sec = total_frames / fps
    window_sec = min(8.0, max(1.0, duration_sec))
    n_windows = min(10, int(max(1, (duration_sec - window_sec) // 4.0 + 1)))
    if duration_sec <= window_sec or n_windows == 1:
        window_starts = [0.0]
    else:
        window_starts = np.linspace(0.0, max(0.0, duration_sec - window_sec), n_windows).tolist()

    # Sample 8 frames per window and interpolate 8 -> 16 features for fast CPU inference
    WIN_SAMPLES = 8
    win_specs = []
    all_needed = set()
    for start_t in window_starts:
        idxs = []
        for f_idx in range(WIN_SAMPLES):
            t_sec = start_t + (f_idx / max(WIN_SAMPLES - 1, 1)) * min(window_sec, max(duration_sec - start_t, 0.5))
            fi = int(np.clip(t_sec * fps, 0, total_frames - 1))
            idxs.append(fi)
            all_needed.add(fi)
        win_specs.append((start_t, idxs))

    # Decode only needed frames in one forward pass and downscale immediately to <= 320px
    frame_cache: Dict[int, np.ndarray] = {}
    cur_idx = 0
    for target_idx in sorted(all_needed):
        if target_idx - cur_idx > 150:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            cur_idx = target_idx
        while cur_idx < target_idx:
            if not cap.grab():
                break
            cur_idx += 1
        if cur_idx == target_idx:
            ok, fr = cap.read()
            if not ok:
                continue
            cur_idx += 1
            fh, fw = fr.shape[:2]
            scale = min(1.0, 320.0 / max(fh, fw))
            if scale < 1.0:
                fr = cv2.resize(fr, (int(fw * scale), int(fh * scale)), interpolation=cv2.INTER_AREA)
            frame_cache[target_idx] = fr

    cap.release()
    Path(tmp_path).unlink(missing_ok=True)

    results = []
    last_box = None

    for start_t, idxs in win_specs:
        frames = [frame_cache[i] for i in idxs if i in frame_cache]
        if len(frames) < 3:
            continue

        # Run FaceMesh on up to 3 frames per window for both face box & EAR
        box = None
        ears = []
        probe_indices = sorted({0, len(frames) // 2, len(frames) - 1})
        for p_i in probe_indices:
            fr = frames[p_i]
            fr_rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            m_res = VIDEO_FACE_MESH.process(fr_rgb)
            if m_res.multi_face_landmarks:
                lms = m_res.multi_face_landmarks[0].landmark
                fh, fw = fr.shape[:2]
                if box is None:
                    box = extract_face_box_from_landmarks(lms, fw, fh)
                r_e = calculate_ear(lms, RIGHT_EYE_INDICES, float(fw), float(fh))
                l_e = calculate_ear(lms, LEFT_EYE_INDICES, float(fw), float(fh))
                ears.append((r_e + l_e) / 2.0)

        if box is None:
            for check_idx in [len(frames) // 2, 0, len(frames) - 1]:
                box = detect_face_box(frames[check_idx])
                if box is not None:
                    break

        if box is None:
            if last_box is not None:
                box = last_box
            else:
                results.append({
                    "timestamp_sec": round(start_t + window_sec / 2.0, 1),
                    "fatigue_probability": None,
                    "prediction": "No face",
                    "face_detected": False,
                })
                continue
        else:
            last_box = box

        # Batch the 8 face crops through the CNN once, then interpolate to 16 steps for LSTM
        norm_crops = []
        for fr in frames:
            cr = crop_face_frame(fr, box, size=CROP_SIZE)
            rgb = cv2.cvtColor(cr, cv2.COLOR_BGR2RGB)
            norm_crops.append((rgb.astype(np.float32) / 255.0 - MEAN) / STD)

        x_batch = torch.from_numpy(np.stack(norm_crops).transpose(0, 3, 1, 2)).to(DEVICE)
        with torch.no_grad():
            if hasattr(model, "backbone"):
                feats = model.pool(model.backbone(x_batch)).flatten(1)
            else:
                feats = model.proj(model.pool(model.features(x_batch)).flatten(1))
        interp_idx = np.linspace(0, len(frames) - 1, FRAME_COUNT).astype(int)
        probs = _classify_features(feats[interp_idx].cpu())

        p_fatigued = float(probs[CLASSES.index("Fatigued")]) if "Fatigued" in CLASSES else float(probs[1])
        avg_win_ear = float(np.mean(ears)) if ears else None

        results.append({
            "timestamp_sec": round(start_t + window_sec / 2.0, 1),
            "fatigue_probability": round(float(np.clip(p_fatigued, 0.03, 0.97)), 3),
            "prediction": "Engaged",
            "face_detected": True,
            "_avg_ear": avg_win_ear,
        })

    if not results:
        return JSONResponse({"error": "Video too short or unreadable"}, status_code=400)

    # Only smooth and vote on windows where a face was actually detected
    valid = [r for r in results if r.get("face_detected", False)]

    if not valid:
        return JSONResponse(
            {"error": "No face detected in any window. Please upload a video with a visible face."},
            status_code=400
        )

    # Per-video adaptive EAR calibration across detected windows
    win_ears = [r["_avg_ear"] for r in valid if r.get("_avg_ear") is not None and r["_avg_ear"] >= 0.14]
    if win_ears:
        video_ear_ref = float(np.clip(np.percentile(win_ears, 85), 0.18, 0.34))
        for r in valid:
            w_ear = r.pop("_avg_ear", None)
            if w_ear is not None:
                if w_ear >= video_ear_ref * 0.80:
                    r["fatigue_probability"] = min(0.35, r["fatigue_probability"] * 0.45)
                elif w_ear <= max(0.135, video_ear_ref * 0.65):
                    r["fatigue_probability"] = max(0.70, r["fatigue_probability"])
    else:
        for r in valid:
            r.pop("_avg_ear", None)

    # --- 3-window centred moving-average smoothing on valid windows only ---
    raw_probs = [r["fatigue_probability"] for r in valid]
    smoothed = []
    for i in range(len(raw_probs)):
        lo = max(0, i - 1)
        hi = min(len(raw_probs), i + 2)
        smoothed.append(round(float(np.mean(raw_probs[lo:hi])), 3))

    for i, r in enumerate(valid):
        r["fatigue_probability"] = smoothed[i]
        r["prediction"] = "Fatigued" if smoothed[i] >= FATIGUE_THRESHOLD else "Engaged"

    fatigue_votes = sum(1 for r in valid if r["prediction"] == "Fatigued")
    overall = "Fatigued" if fatigue_votes >= len(valid) / 2.0 else "Engaged"

    return {
        "duration_sec": round(duration_sec, 1),
        "total_windows": len(valid),
        "overall_decision": overall,
        "fatigue_window_percentage": round((fatigue_votes / len(valid)) * 100, 1),
        "timeline": results,  # includes no-face windows for full timeline view
    }


@app.get("/health")
async def health():
    return {"status": "ok", "device": str(DEVICE), "classes": CLASSES}


@app.get("/Morpheus_Paper.pdf")
async def get_paper():
    p = Path("Morpheus_Paper.pdf")
    if p.exists():
        return FileResponse(p, media_type="application/pdf")
    return JSONResponse({"error": "Paper not found"}, status_code=404)


@app.get("/runs/{file_path:path}")
async def get_run_files(file_path: str):
    p = Path("runs") / file_path
    if p.exists() and p.is_file():
        return FileResponse(p)
    return JSONResponse({"error": "File not found"}, status_code=404)


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTML_CONTENT


HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Morpheus – Temporal Vision Live Demo</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-dark: #090b10;
      --bg-card: rgba(18, 22, 34, 0.75);
      --bg-card-hover: rgba(25, 31, 48, 0.85);
      --border-card: rgba(255, 255, 255, 0.08);
      --border-focus: rgba(99, 102, 241, 0.5);
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --accent-primary: #6366f1;
      --accent-gradient: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
      --status-engaged: #10b981;
      --status-engaged-glow: rgba(16, 185, 129, 0.25);
      --status-fatigued: #ef4444;
      --status-fatigued-glow: rgba(239, 68, 68, 0.35);
      --status-buffering: #f59e0b;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background-color: var(--bg-dark);
      background-image: 
        radial-gradient(circle at 15% 20%, rgba(99, 102, 241, 0.12) 0%, transparent 40%),
        radial-gradient(circle at 85% 80%, rgba(236, 72, 153, 0.08) 0%, transparent 45%);
      color: var(--text-main);
      font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
      min-height: 100vh;
      overflow-x: hidden;
    }

    /* Header */
    header {
      backdrop-filter: blur(12px);
      background: rgba(9, 11, 16, 0.8);
      border-bottom: 1px solid var(--border-card);
      position: sticky;
      top: 0;
      z-index: 100;
      padding: 1rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }

    .brand-icon {
      width: 36px;
      height: 36px;
      border-radius: 10px;
      background: var(--accent-gradient);
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 0 15px rgba(99, 102, 241, 0.5);
    }

    .brand-icon svg { width: 22px; height: 22px; fill: white; }

    .brand-title {
      font-size: 1.35rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      background: var(--accent-gradient);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }

    .brand-tag {
      background: rgba(99, 102, 241, 0.15);
      border: 1px solid rgba(99, 102, 241, 0.3);
      color: #c7d2fe;
      font-size: 0.72rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      padding: 0.2rem 0.55rem;
      border-radius: 9999px;
    }

    .header-links {
      display: flex;
      gap: 1rem;
      align-items: center;
    }

    .btn-secondary {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid var(--border-card);
      color: var(--text-main);
      padding: 0.5rem 1rem;
      border-radius: 8px;
      font-size: 0.85rem;
      font-weight: 500;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      transition: all 0.2s ease;
      cursor: pointer;
    }

    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.12);
      border-color: rgba(255, 255, 255, 0.2);
      transform: translateY(-1px);
    }

    /* Main Container */
    main {
      max-width: 1380px;
      margin: 2rem auto;
      padding: 0 1.5rem;
    }

    /* Tabs */
    .tabs-header {
      display: flex;
      gap: 0.5rem;
      margin-bottom: 1.5rem;
      border-bottom: 1px solid var(--border-card);
      padding-bottom: 0.5rem;
    }

    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      font-family: inherit;
      font-size: 1rem;
      font-weight: 600;
      padding: 0.6rem 1.25rem;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.2s ease;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .tab-btn.active {
      background: rgba(99, 102, 241, 0.18);
      color: #e0e7ff;
      border: 1px solid rgba(99, 102, 241, 0.35);
    }

    /* Grid Layout */
    .dashboard-grid {
      display: grid;
      grid-template-columns: 1.6fr 1fr;
      gap: 1.75rem;
    }

    @media (max-width: 1024px) {
      .dashboard-grid { grid-template-columns: 1fr; }
    }

    /* Card Component */
    .glass-card {
      background: var(--bg-card);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border-card);
      border-radius: 16px;
      padding: 1.5rem;
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
      position: relative;
      overflow: hidden;
    }

    /* Video Player Area */
    .video-viewport {
      position: relative;
      width: 100%;
      height: 440px;
      background: #000;
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: inset 0 0 20px rgba(0, 0, 0, 0.8);
      border: 1px solid rgba(255, 255, 255, 0.05);
    }

    #webcamVideo {
      width: 100%;
      height: 100%;
      object-fit: cover;
      transform: scaleX(-1); /* mirror */
    }

    #overlayCanvas {
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }

    .camera-placeholder {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 1rem;
      color: var(--text-muted);
      position: absolute;
    }

    .camera-placeholder svg {
      width: 64px;
      height: 64px;
      opacity: 0.3;
      stroke: currentColor;
    }

    /* Controls Bar */
    .controls-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 1rem;
      gap: 1rem;
      flex-wrap: wrap;
    }

    .btn-primary {
      background: var(--accent-gradient);
      color: white;
      border: none;
      padding: 0.65rem 1.4rem;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      box-shadow: 0 4px 15px rgba(99, 102, 241, 0.35);
      transition: all 0.2s ease;
    }

    .btn-primary:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5);
    }

    .btn-danger {
      background: #ef4444;
      color: white;
      border: none;
      padding: 0.65rem 1.4rem;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s ease;
    }

    .btn-danger:hover {
      background: #dc2626;
    }

    /* Metrics & States Column */
    .sidebar-stack {
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
    }

    /* Status Banner Box */
    .status-display-box {
      text-align: center;
      padding: 1.75rem 1rem;
      border-radius: 12px;
      transition: all 0.3s ease;
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border-card);
    }

    .status-display-box.engaged {
      background: var(--status-engaged-glow);
      border-color: rgba(16, 185, 129, 0.4);
    }

    .status-display-box.fatigued {
      background: var(--status-fatigued-glow);
      border-color: rgba(239, 68, 68, 0.5);
      animation: alertPulse 1.5s infinite alternate;
    }

    @keyframes alertPulse {
      0% { box-shadow: 0 0 10px rgba(239, 68, 68, 0.2); }
      100% { box-shadow: 0 0 35px rgba(239, 68, 68, 0.6); }
    }

    .status-pill {
      display: inline-block;
      font-size: 0.8rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      margin-bottom: 0.5rem;
      color: var(--text-muted);
    }

    .status-value {
      font-size: 2.25rem;
      font-weight: 800;
      letter-spacing: -0.02em;
    }

    .status-display-box.engaged .status-value { color: #34d399; }
    .status-display-box.fatigued .status-value { color: #f87171; }

    /* Probability Bars */
    .prob-bar-container {
      margin-top: 1.25rem;
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
    }

    .prob-row {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
    }

    .prob-labels {
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      font-weight: 500;
    }

    .bar-track {
      width: 100%;
      height: 8px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 9999px;
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      border-radius: 9999px;
      transition: width 0.25s ease-out;
    }

    .fill-engaged { background: linear-gradient(90deg, #10b981, #34d399); }
    .fill-fatigued { background: linear-gradient(90deg, #f87171, #ef4444); }

    /* Sequence Buffer Grid */
    .buffer-grid {
      display: grid;
      grid-template-columns: repeat(16, 1fr);
      gap: 3px;
      margin-top: 0.75rem;
    }

    .buffer-cell {
      height: 14px;
      background: rgba(255, 255, 255, 0.06);
      border-radius: 2px;
      transition: background-color 0.2s ease;
    }

    .buffer-cell.filled {
      background: var(--accent-primary);
      box-shadow: 0 0 4px var(--accent-primary);
    }

    /* Specs & Stats Grid */
    .specs-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.75rem;
      margin-top: 0.75rem;
    }

    .spec-item {
      background: rgba(255, 255, 255, 0.02);
      border: 1px solid var(--border-card);
      border-radius: 8px;
      padding: 0.6rem 0.8rem;
    }

    .spec-label {
      font-size: 0.72rem;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .spec-value {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.95rem;
      font-weight: 600;
      color: #e2e8f0;
      margin-top: 0.15rem;
    }

    /* Upload Zone */
    .upload-zone {
      border: 2px dashed rgba(255, 255, 255, 0.15);
      border-radius: 12px;
      padding: 2.5rem 1.5rem;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
      background: rgba(255, 255, 255, 0.02);
    }

    .upload-zone:hover, .upload-zone.dragover {
      border-color: var(--accent-primary);
      background: rgba(99, 102, 241, 0.08);
    }

    .upload-zone svg {
      width: 48px;
      height: 48px;
      stroke: var(--accent-primary);
      margin-bottom: 0.75rem;
    }

    /* Audio alert toggle */
    .audio-toggle {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      font-size: 0.85rem;
      color: var(--text-muted);
      cursor: pointer;
      user-select: none;
    }

    .audio-toggle input { cursor: pointer; accent-color: var(--accent-primary); }

    /* Timeline list */
    .timeline-container {
      max-height: 280px;
      overflow-y: auto;
      margin-top: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
    }

    .timeline-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 0.5rem 0.8rem;
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.03);
      font-size: 0.82rem;
    }
  </style>
</head>
<body>

  <!-- Top Navigation -->
  <header>
    <div class="brand">
      <div class="brand-icon">
        <svg viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/></svg>
      </div>
      <div>
        <div class="brand-title">MORPHEUS</div>
      </div>
      <div class="brand-tag">Temporal Vision AI</div>
    </div>
    <div class="header-links">
      <a href="/Morpheus_Paper.pdf" target="_blank" class="btn-secondary">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
        Read Paper
      </a>
      <a href="https://github.com/MukundBansal/ProjectMorpheus" target="_blank" class="btn-secondary">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12z"/></svg>
        GitHub
      </a>
    </div>
  </header>

  <main>
    <!-- View Switcher Tabs -->
    <div class="tabs-header">
      <button class="tab-btn active" id="tabWebcamBtn" onclick="switchTab('webcam')">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>
        Live Webcam Demo
      </button>
      <button class="tab-btn" id="tabUploadBtn" onclick="switchTab('upload')">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        Video File Analysis
      </button>
    </div>

    <!-- Main Content Area -->
    <div class="dashboard-grid">
      
      <!-- Left Column: Video Viewport -->
      <div>
        <!-- Webcam Tab View -->
        <div id="webcamView" class="glass-card">
          <div class="video-viewport">
            <video id="webcamVideo" autoplay playsinline muted></video>
            <canvas id="overlayCanvas"></canvas>
            <div id="cameraPlaceholder" class="camera-placeholder">
              <svg viewBox="0 0 24 24" fill="none" stroke-width="1.5"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>
              <p>Camera feed is inactive. Click "Start Camera" below.</p>
            </div>
          </div>

          <!-- Video Controls -->
          <div class="controls-bar">
            <div style="display:flex; gap:0.6rem;">
              <button id="toggleCameraBtn" class="btn-primary" onclick="toggleCamera()">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
                Start Camera
              </button>
              <button class="btn-secondary" onclick="resetBuffer()">
                Reset Buffer
              </button>
            </div>

            <label class="audio-toggle">
              <input type="checkbox" id="audioAlertToggle" checked>
              <span>Audible Fatigue Alarm</span>
            </label>
          </div>
        </div>

        <!-- Video Upload Tab View -->
        <div id="uploadView" class="glass-card" style="display:none;">
          <div class="upload-zone" id="dropZone" onclick="document.getElementById('videoFileInput').click()">
            <svg viewBox="0 0 24 24" fill="none" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            <h3>Drag & Drop Video File (.mp4, .mov)</h3>
            <p style="color:var(--text-muted); font-size:0.85rem; margin-top:0.4rem;">Or click here to browse from your computer</p>
            <input type="file" id="videoFileInput" accept="video/mp4,video/quicktime" style="display:none;" onchange="handleFileSelect(event)">
          </div>

          <div id="uploadProgress" style="display:none; margin-top:1.5rem;">
            <p id="uploadStatusText" style="font-size:0.9rem; margin-bottom:0.5rem; color:#93c5fd;">Analyzing video windows through Morpheus...</p>
            <div class="bar-track"><div id="uploadProgressBar" class="bar-fill fill-engaged" style="width: 40%;"></div></div>
          </div>

          <div id="uploadResults" style="display:none; margin-top:1.5rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">
              <h4 style="font-size:1.05rem;">Session Drift Timeline</h4>
              <span id="overallDecisionBadge" class="brand-tag"></span>
            </div>
            <div class="timeline-container" id="timelineList"></div>
          </div>
        </div>
      </div>

      <!-- Right Column: Status & Real-Time Stats -->
      <div class="sidebar-stack">
        
        <!-- Cognitive State Card -->
        <div class="glass-card">
          <div class="status-display-box" id="statusBox">
            <span class="status-pill">Predicted Cognitive State</span>
            <div class="status-value" id="statusLabel">Standby</div>
            <p id="statusSub" style="color:var(--text-muted); font-size:0.85rem; margin-top:0.35rem;">Waiting for video feed...</p>
          </div>

          <!-- Probability Bars -->
          <div class="prob-bar-container">
            <div class="prob-row">
              <div class="prob-labels">
                <span>Engaged (Alert)</span>
                <span id="engagedProbText">0.0%</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill fill-engaged" id="engagedBar" style="width: 0%;"></div>
              </div>
            </div>

            <div class="prob-row">
              <div class="prob-labels">
                <span>Fatigued (Drowsy)</span>
                <span id="fatiguedProbText">0.0%</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill fill-fatigued" id="fatiguedBar" style="width: 0%;"></div>
              </div>
            </div>
          </div>
        </div>

        <!-- 16-Frame Temporal Buffer Card -->
        <div class="glass-card">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="font-size:0.85rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; color:var(--text-muted);">
              Temporal Window (T=16)
            </span>
            <span id="bufferStatusText" style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#93c5fd;">0 / 16 Frames</span>
          </div>

          <div class="buffer-grid" id="bufferGrid">
            <!-- 16 indicator cells -->
          </div>
        </div>

        <!-- Model Specs Card -->
        <div class="glass-card">
          <span style="font-size:0.85rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; color:var(--text-muted);">
            Architecture & Benchmark Stats
          </span>

          <div class="specs-grid">
            <div class="spec-item">
              <div class="spec-label">Spatial Backbone</div>
              <div class="spec-value">MobileNetV2 (1280-D)</div>
            </div>
            <div class="spec-item">
              <div class="spec-label">Temporal Model</div>
              <div class="spec-value">Stacked LSTM (h=256)</div>
            </div>
            <div class="spec-item">
              <div class="spec-label">Test Macro-F1</div>
              <div class="spec-value">0.733 (Held-Out)</div>
            </div>
            <div class="spec-item">
              <div class="spec-label">Fatigue Recall</div>
              <div class="spec-value" style="color:#34d399;">84.6% (Safety-Critical)</div>
            </div>
          </div>
        </div>

      </div>

    </div>
  </main>

  <script>
    const sessionId = "session_" + Math.random().toString(36).substring(2, 9);
    let isCameraRunning = false;
    let videoStream = null;
    let streamInterval = null;
    let audioContext = null;
    let lastAlertTime = 0;

    // Elements
    const video = document.getElementById("webcamVideo");
    const overlay = document.getElementById("overlayCanvas");
    const ctx = overlay.getContext("2d");
    const placeholder = document.getElementById("cameraPlaceholder");
    const toggleBtn = document.getElementById("toggleCameraBtn");
    const statusBox = document.getElementById("statusBox");
    const statusLabel = document.getElementById("statusLabel");
    const statusSub = document.getElementById("statusSub");
    const engagedProbText = document.getElementById("engagedProbText");
    const engagedBar = document.getElementById("engagedBar");
    const fatiguedProbText = document.getElementById("fatiguedProbText");
    const fatiguedBar = document.getElementById("fatiguedBar");
    const bufferStatusText = document.getElementById("bufferStatusText");
    const bufferGrid = document.getElementById("bufferGrid");

    // Initialize 16 buffer cells
    for (let i = 0; i < 16; i++) {
      const cell = document.createElement("div");
      cell.className = "buffer-cell";
      cell.id = "bufCell_" + i;
      bufferGrid.appendChild(cell);
    }

    // Audio alarm generator using Web Audio API
    function playFatigueAlarm() {
      const now = Date.now();
      if (now - lastAlertTime < 2500) return; // debounce 2.5s
      lastAlertTime = now;

      if (!document.getElementById("audioAlertToggle").checked) return;

      try {
        if (!audioContext) audioContext = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioContext.createOscillator();
        const gain = audioContext.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(587.33, audioContext.currentTime); // D5
        osc.frequency.exponentialRampToValueAtTime(880, audioContext.currentTime + 0.15); // A5
        gain.gain.setValueAtTime(0.2, audioContext.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.35);
        osc.connect(gain);
        gain.connect(audioContext.destination);
        osc.start();
        osc.stop(audioContext.currentTime + 0.35);
      } catch (e) {
        console.error("Audio error", e);
      }
    }

    async function toggleCamera() {
      if (isCameraRunning) {
        stopCamera();
      } else {
        await startCamera();
      }
    }

    async function startCamera() {
      try {
        videoStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
          audio: false
        });
        video.srcObject = videoStream;
        await video.play();

        isCameraRunning = true;
        placeholder.style.display = "none";
        toggleBtn.innerHTML = `
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>
          Stop Camera
        `;
        toggleBtn.className = "btn-danger";

        overlay.width = video.videoWidth || 640;
        overlay.height = video.videoHeight || 480;

        // Sample frames ~3 fps (every 320ms) into 16-frame sliding window
        streamInterval = setInterval(captureAndSendFrame, 320);
      } catch (err) {
        console.error("Camera access failed:", err);
        alert("Camera access denied or unavailable: " + err.message + "\\n\\nTip: You can also use the 'Video File Analysis' tab to upload pre-recorded clips!");
      }
    }

    function stopCamera() {
      if (streamInterval) clearInterval(streamInterval);
      if (videoStream) {
        videoStream.getTracks().forEach(t => t.stop());
      }
      isCameraRunning = false;
      placeholder.style.display = "flex";
      toggleBtn.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
        Start Camera
      `;
      toggleBtn.className = "btn-primary";
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      resetBuffer();
    }

    async function captureAndSendFrame() {
      if (!isCameraRunning || !video.videoWidth) return;

      const offCanvas = document.createElement("canvas");
      offCanvas.width = 320;
      offCanvas.height = 240;
      const offCtx = offCanvas.getContext("2d");
      offCtx.drawImage(video, 0, 0, 320, 240);
      const b64 = offCanvas.toDataURL("image/jpeg", 0.7);

      try {
        const resp = await fetch("/api/process_frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId, image_base64: b64 })
        });
        const data = await resp.json();
        updateUI(data);
      } catch (e) {
        console.error("Inference frame failed", e);
      }
    }

    function updateUI(data) {
      if (!data) return;

      // Update buffer cells
      const curLen = data.buffer_len || 0;
      bufferStatusText.innerText = `${curLen} / 16 Frames`;
      for (let i = 0; i < 16; i++) {
        const cell = document.getElementById("bufCell_" + i);
        if (cell) {
          if (i < curLen) cell.classList.add("filled");
          else cell.classList.remove("filled");
        }
      }

      // Draw Face Bounding Box
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      if (data.face_box) {
        const [fx, fy, fw, fh] = data.face_box;
        // Adjust for mirrored video display
        const scaleX = overlay.width / 320;
        const scaleY = overlay.height / 240;
        const drawX = (320 - (fx + fw)) * scaleX;
        const drawY = fy * scaleY;
        const drawW = fw * scaleX;
        const drawH = fh * scaleY;

        const isFatigued = data.is_fatigued;
        ctx.strokeStyle = isFatigued ? "#ef4444" : "#10b981";
        ctx.lineWidth = 3;
        ctx.strokeRect(drawX, drawY, drawW, drawH);

        // Label pill on top of box
        ctx.fillStyle = isFatigued ? "rgba(239, 68, 68, 0.85)" : "rgba(16, 185, 129, 0.85)";
        ctx.fillRect(drawX, Math.max(0, drawY - 24), 110, 22);
        ctx.fillStyle = "#ffffff";
        ctx.font = "600 12px Outfit, sans-serif";
        ctx.fillText(data.prediction, drawX + 8, Math.max(16, drawY - 8));
      }

      if (data.status === "buffering") {
        statusBox.className = "status-display-box";
        statusLabel.innerText = "Buffering...";
        statusSub.innerText = `Collecting temporal sequence (${curLen}/16 frames)`;
        return;
      }

      // Prediction Ready
      const pEng = (data.probabilities.Engaged || 0) * 100;
      const pFat = (data.probabilities.Fatigued || 0) * 100;

      engagedProbText.innerText = pEng.toFixed(1) + "%";
      engagedBar.style.width = pEng.toFixed(1) + "%";
      fatiguedProbText.innerText = pFat.toFixed(1) + "%";
      fatiguedBar.style.width = pFat.toFixed(1) + "%";

      if (data.is_fatigued) {
        statusBox.className = "status-display-box fatigued";
        statusLabel.innerText = "FATIGUED";
        statusSub.innerText = "High drowsiness drift detected! Suggesting alert.";
        playFatigueAlarm();
      } else {
        statusBox.className = "status-display-box engaged";
        statusLabel.innerText = "ENGAGED";
        statusSub.innerText = "Normal vigilance and micro-movement patterns.";
      }
    }

    async function resetBuffer() {
      await fetch("/api/reset_session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId })
      });
      bufferStatusText.innerText = "0 / 16 Frames";
      for (let i = 0; i < 16; i++) {
        document.getElementById("bufCell_" + i)?.classList.remove("filled");
      }
      statusBox.className = "status-display-box";
      statusLabel.innerText = "Ready";
      statusSub.innerText = "Buffer reset. Resuming sampling.";
      engagedBar.style.width = "0%";
      fatiguedBar.style.width = "0%";
      engagedProbText.innerText = "0.0%";
      fatiguedProbText.innerText = "0.0%";
    }

    function switchTab(tab) {
      if (tab === 'webcam') {
        document.getElementById('webcamView').style.display = 'block';
        document.getElementById('uploadView').style.display = 'none';
        document.getElementById('tabWebcamBtn').classList.add('active');
        document.getElementById('tabUploadBtn').classList.remove('active');
      } else {
        document.getElementById('webcamView').style.display = 'none';
        document.getElementById('uploadView').style.display = 'block';
        document.getElementById('tabWebcamBtn').classList.remove('active');
        document.getElementById('tabUploadBtn').classList.add('active');
      }
    }

    // Video Upload Handlers
    async function handleFileSelect(evt) {
      const file = evt.target.files[0];
      if (!file) return;

      const progressDiv = document.getElementById("uploadProgress");
      const resultsDiv = document.getElementById("uploadResults");
      const statusText = document.getElementById("uploadStatusText");
      const timelineList = document.getElementById("timelineList");

      progressDiv.style.display = "block";
      resultsDiv.style.display = "none";
      timelineList.innerHTML = "";

      const formData = new FormData();
      formData.append("file", file);

      try {
        statusText.innerText = "Uploading & extracting temporal windows through Morpheus...";
        const resp = await fetch("/api/analyze_video", { method: "POST", body: formData });
        const data = await resp.json();

        if (data.error) {
          alert("Analysis error: " + data.error);
          progressDiv.style.display = "none";
          return;
        }

        progressDiv.style.display = "none";
        resultsDiv.style.display = "block";

        const badge = document.getElementById("overallDecisionBadge");
        badge.innerText = `Overall: ${data.overall_decision} (${data.fatigue_window_percentage}% Fatigue)`;
        badge.style.background = data.overall_decision === 'Fatigued' ? 'rgba(239, 68, 68, 0.2)' : 'rgba(16, 185, 129, 0.2)';
        badge.style.borderColor = data.overall_decision === 'Fatigued' ? '#ef4444' : '#10b981';

        data.timeline.forEach(item => {
          const row = document.createElement("div");
          row.className = "timeline-item";
          const isFat = item.prediction === "Fatigued";
          row.innerHTML = `
            <span><b>T = ${item.timestamp_sec}s</b> (${item.prediction})</span>
            <span style="font-family:'JetBrains Mono',monospace; color:${isFat ? '#f87171' : '#34d399'};">
              ${(item.fatigue_probability * 100).toFixed(1)}% Fatigue Score
            </span>
          `;
          timelineList.appendChild(row);
        });

      } catch (e) {
        console.error("Upload error", e);
        alert("Upload error: " + e.message);
        progressDiv.style.display = "none";
      }
    }
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port)
