"""Live webcam / video demo using a trained Morpheus checkpoint.

    python infer_webcam.py --ckpt runs/exp1/morpheus_best.pt         # live webcam
    python infer_webcam.py --ckpt runs/exp1/morpheus_best.pt --video test.mov

Keeps a sliding window of the last T frames (sampled every --stride frames) and
smooths predictions over recent windows. Press 'q' or 'ESC' to quit.
"""
import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from morpheus.dataset import MEAN, STD
from morpheus.model import load_checkpoint

CASCADE = None


def get_face_box(frame):
    """Detects primary frontal face -> (x, y, w, h) in original pixels, or None."""
    global CASCADE
    if CASCADE is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        CASCADE = cv2.CascadeClassifier(cascade_path)
    if CASCADE.empty():
        return None
    h, w = frame.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    # pick largest face
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale)


def crop_face(frame, box, size):
    """Square crop with margin matching prepare_data.py, resized to (size, size)."""
    h, w = frame.shape[:2]
    if box is None:
        cx, cy, side = w / 2.0, h / 2.0, min(h, w)
    else:
        fx, fy, fw, fh = box
        cx, cy, side = fx + fw / 2.0, fy + fh / 2.0, max(fw, fh) * 1.8
    side = int(min(side, h, w))
    x0 = int(np.clip(cx - side / 2.0, 0, w - side))
    y0 = int(np.clip(cy - side / 2.0, 0, h - side))
    crop_img = frame[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop_img, (size, size), interpolation=cv2.INTER_AREA)


def draw_hud(frame, label, probs, classes, buf_len, max_len, fps, box=None):
    """Draws a clean semi-transparent HUD overlay on the video frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Draw face box if detected
    is_fatigued = "fatigue" in label.lower() or "drowsy" in label.lower()
    accent_color = (0, 0, 255) if is_fatigued else (0, 220, 0)  # BGR

    if box is not None:
        bx, by, bw, bh = box
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), accent_color, 2)

    # Top HUD banner
    banner_h = 95
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 25, 0.8), -1)
    alpha = 0.65
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Title & FPS
    cv2.putText(frame, f"MORPHEUS VISION | {fps:.1f} FPS", (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    # Status & Label
    status_text = f"Status: {label}"
    cv2.putText(frame, status_text, (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, accent_color, 2, cv2.LINE_AA)

    # Buffer indicator
    buf_str = f"Buffer: {buf_len}/{max_len}"
    cv2.putText(frame, buf_str, (15, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

    # Probability bars on top right
    if probs is not None and len(probs) == len(classes):
        bar_x = max(w - 220, 280)
        for idx, (cname, p) in enumerate(zip(classes, probs)):
            y = 28 + idx * 24
            cv2.putText(frame, f"{cname[:8]}: {p * 100:4.1f}%", (bar_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
            # mini bar
            bw_total = 70
            cv2.rectangle(frame, (bar_x + 130, y - 10), (bar_x + 130 + bw_total, y - 2), (60, 60, 60), -1)
            bar_color = (0, 0, 255) if "fatigue" in cname.lower() or "drowsy" in cname.lower() else (0, 220, 0)
            cv2.rectangle(frame, (bar_x + 130, y - 10), (bar_x + 130 + int(bw_total * p), y - 2), bar_color, -1)

    # Sustained fatigue warning banner at bottom
    if is_fatigued:
        bottom_h = 45
        cv2.rectangle(frame, (0, h - bottom_h), (w, h), (0, 0, 200), -1)
        cv2.putText(frame, "WARNING: FATIGUE / DROWSINESS DETECTED", (int(w / 2 - 200), h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description="Live webcam / video demo using trained Morpheus checkpoint")
    default_ckpt = "runs/exp1/morpheus_best.pt" if Path("runs/exp1/morpheus_best.pt").exists() else "runs/exp1/best.pt"
    p.add_argument("--ckpt", default=default_ckpt, help=f"checkpoint path (default: {default_ckpt})")
    p.add_argument("--video", default=None, help="path to video file (default: webcam 0)")
    p.add_argument("--stride", type=int, default=3, help="sample every Nth frame into sliding window")
    p.add_argument("--no-face-crop", action="store_true", help="disable face cropping")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint from: {a.ckpt} on {device}...")
    model, meta = load_checkpoint(a.ckpt, device=device)
    classes = meta["classes"]
    T = meta["frames"]
    S = meta["size"]
    print(f"Model ready: {type(model).__name__} | Classes: {classes} | Frames: {T} | Crop: {S}x{S}")

    source = a.video if a.video else 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Error: Could not open video source '{source}'")

    buf = deque(maxlen=T)
    recent = deque(maxlen=5)
    i = 0
    label = "Warming up..."
    probs = None
    last_box = None
    t_prev = time.time()
    fps = 0.0

    print("Running inference. Press 'q' or 'ESC' in the video window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("End of stream or failed to read frame.")
            break

        t_now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-4, t_now - t_prev))
        t_prev = t_now

        # Face detection every few frames or on stride
        if i % a.stride == 0:
            box = get_face_box(frame) if not a.no_face_crop else None
            if box is not None:
                last_box = box

            cropped = crop_face(frame, last_box, S)
            rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            norm = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
            buf.append(norm)

        i += 1

        if len(buf) == T and i % a.stride == 0:
            # (1, T, C, H, W)
            x_arr = np.stack(buf).transpose(0, 3, 1, 2)
            x = torch.from_numpy(x_arr).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                p_current = torch.softmax(logits, dim=1)[0].cpu().numpy()
                recent.append(p_current)

            probs = np.mean(recent, axis=0)
            k = int(probs.argmax())
            label = f"{classes[k]} ({probs[k]:.0%})"

        draw_hud(frame, label, probs, classes, len(buf), T, fps, last_box)
        cv2.imshow("Morpheus - Temporal Vision Demo", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

