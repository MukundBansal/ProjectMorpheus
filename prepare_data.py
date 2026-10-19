"""Turn raw UTA-RLDD videos into small, face-cropped 16-frame window folders.

Input layout (as shown on the Kaggle mirror / official zips):
    <root>/Fold1_part1/Fold1_part1/01/0.mov   (alert)
                                      5.mov   (low vigilant)
                                      10.MOV  (drowsy)
Any nesting works: every video whose file name is 0 / 5 / 10 is picked up, and the
participant id is built from the folder names (so ids stay unique across parts).

Output (what train.py expects):
    <out>/engaged/<subject>__v0__w03/00.jpg ... 15.jpg
    <out>/fatigued/<subject>__v10__w07/...

alert (0)    -> engaged
drowsy (10)  -> fatigued
low vigilant (5) is skipped unless --include-low (then a third class "lowvigilant").

    python prepare_data.py --root ~/uta_rldd --out data --window-sec 10 --max-windows 12
"""
import argparse
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

CLASS_OF = {0: "engaged", 10: "fatigued", 5: "lowvigilant"}
VIDEO_EXT = {".mov", ".mp4", ".avi", ".mkv"}
CASCADE = None


def find_videos(root, include_low):
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in VIDEO_EXT and p.stem.isdigit():
            lab = int(p.stem)
            if lab in CLASS_OF and (lab != 5 or include_low):
                yield p, lab


def subject_id(p, root):
    parts = []
    for x in p.relative_to(root).parts[:-1]:   # drop the file name
        if not parts or parts[-1] != x:        # collapse Fold1_part1/Fold1_part1
            parts.append(x)
    return "-".join(parts).replace("_", "")    # e.g. Fold1part1-01


def detect_box(frame):
    """Largest frontal face -> (cx, cy, side) in original pixels, or None."""
    global CASCADE
    if CASCADE is None:
        CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    h, w = frame.shape[:2]
    s = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(frame, None, fx=s, fy=s) if s < 1 else frame
    faces = CASCADE.detectMultiScale(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return (x + fw / 2) / s, (y + fh / 2) / s, max(fw, fh) / s * 1.8


def crop(frame, box, size):
    h, w = frame.shape[:2]
    if box is None:                      # fallback: centre square
        cx, cy, side = w / 2, h / 2, min(h, w)
    else:
        cx, cy, side = box
    side = int(min(side, h, w))
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return cv2.resize(frame[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)


def process(job):
    path, lab, subj, out, window, nframes, max_windows, size, face = job
    cls_dir = Path(out) / CLASS_OF[lab]
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_win = int((total / fps) // window)
    if n_win < 1:
        return str(path), 0, 0, 0
    picks = np.unique(np.linspace(0, n_win - 1, min(n_win, max_windows)).astype(int))
    made = faces = 0
    last_box = None
    for k in picks:
        d = cls_dir / f"{subj}__v{lab}__w{k:03d}"
        if d.exists() and len(list(d.glob("*.jpg"))) == nframes:
            made += 1
            continue
        start = k * window
        frames = []
        for j in range(nframes):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((start + (j + 0.5) * window / nframes) * fps))
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        if len(frames) < nframes:
            continue
        box = (detect_box(frames[nframes // 2]) if face else None) or last_box  # one box per window
        faces += box is not None and box is not last_box
        last_box = box
        d.mkdir(parents=True, exist_ok=True)
        for j, fr in enumerate(frames):
            cv2.imwrite(str(d / f"{j:02d}.jpg"), crop(fr, box, size), [cv2.IMWRITE_JPEG_QUALITY, 92])
        made += 1
    cap.release()
    return str(path), made, faces, len(picks)


def contact_sheet(out, n=8, size=160):
    """Middle frame of random windows per class -> out/preview.jpg for a quick visual check."""
    rows = []
    for cls in sorted(d for d in Path(out).iterdir() if d.is_dir()):
        wins = [w for w in cls.iterdir() if w.is_dir()]
        random.Random(0).shuffle(wins)
        tiles = [cv2.imread(str(w / "08.jpg")) for w in wins[:n]]
        tiles = [t for t in tiles if t is not None]
        if tiles:
            tiles += [np.zeros_like(tiles[0])] * (n - len(tiles))
            rows.append(np.hstack(tiles))
    if rows:
        cv2.imwrite(str(Path(out) / "preview.jpg"), np.vstack(rows))
        print("wrote preview.jpg (top row = first class). Open it and check the crops contain faces.")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--root", required=True, help="folder holding the unzipped / downloaded videos")
    a.add_argument("--out", default="data")
    a.add_argument("--window-sec", type=float, default=10.0)
    a.add_argument("--frames", type=int, default=16)
    a.add_argument("--max-windows", type=int, default=12, help="windows per video, evenly spaced")
    a.add_argument("--size", type=int, default=160)
    a.add_argument("--include-low", action="store_true")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--no-face-crop", action="store_true",
                   help="centre-square crop instead of face detection (worse: people are rarely centred)")
    a = a.parse_args()

    face = not a.no_face_crop
    if face and not hasattr(cv2, "CascadeClassifier"):
        raise SystemExit("Your OpenCV (%s) has no CascadeClassifier. Run: pip install 'opencv-python<5' "
                         "or pass --no-face-crop." % cv2.__version__)
    root = Path(a.root).expanduser()
    jobs = [(p, lab, subject_id(p, root), a.out, a.window_sec, a.frames, a.max_windows, a.size, face)
            for p, lab in find_videos(root, a.include_low)]
    if not jobs:
        raise SystemExit(f"No videos named 0/5/10 found under {root}")
    print(f"{len(jobs)} videos, {len({j[2] for j in jobs})} participants")
    with Pool(a.workers) as pool:
        for path, made, faces, planned in pool.imap_unordered(process, jobs):
            print(f"{Path(path).parent.name}/{Path(path).name}: {made}/{planned} windows, face found in {faces}")
    contact_sheet(a.out)


if __name__ == "__main__":
    main()
