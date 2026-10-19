"""Datasets that yield (T, C, H, W) clips and an integer label.

Expected real-data layout (one sub-folder per class, videos inside):

    data/
      alert/       *.mp4 *.avi ...
      drowsy/      ...
      ...

Class names are taken from the sub-folder names (sorted). A folder of already
extracted frames per clip also works (data/<class>/<clip_dir>/*.jpg).

Splits are made per *source file*, not per clip window, so no frames from the
same video appear in both train and validation. If your dataset has subject
IDs, split by subject instead (see --group-regex in train.py).
"""
import os
import re
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_EXT = {".jpg", ".jpeg", ".png"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def scan_samples(root):
    """Return (samples, class_names); samples = [(path, label)]."""
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    samples = []
    for label, cname in enumerate(classes):
        for p in sorted((root / cname).iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXT:
                samples.append((str(p), label))
            elif p.is_dir():
                samples.append((str(p), label))
    return samples, classes


def group_split(samples, val_frac=0.2, seed=42, group_regex=None):
    """Split so that every group (e.g. subject) lands wholly in train or val."""
    def group_of(path):
        name = os.path.basename(path)
        if group_regex:
            m = re.search(group_regex, name)
            if m:
                return m.group(1)
        return name  # fall back to one group per file

    groups = {}
    for s in samples:
        groups.setdefault(group_of(s[0]), []).append(s)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = max(1, int(len(keys) * val_frac))
    val_keys = set(keys[:n_val])
    train = [s for k in keys if k not in val_keys for s in groups[k]]
    val = [s for k in val_keys for s in groups[k]]
    return train, val


def _read_video_frames(path, n_frames, train):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Cannot read frame count: {path}")
    # Uniform temporal sampling; jitter inside each segment during training.
    edges = np.linspace(0, total, n_frames + 1)
    idxs = []
    for i in range(n_frames):
        lo, hi = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
        idxs.append(random.randrange(lo, hi) if train else (lo + hi) // 2)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(i, total - 1))
        ok, fr = cap.read()
        if not ok:
            fr = frames[-1] if frames else np.zeros((224, 224, 3), np.uint8)
        frames.append(fr)
    cap.release()
    return frames


def _read_dir_frames(path, n_frames, train):
    files = sorted(f for f in Path(path).iterdir() if f.suffix.lower() in IMG_EXT)
    edges = np.linspace(0, len(files), n_frames + 1)
    out = []
    for i in range(n_frames):
        lo, hi = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
        j = random.randrange(lo, hi) if train else (lo + hi) // 2
        out.append(cv2.imread(str(files[min(j, len(files) - 1)])))
    return out


class ClipDataset(Dataset):
    def __init__(self, samples, n_frames=16, size=112, train=False):
        self.samples, self.n_frames, self.size, self.train = samples, n_frames, size, train

    def __len__(self):
        return len(self.samples)

    def _prep(self, frames, flip, bright):
        arr = []
        for fr in frames:
            fr = cv2.cvtColor(cv2.resize(fr, (self.size, self.size)), cv2.COLOR_BGR2RGB)
            fr = fr.astype(np.float32) / 255.0
            if flip:
                fr = fr[:, ::-1]
            fr = np.clip(fr * bright, 0, 1)
            arr.append((fr - MEAN) / STD)
        x = np.stack(arr).transpose(0, 3, 1, 2)  # (T, C, H, W)
        return torch.from_numpy(np.ascontiguousarray(x))

    def __getitem__(self, i):
        path, label = self.samples[i]
        reader = _read_dir_frames if os.path.isdir(path) else _read_video_frames
        frames = reader(path, self.n_frames, self.train)
        flip = self.train and random.random() < 0.5   # same flip for the whole clip
        bright = random.uniform(0.75, 1.25) if self.train else 1.0
        return self._prep(frames, flip, bright), label


class SyntheticClipDataset(Dataset):
    """Tiny fake dataset for smoke-testing the pipeline (NOT for real results).

    Class k clips have a flicker/brightness pattern with class-dependent
    frequency, so a working temporal model can learn it.
    """
    def __init__(self, n=96, n_frames=8, size=64, num_classes=3, seed=0):
        rng = np.random.RandomState(seed)
        self.items = []
        for i in range(n):
            k = i % num_classes
            t = np.arange(n_frames)
            base = 0.5 + 0.35 * np.sin(2 * np.pi * (k + 1) * t / n_frames + rng.rand())
            clip = base[:, None, None, None] + 0.1 * rng.randn(n_frames, 3, size, size)
            self.items.append((torch.tensor(clip, dtype=torch.float32), k))
        self.samples = [(None, y) for _, y in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]
