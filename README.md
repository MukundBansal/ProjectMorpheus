# Morpheus – Temporal Vision

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat&logo=opencv&logoColor=white)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UTA--RLDD-brightgreen)](https://www.kaggle.com/datasets/rishab260/uta-reallife-drowsiness-dataset)
[![Paper](https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=adobeacrobatreader&logoColor=white)](Morpheus_Paper.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A Multimodal Recurrent-Convolutional Framework for Fatigue & Engagement Estimation in Remote Video Sessions**

[Overview](#-overview) •
[Architecture](#-system-architecture) •
[Key Results](#-experimental-results) •
[Quickstart](#-quickstart) •
[Live Demo](#-live-webcam-demo) •
[Training Protocol](#-training-protocol) •
[Paper](#-research-paper)

</div>

---

## 📖 Overview

A single video frame rarely reveals whether someone is fatigued or engaged. Half-closed eyes could simply reflect a natural blink, a squint, or downward gaze towards notes. **Fatigue is a temporal drift**—characterized by prolonged blink durations, downward head-nodding trajectories, and reduced micro-expressions over multi-second temporal windows.

**Morpheus–Temporal Vision** decouples spatial representation from temporal dynamics:
1. **Spatial Representation**: A lightweight MobileNetV2 backbone extracts 1280-dimensional spatial features from each video frame.
2. **Temporal Modeling**: A 2-layer stacked LSTM aggregates the sequence of feature vectors over a sliding 16-frame window ($T = 16$).
3. **Class-Imbalance Compensation**: Trained using **Focal Loss** ($\gamma = 2.0$) to counteract majority-class dominance and prioritize safety-critical fatigue states.

---

## 🏛 System Architecture

```
                    ┌────────────────────────────────────────────────────────┐
                    │               Input Video Stream / Clip                │
                    │               Shape: (B, T, C, H, W)                   │
                    └──────────────────────────┬─────────────────────────────┘
                                               │ Fold: (B*T, C, H, W)
                                               ▼
                    ┌────────────────────────────────────────────────────────┐
                    │       Spatial Encoder: Pretrained MobileNetV2          │
                    │         Global Average Pooling -> 1280-D Feats         │
                    └──────────────────────────┬─────────────────────────────┘
                                               │ Unfold: (B, T, 1280)
                                               ▼
                    ┌────────────────────────────────────────────────────────┐
                    │      Temporal Aggregator: 2-Layer Stacked LSTM         │
                    │     Hidden size: h = 256, Dropout = 0.3, BatchFirst     │
                    └──────────────────────────┬─────────────────────────────┘
                                               │ Final Hidden State h_T (B, 256)
                                               ▼
                    ┌────────────────────────────────────────────────────────┐
                    │        Classification Head: Linear + Softmax           │
                    │             -> Engaged (0) / Fatigued (1)              │
                    └────────────────────────────────────────────────────────┘
```

### Tensor Contract & Batch-Folding Trick
Processing high-dimensional spatiotemporal video batches $(B, T, C, H, W)$ can rapidly exhaust GPU memory. Morpheus folds the temporal dimension into the batch dimension prior to the 2D CNN pass:
$$\mathbf{x} \in \mathbb{R}^{B \times T \times C \times H \times W} \longrightarrow \mathbf{x}' \in \mathbb{R}^{(B \cdot T) \times C \times H \times W}$$
This allows cuDNN to batch standard 2D convolutions efficiently without Python-level loops over time. After spatial pooling, features are unfolded back to $(B, T, 1280)$ for sequential LSTM ingestion.

---

## 📊 Experimental Results

Morpheus was trained and rigorously evaluated on the **UTA Real-Life Drowsiness Dataset (UTA-RLDD)** across 21 participants from Folds 1–4. To eliminate subject identity leakage, we partitioned the data by participant: **12 train / 5 validation / 4 held-out test participants** (subjects 12, 13, 32, and 44).

### Held-Out Test Set Performance

| Metric | Measured Result | Baseline (Majority Class) | Practical Implication |
|---|---|---|---|
| **Clip-Level Accuracy** | **73.9%** (452 / 612) | 52.1% | +21.8% gain over naive baseline |
| **Clip-Level Macro F1** | **0.733** | 0.343 | Balanced representation |
| **Video-Level Accuracy** | **75.0%** (6 / 8 videos) | 50.0% | Temporal majority voting |
| **Fatigue Class Recall** | **84.6%** (270 / 319) | 100% (trivial) | **Safety-Critical**: Catches ~85% of drowsy events |
| **Fatigue Class Precision** | **70.9%** (270 / 381) | 52.1% | Low false-alarm rate |
| **Engaged Class Precision** | **78.8%** (182 / 231) | 0.0% | High precision when declaring alert |

### Training Dynamics & Confusion Matrix

<div align="center">
  <img src="runs/exp1/fig_loss_curves.png" width="48%" alt="Training & Validation Loss Curves" />
  <img src="runs/exp1/fig_confusion.png" width="45%" alt="Confusion Matrix" />
</div>

> **Safety-Critical Design Choice**: In driver safety and high-stakes monitoring, failing to flag a drowsy subject (false negative) is catastrophic, whereas a false alarm (false positive) is a mild inconvenience. The Focal Loss weighting achieves an **84.6% recall** on the fatigued class.

---

## 🚀 Quickstart

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/MukundBansal/ProjectMorpheus.git
cd ProjectMorpheus
pip install -r requirements.txt
```

### 2. Verify Pipeline Integrity
Run the NumPy vs. PyTorch loss unit tests and a 5-epoch synthetic smoke test:
```bash
python tests/test_loss.py
python train.py --synthetic --epochs 5
```

---

## 🎥 Live Webcam & Web Demos

Morpheus provides two ways to run live inference using the pretrained model:

### Option 1: Interactive Browser Web App (Recommended)
Launch the FastAPI-powered web application:
```bash
python web_demo.py
```
Then open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser. Features include:
- **Real-Time Webcam Feed**: Ingests webcam stream, tracks face, and computes rolling 16-frame cognitive inference.
- **Audible Alert System**: Synthesizes real-time alert chimes when sustained fatigue is detected.
- **Video File Analysis**: Drag-and-drop `.mp4` or `.mov` files to compute temporal drift timelines and overall session scores.

### Option 2: Native OpenCV Desktop Window
Run the native desktop window directly in your terminal:
```bash
# Run real-time webcam demo
python infer_webcam.py

# Or run against an existing video file
python infer_webcam.py --video path/to/sample.mov
```

*Controls*: Press **`q`** or **`ESC`** in the display window to exit.

---

## 🛠 Dataset & Training Protocol

### 1. Data Preparation (UTA-RLDD)
The preprocessing pipeline splits raw multi-minute MP4/MOV videos into face-cropped, temporally consistent 16-frame windows:
```bash
python prepare_data.py --root ~/uta_rldd --out data --window-sec 10 --max-windows 12
```
Check `data/preview.jpg` to verify bounding box quality before launching training.

### 2. Three-Stage Training Protocol
To prevent training instability and avoid corrupting ImageNet features with random LSTM gradients:
1. **Stage 1 (Single-Batch Overfit)**: Confirms gradient flow by memorizing a single batch to near-zero loss.
   ```bash
   python train.py --data data --overfit-one-batch
   ```
2. **Stage 2 (Warmup & Fine-Tuning)**:
   - *Warmup (Epochs 1–5)*: Freeze the MobileNetV2 backbone and train only the LSTM and classifier head.
   - *Fine-Tuning (Epochs 6+)*: Unfreeze top backbone blocks at a reduced learning rate ($\times 0.1$).
   ```bash
   python train.py --data data --epochs 25 --batch-size 8 --frames 16 --size 112 --out runs/exp1
   ```
3. **Stage 3 (Model Selection & Subject Evaluation)**: Model checkpoints are selected strictly on **validation macro-F1** with early stopping, evaluated on held-out participant IDs.

### 3. Google Colab Notebooks
Full end-to-end training and evaluation can be run in the cloud with free T4 GPU access via [`Morpheus_Colab_Training.ipynb`](Morpheus_Colab_Training.ipynb).

---

## 📁 Repository Structure

```
ProjectMorpheus/
├── morpheus/                     # Core Python package
│   ├── __init__.py
│   ├── dataset.py                # Spatiotemporal clip dataset loader & augmentations
│   ├── loss.py                   # Custom Focal Loss (NumPy + PyTorch Autograd)
│   ├── model.py                  # MorpheusLRCN & MorpheusNet architectures
│   └── plots.py                  # Paper-quality loss curves & confusion matrix plots
├── runs/
│   └── exp1/
│       ├── morpheus_best.pt      # Pretrained model checkpoint (17.5 MB)
│       ├── fig_loss_curves.png   # Measured training vs. validation loss curve
│       ├── fig_confusion.png     # Confusion matrix on held-out test subjects
│       ├── metrics.json          # Complete JSON test metrics
│       └── history.json          # Epoch-by-epoch training logs
├── tests/
│   └── test_loss.py              # NumPy vs. PyTorch gradient verification tests
├── Morpheus_Colab_Training.ipynb # Standalone Google Colab training notebook
├── Morpheus_Paper.pdf            # Research paper PDF
├── PAPER_RESULTS.md              # Formatted LaTeX snippet and figures for paper update
├── infer_webcam.py               # Real-time webcam & video inference HUD
├── prepare_data.py               # UTA-RLDD automated face detection & windowing
├── train.py                      # Multi-stage training script
├── requirements.txt              # Environment dependencies
└── .gitignore                    # Optimized gitignore
```

---

## 🔬 Mathematical Formulations

### Focal Loss
Standard Cross-Entropy is overwhelmed by the high frequency of alert frames. We optimize with Focal Loss:
$$\mathcal{L}_{\text{focal}} = -\alpha_c (1 - p_c)^\gamma \log(p_c)$$
Where:
- $p_c \in [0, 1]$ is the model's estimated probability for the ground-truth class $c$.
- $\gamma = 2.0$ dynamically suppresses loss contributions from easily classified alert frames.
- $\alpha_c$ balances class frequencies.

---

## 📄 Research Paper & Citation

If you find this work or implementation helpful in your research, please cite:

```bibtex
@article{bansal2026morpheus,
  title={Morpheus--Temporal Vision: A Multimodal Recurrent-Convolutional Framework for Fatigue and Engagement Estimation in Remote Video Sessions},
  author={Bansal, Mukund},
  journal={Department of Computer Science and Engineering, Chitkara University},
  year={2026}
}
```

**Author**: Mukund Bansal  
**Institution**: Chitkara University Institute of Engineering & Technology  
**Contact**: [mukund8605.beaift24@chitkara.edu.in](mailto:mukund8605.beaift24@chitkara.edu.in)
