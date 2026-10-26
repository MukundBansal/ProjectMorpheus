# 🎓 Morpheus – Complete Viva Preparation Guide

> **Project:** Morpheus – Temporal Vision  
> **Author:** Mukund Bansal, Chitkara University  
> **Topic:** Real-time Fatigue & Drowsiness Detection using Deep Learning

---

## 🧠 PART 1 — PROJECT OVERVIEW (Start Here)

### What is your project in one sentence?
> "I built a system that watches a person's face through a webcam and detects — in real time — whether they are alert or fatigued, using a combination of a Convolutional Neural Network and an LSTM to understand not just what their face looks like, but how it's changing over time."

### What problem does it solve?
Driver drowsiness causes roughly 20% of road accidents. Beyond driving, people fall asleep in online classes, remote work, and medical monitoring. A camera-based system that catches fatigue early can save lives and improve safety.

### What makes your approach different from a simple image classifier?
A single image cannot tell you if someone is drowsy. Half-closed eyes could be a normal blink. Fatigue reveals itself as a **pattern over time** — longer blinks, slow head nods, reduced facial movement across several seconds. Your model captures this temporal drift by looking at 16 frames (about 8 seconds) at once.

---

## 🏗️ PART 2 — ARCHITECTURE (Most Important for Viva)

### What model did you train?
An **LRCN — Long-term Recurrent Convolutional Network**.  
It has two stages working in a pipeline:

```
Video frames  →  MobileNetV2 CNN  →  2-Layer LSTM  →  Softmax  →  Engaged / Fatigued
               (spatial features)   (temporal drift)
```

### Stage 1 — MobileNetV2 (the CNN part)
- Takes one frame at a time as input (112×112 pixels, 3 colour channels)
- Passes it through convolutional layers to extract visual features
- Global Average Pooling at the end gives a **1280-dimensional feature vector** for that frame
- This vector answers: *"What does this face look like right now?"*
- Pretrained on **ImageNet** — already knows edges, textures, eyes, noses

### Stage 2 — Stacked LSTM (the memory part)
- Receives a sequence of 16 feature vectors (one per frame)
- Has **2 layers**, hidden size **256**, dropout **0.3**
- Each LSTM cell has **gates** (forget, input, output) to decide what to remember
- The **final hidden state h_T** is what we classify (the model's "summary" of the 8-second window)
- This answers: *"How has this face been changing over the last 8 seconds?"*

### Classification Head
- One Linear layer: 256 → 2 (Engaged or Fatigued)
- Softmax gives probabilities

### Projection Layer (between CNN and LSTM)
- Linear(1280 → 256) → ReLU → Dropout
- Reduces dimensionality before LSTM to save memory and stabilise training

### The Batch-Folding Trick
- Input shape: **(B, T, C, H, W)** — Batch, Time, Channels, Height, Width
- Running CNN 16 times in a Python loop is slow
- Instead: **fold** time into batch → shape becomes **(B×T, C, H, W)**
- Run ONE CNN pass on all 16 frames simultaneously (GPU handles it efficiently)
- **Unfold** back to **(B, T, 1280)** and feed to LSTM
- This makes training ~16× faster with no change in results

---

## 📊 PART 3 — DATASET

### What dataset did you use?
**UTA-RLDD — UTA Real-Life Drowsiness Dataset** (available on Kaggle)

### What's in it?
- ~60 participants recorded on a standard webcam
- Each participant recorded in 3 states:
  - **0.mov** → Alert (Engaged)
  - **5.mov** → Low-vigilant (skipped in your project)
  - **10.mov** → Drowsy (Fatigued)
- Multi-minute recordings per person under natural lighting

### How did you preprocess it?
1. Used OpenCV's **Haar Cascade** face detector to find the face in each frame
2. Cropped a square region around the face (with 30% padding)
3. Resized to **112×112 pixels**
4. Sliced each long video into **non-overlapping 16-frame windows**
5. Windows where a face wasn't detected in most frames were discarded
6. Normalised pixel values using **ImageNet mean and std** (same as MobileNetV2 was trained on)

### How did you split the data?
**By participant, not by clip.** This is called a **subject-independent split**.

| Split | Participants | Purpose |
|---|---|---|
| Training | 12 people | Model learns |
| Validation | 5 people | Pick the best epoch |
| Test (held out) | 4 people (12, 13, 32, 44) | Final evaluation only |

> **Why?** If the same person appears in both training and test, the model might recognise their face rather than actual fatigue. Splitting by person ensures genuine generalisation.

---

## ⚙️ PART 4 — TRAINING

### What loss function did you use and why?
**Focal Loss** — not standard cross-entropy.

**Formula:** `FL = -α_c × (1 - p_c)^γ × log(p_c)`

**Why?** The dataset has more alert clips than drowsy clips. Standard cross-entropy would learn to always predict "alert" (the majority class) and still get ~52% accuracy. Focal Loss fixes this by:
- Multiplying loss by `(1 - p)^γ` — when the model is very confident (p near 1), this factor shrinks to near 0, so easy examples contribute almost nothing to the gradient
- γ = 2.0 is the focusing parameter
- α_c are per-class weights (inverse square root of class frequency)

**Additionally:** Used `WeightedRandomSampler` to mildly oversample the minority (drowsy) class during batch construction.

### Three-Stage Training Protocol

**Stage 1 — Sanity Check (Overfit One Batch)**
- Feed the same single batch 150 times
- A correctly set up pipeline will memorise it (loss → ~0)
- If it doesn't, something is broken (wrong labels, bad data pipeline)
- Run with: `python train.py --data data --overfit-one-batch`

**Stage 2 — Warmup (Epochs 1–5)**
- CNN backbone is **frozen** (no gradient flows through it)
- Only the projection layer, LSTM, and classifier head train
- Why? Random LSTM weights at the start would send chaotic gradients into the pretrained CNN and destroy ImageNet features

**Stage 3 — Fine-Tuning (Epochs 6+)**
- CNN backbone is **unfrozen**
- Backbone learning rate: **1e-4** (10× lower than head's 1e-3)
- Model adapts its visual features to face-specific patterns

### Other Training Details
- **Optimiser:** Adam (weight decay = 1e-5)
- **Scheduler:** StepLR — halves LR every 8 epochs
- **Gradient clipping:** Max norm 1.0 (prevents exploding gradients)
- **Early stopping:** Patience = 7 epochs (if validation F1 doesn't improve for 7 epochs, stop)
- **Model saved when:** Validation **macro-F1** improves (not accuracy — F1 accounts for class imbalance)

### Where was it trained?
Google Colab with a free **T4 GPU**. Full training took under 40 minutes.

---

## 📈 PART 5 — RESULTS

### Test set performance (held-out participants 12, 13, 32, 44)

| Metric | Your Result | Majority-Class Baseline |
|---|---|---|
| Clip Accuracy | **73.9%** (452/612) | 52.1% |
| Macro F1 | **0.733** | 0.343 |
| Video Accuracy | **75.0%** (6/8 videos) | 50.0% |
| Fatigue Recall | **84.6%** (270/319) | 100% trivial |
| Fatigue Precision | **70.9%** | 52.1% |
| Engaged Recall | **62.1%** | 0% |

### Why is Fatigue Recall (84.6%) the most important metric?
> "In safety-critical applications, a **false negative** (missing a drowsy person) is catastrophic — that person might crash. A **false positive** (calling an alert person drowsy) is just a mild inconvenience — they take an unnecessary break. So we deliberately tuned the model to favour recall on the Fatigued class, accepting some false alarms."

### What is video-level accuracy?
For each participant's full recording, we average the softmax probabilities across all 16-frame windows in that video, then take argmax. This gives one prediction per video. We got **6/8 correct = 75%**.

### When was the best model saved?
**Epoch 5** (val macro-F1 = 0.652). Early stopping triggered at Epoch 11.

---

## 📁 PART 6 — WHAT EACH FILE DOES

| File / Folder | What it does |
|---|---|
| `morpheus/model.py` | Defines `MorpheusNet` and `MorpheusLRCN` neural networks. `MorpheusNet` has the projection layer; `MorpheusLRCN` is the direct LRCN. Also has `load_checkpoint()` to load either architecture. |
| `morpheus/dataset.py` | `ClipDataset` loads videos and returns 16-frame clips + label. `scan_samples()` finds all videos. `group_split()` splits by participant ID. `SyntheticClipDataset` is for smoke testing without real data. |
| `morpheus/loss.py` | `FocalLoss` PyTorch module. Also has `focal_loss_numpy()` as a reference implementation used in unit tests. |
| `morpheus/plots.py` | Draws training/validation loss curves and confusion matrix — saved as PNG files to `runs/exp1/`. |
| `train.py` | The main training script. Handles arg parsing, data loading, sampler, three-stage protocol, early stopping, test evaluation, saving checkpoint and plots. |
| `prepare_data.py` | Takes raw UTA-RLDD folder structure, runs Haar cascade face detection, crops and resizes faces, slices into 16-frame windows, saves as JPEG folders. |
| `infer_webcam.py` | Standalone script — opens your webcam (or a video file), runs live inference, shows a HUD with bounding box and fatigue probability in a desktop OpenCV window. |
| `web_demo.py` | **FastAPI backend.** Loads the trained model at startup. Endpoints: `/api/process_frame` (webcam), `/api/analyze_video` (video upload), `/api/reset_session`. Also serves the paper PDF. |
| `frontend/src/components/MorpheusDemo.tsx` | **Main React component.** Manages webcam stream, sends frames to backend, displays predictions, handles video file upload and shows timeline results. |
| `frontend/src/App.tsx` | The app shell — hero section with WebGL particle animation, demo section, architecture section, benchmarks section. |
| `frontend/vite.config.ts` | Vite config — proxies `/api` and `/runs` routes to the FastAPI backend on port 8080. |
| `runs/exp1/morpheus_best.pt` | The saved model checkpoint — PyTorch state dict + config metadata (17.5 MB). |
| `tests/test_loss.py` | Unit tests — checks that the NumPy and PyTorch Focal Loss implementations give identical results. |
| `Morpheus_Colab_Training.ipynb` | Full end-to-end training notebook runnable on Google Colab with a free GPU. |

---

## 🔥 PART 7 — EXPECTED VIVA QUESTIONS & ANSWERS

### Basics

**Q: What is a CNN?**
> A Convolutional Neural Network. It applies learned filters (kernels) across an image to detect edges, textures, shapes, and higher-level features. Deep CNNs stack many such layers. Pooling layers reduce spatial size. At the end we get a compact feature vector representing the image.

**Q: What is an LSTM?**
> Long Short-Term Memory — a type of RNN designed to handle sequences. Regular RNNs struggle with long sequences because gradients vanish. LSTM solves this with three gates:
> - **Forget gate** — what to throw away from memory
> - **Input gate** — what new information to store
> - **Output gate** — what to output from the cell state
> This lets it remember patterns across many time steps.

**Q: What is MobileNetV2?**
> A CNN architecture optimised for efficiency. Uses **inverted residual blocks** with **depthwise separable convolutions** — instead of one big convolution, it does a per-channel convolution then a pointwise convolution, which is much cheaper. Designed for mobile/edge devices. Pretrained on ImageNet (1000 classes, 1.2M images).

**Q: What is transfer learning?**
> Instead of training from random weights, you start with a model already trained on a large dataset (ImageNet). The lower CNN layers already know how to detect edges, textures, and shapes. You keep those and only train the new task-specific layers. Faster training, better results, especially with limited data.

**Q: What is overfitting?**
> When a model memorises the training data instead of learning general patterns. Signs: training accuracy high, validation accuracy much lower. Prevention: dropout, early stopping, data augmentation, more data.

**Q: What is dropout?**
> During training, randomly set a fraction of neurons to zero. The model can't rely on any single neuron, so it learns more robust features. Dropout of 0.3 means 30% of neurons are zeroed each forward pass. Disabled at inference.

**Q: What is precision vs recall?**
> - **Precision** = of all clips I called "Fatigued", how many actually were? (TP / (TP + FP))
> - **Recall** = of all actually Fatigued clips, how many did I catch? (TP / (TP + FN))
> They trade off — you can increase recall by predicting "Fatigued" more often, but then precision drops.

**Q: What is F1 score?**
> Harmonic mean of precision and recall: `F1 = 2 × (P × R) / (P + R)`. **Macro-F1** averages the F1 score across all classes equally (doesn't favour the majority class). Good metric for imbalanced datasets.

**Q: What is a confusion matrix?**
> A table showing:
> - True Positives (correctly predicted Fatigued)
> - True Negatives (correctly predicted Engaged)
> - False Positives (predicted Fatigued but was Engaged — false alarm)
> - False Negatives (predicted Engaged but was Fatigued — missed drowsiness)

**Q: Why not use accuracy as the main metric?**
> With 52% of clips being one class, a dumb model that always predicts that class gets 52% accuracy without learning anything. Macro-F1 accounts for class imbalance.

---

### Architecture-Specific

**Q: Why 16 frames specifically?**
> 16 frames at ~2 FPS covers about 8 seconds, which is enough to observe a blink pattern or head nod. Fewer frames miss the temporal pattern; more frames are expensive and may not add information.

**Q: Why MobileNetV2 and not ResNet or VGG?**
> MobileNetV2 is lightweight (fewer parameters, faster inference) making it suitable for real-time web deployment. A ResNet-50 would be more accurate but slower. For a webcam demo running at 3 FPS, MobileNetV2 is a good tradeoff.

**Q: Why 2-layer LSTM and not 1 or 3?**
> 2 layers gives the model enough capacity to learn hierarchical temporal patterns without overfitting. 1 layer was tried and gave lower F1. 3 layers didn't improve results but increased training time.

**Q: What is the batch-folding trick?**
> Input is (B, T, C, H, W). We reshape to (B×T, C, H, W), run the CNN once on all B×T images simultaneously using GPU parallelism, then reshape back to (B, T, 1280). Without this, we'd need a Python for-loop over T, which is ~16× slower.

**Q: Why use h_T (final hidden state) and not mean over all time steps?**
> h_T is the LSTM's "summary" of the entire sequence. It's designed to remember what's important from all previous steps. Mean pooling treats all time steps equally. We tried both — h_T gave slightly better Macro-F1.

---

### Training-Specific

**Q: Why freeze the backbone first?**
> The pretrained CNN weights represent valuable ImageNet knowledge. If you immediately train everything with random LSTM weights sending chaotic gradients, you destroy those features. Freezing lets the new layers settle first, then you fine-tune the CNN carefully at a lower LR.

**Q: What is learning rate?**
> Controls how much model weights change per gradient update. Too high → training unstable (loss bounces or explodes). Too low → training too slow, may get stuck. Typical LR: 1e-3 for head, 1e-4 for fine-tuning backbone.

**Q: What is gradient clipping?**
> Cap the gradient norm at a maximum value (1.0 here). Prevents gradient explosion — where gradients become huge and make the weights jump to nonsensical values. Common in RNN/LSTM training.

**Q: Why early stopping?**
> Training too long leads to overfitting. When validation F1 stops improving for 7 consecutive epochs (patience), we stop and restore the best checkpoint. Saves time and prevents overfitting.

---

### Web Application

**Q: How does the real-time webcam part work?**
> 1. Browser captures webcam frames using `getUserMedia()`
> 2. Every 320ms, a frame is drawn to a canvas and converted to a JPEG base64 string
> 3. Sent via POST to `/api/process_frame` on the FastAPI backend
> 4. Backend decodes the image, runs Haar cascade face detection, crops the face
> 5. Normalised frame added to a `deque` buffer (max 16 frames)
> 6. Once 16 frames are collected, model inference runs on the (1, 16, 3, 112, 112) tensor
> 7. Probabilities sent back to frontend, which updates the display

**Q: What is FastAPI?**
> A modern Python web framework for building REST APIs. Fast (based on Starlette and uvicorn), automatic documentation, supports async. Used here to expose the PyTorch model as HTTP endpoints.

**Q: What is React/Vite?**
> React is a JavaScript library for building UI components. Vite is the build tool that serves the frontend dev server with hot-module replacement. Vite proxies `/api` calls to the FastAPI backend on port 8080.

**Q: What is the deque buffer?**
> A double-ended queue with `maxlen=16`. As new frames arrive, old ones fall off automatically. This creates a **sliding window** — always the 16 most recent frames. When full, inference runs on each new frame.

**Q: What happens when no face is detected?**
> The code falls back to the last known face bounding box (`last_box`). If no previous box exists either, it does a centre crop of the full frame. So inference always runs, though accuracy may be lower.

---

## 📌 PART 8 — QUICK REVISION NUMBERS (memorise these)

| Fact | Value |
|---|---|
| Window size | **16 frames** |
| Window duration | **~8 seconds** |
| Input resolution | **112 × 112 px** |
| CNN feature size | **1280-D** |
| LSTM hidden size | **256** |
| LSTM layers | **2** |
| Dropout | **0.3** |
| Focal Loss gamma | **2.0** |
| Learning rate (head) | **1e-3** |
| Learning rate (backbone) | **1e-4** |
| Warmup epochs | **5** |
| Early stopping patience | **7** |
| Test accuracy | **73.9%** |
| Macro F1 | **0.733** |
| Fatigue recall | **84.6%** |
| Video accuracy | **75.0%** |
| Training split | **12 / 5 / 4 participants** |
| Test participants | **12, 13, 32, 44** |
| Total test clips | **612** |
| Fatigued clips in test | **319** |
| Engaged clips in test | **293** |
| Best epoch | **5** |
| Early stop at epoch | **11** |
| Backend | **FastAPI + uvicorn (port 8080)** |
| Frontend | **React + Vite (port 5173)** |

---

## 💬 PART 9 — HOW TO HANDLE TOUGH QUESTIONS

**If they ask something you don't know:**
> "I didn't explore that specific aspect, but my approach was to [explain what you did do] because [reason]."

**If they ask why not Transformer instead of LSTM:**
> "Transformers are more powerful for long sequences but require more data and compute. LSTM is simpler to train and still effective for 16-frame windows. A future improvement would be replacing LSTM with a temporal Transformer."

**If they ask about deployment/production:**
> "Currently it runs as a FastAPI server. For production, I'd quantize the model to ONNX or TFLite format, which would reduce model size and allow it to run on mobile devices or edge hardware without a server."

**If they ask why accuracy is only 73.9%:**
> "73.9% is significantly above the 52.1% majority-class baseline — a 22 percentage point improvement. The model was only trained on 21 participants. With more diverse data, accuracy would improve. The important metric for safety is the 84.6% fatigue recall."

**If they ask what you would do differently:**
> "I would add eye-aspect-ratio (EAR) features from a facial landmark detector like MediaPipe as an additional input channel alongside the CNN features. This would give the model explicit blink information which is a strong drowsiness signal."

---

## 🎯 PART 10 — YOUR CORE PITCH (say this confidently)

> "My project — Morpheus — is a real-time fatigue detection system. The key insight is that drowsiness is a temporal pattern, not a spatial one. So I built a two-stage model: a MobileNetV2 CNN that extracts features from each frame, and a stacked LSTM that reads those features across 16 consecutive frames to detect temporal drift patterns like prolonged blinks and head nodding.
>
> I trained it on the UTA-RLDD dataset using a subject-independent evaluation protocol — meaning test participants were never seen during training. The model achieves 73.9% clip accuracy and — most importantly — 84.6% recall on the fatigue class, which means it catches nearly 85% of all drowsy events. This high recall is critical for safety.
>
> The system runs as a live web application: a React frontend with a FastAPI backend that does real-time webcam inference and can also analyse uploaded video files."

---

*Good luck with your viva! 🚀*
