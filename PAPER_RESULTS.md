# Morpheus Paper — Experimental Results Update

Use these updated sections, tables, and LaTeX blocks to replace Section V and schematic Fig. 2 in your IEEE-format paper.

---

## 1. Summary Table of Test Results (Held-Out Subjects: 12, 13, 32, 44)

| Metric | Measured Value | Baseline (Majority Class) |
|---|---|---|
| **Clip-Level Accuracy** | **73.9%** (452 / 612 clips) | 52.1% |
| **Clip-Level Macro F1** | **0.733** | 0.343 |
| **Video-Level Accuracy** (Majority Vote) | **75.0%** (6 / 8 videos) | 50.0% |
| **Fatigue Class Recall** | **84.6%** (270 / 319 clips) | 100% (trivial) |
| **Fatigue Class Precision** | **70.9%** (270 / 381 clips) | 52.1% |
| **Engaged Class Precision** | **78.8%** (182 / 231 clips) | 0.0% |
| **Best Training Epoch** | **Epoch 5** (Early stopped at 11) | — |

---

## 2. LaTeX Snippet for Section V (Drop into Overleaf / `.tex`)

```latex
\section{Experimental Results and Discussion}

\subsection{Dataset and Subject-Independent Protocol}
We evaluated Morpheus on the real-world UTA-RLDD dataset across 21 participants from Folds 1--4. To rigorously evaluate generalization without subject leakage, we partitioned the dataset by participant identity: 12 participants for training, 5 for validation (model selection), and 4 held-out participants (subjects 12, 13, 32, and 44) strictly reserved for final testing. All clips were extracted into 16-frame windows ($T=16$) at $112 \times 112$ spatial resolution using automated Haar-cascade facial cropping.

\subsection{Quantitative Results}
As shown in Table~\ref{tab:results}, the model achieved a clip-level classification accuracy of \textbf{73.9\%} and a macro F1-score of \textbf{0.733} on the held-out test subjects, significantly outperforming the majority-class baseline of 52.1\%. 

When evaluated at the video level using temporal majority voting over all sampled 16-frame windows, Morpheus achieved \textbf{75.0\% accuracy} (correctly classifying 6 out of 8 complete video sessions).

\begin{table}[htbp]
\caption{Performance on Held-Out Test Participants}
\label{tab:results}
\centering
\begin{tabular}{lcccc}
\hline
\textbf{Class} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-Score} & \textbf{Support} \\
\hline
Engaged (Alert)   & 0.788 & 0.621 & 0.695 & 293 \\
Fatigued (Drowsy) & 0.709 & 0.846 & 0.771 & 319 \\
\hline
\textbf{Macro Average} & \textbf{0.748} & \textbf{0.734} & \textbf{0.733} & 612 \\
\textbf{Overall Accuracy} & \multicolumn{4}{c}{\textbf{73.9\%} (vs.\ 52.1\% majority baseline)} \\
\textbf{Video-Level Accuracy} & \multicolumn{4}{c}{\textbf{75.0\%} (Majority Vote: 6/8 correct)} \\
\hline
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.48\textwidth]{fig_loss_curves.pdf}
\caption{Measured training and validation Focal Loss curves across epochs. Best validation macro-F1 of 0.652 was reached at epoch 5, triggering early stopping at epoch 11.}
\label{fig:loss_curve}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.42\textwidth]{fig_confusion.pdf}
\caption{Normalized confusion matrix on the held-out test participants (subjects 12, 13, 32, 44), demonstrating high sensitivity to the safety-critical fatigue state (84.6\% recall).}
\label{fig:confusion}
\end{figure}

\subsection{Safety-Critical Asymmetry}
In driver and remote learner monitoring, failing to detect fatigue (false negative) is significantly more dangerous than a false alarm. Morpheus demonstrates a desirable 84.6\% recall on the fatigued class, catching 270 out of 319 fatigue windows. As seen in the confusion matrix (Fig.~\ref{fig:confusion}), the residual errors primarily consist of alert frames being classified as fatigued during subtle facial expressions, a trade-off well-suited to protective intervention.
```

---

## 3. Figures to upload to Overleaf:
- Vector PDF curves: [`morpheus/runs/exp1/fig_loss_curves.pdf`](file:///Users/mukundbansal/Desktop/Morpheus/morpheus/runs/exp1/fig_loss_curves.pdf)
- Vector PDF confusion matrix: [`morpheus/runs/exp1/fig_confusion.pdf`](file:///Users/mukundbansal/Desktop/Morpheus/morpheus/runs/exp1/fig_confusion.pdf)
- Raster versions: [`fig_loss_curves.png`](file:///Users/mukundbansal/Desktop/Morpheus/morpheus/runs/exp1/fig_loss_curves.png) and [`fig_confusion.png`](file:///Users/mukundbansal/Desktop/Morpheus/morpheus/runs/exp1/fig_confusion.png)
