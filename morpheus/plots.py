import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_history(h, path):
    ep = range(1, len(h["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ep, h["train_loss"], label="train")
    ax[0].plot(ep, h["val_loss"], label="val")
    ax[0].set(xlabel="epoch", ylabel="focal loss", title="Loss")
    ax[0].legend()
    ax[1].plot(ep, h["train_acc"], label="train acc")
    ax[1].plot(ep, h["val_acc"], label="val acc")
    ax[1].plot(ep, h["val_f1"], label="val macro-F1")
    ax[1].set(xlabel="epoch", title="Accuracy / F1")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(cm, classes, path):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes, xlabel="predicted", ylabel="true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
