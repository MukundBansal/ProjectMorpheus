"""Train Morpheus-Temporal Vision.

Real data:
    python train.py --data data --epochs 25 --batch-size 8 --frames 16 --size 112

Pipeline smoke test (no dataset needed):
    python train.py --synthetic --epochs 5 --batch-size 8
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from morpheus.dataset import (ClipDataset, SyntheticClipDataset, group_split, scan_samples)
from morpheus.loss import FocalLoss
from morpheus.model import MorpheusNet
from morpheus.plots import plot_confusion, plot_history


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--out", default="runs/exp1")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--warmup-epochs", type=int, default=5,
                   help="epochs with the CNN backbone frozen before fine-tuning it")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--lr-step", type=int, default=8, help="StepLR: decay every N epochs")
    p.add_argument("--lr-decay", type=float, default=0.5)
    p.add_argument("--pool", choices=["last", "mean"], default="last",
                   help="last = final hidden state h_T (paper); mean = ablation")
    p.add_argument("--overfit-one-batch", action="store_true",
                   help="Stage 1 of the protocol: overfit a single batch to validate gradient flow")
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--test-frac", type=float, default=0.2,
                   help="fraction of PARTICIPANTS held out as a final test set (0 = none)")
    p.add_argument("--group-regex", default=r"^(.+?)__v",
                   help="regex with one group extracting the participant id from a sample name "
                        "(default matches prepare_data.py output)")
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, ys, ps = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                logits = model(x)
                loss = criterion(logits.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            tot_loss += loss.item() * len(y)
            ys += y.tolist()
            ps += logits.argmax(1).tolist()
    n = len(ys)
    acc = float(np.mean(np.array(ys) == np.array(ps)))
    return tot_loss / n, acc, f1_score(ys, ps, average="macro"), ys, ps


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device}")

    te = []
    if a.synthetic:
        full = SyntheticClipDataset(n=96, n_frames=min(a.frames, 8), size=64)
        classes = [f"class{i}" for i in range(3)]
        idx = np.random.RandomState(0).permutation(len(full))
        tr_set = torch.utils.data.Subset(full, idx[:72])
        va_set = torch.utils.data.Subset(full, idx[72:])
        train_labels = [full.items[i][1] for i in idx[:72]]
    else:
        samples, classes = scan_samples(a.data)
        if not samples:
            raise SystemExit(f"No videos found under {a.data}/<class>/")
        pool = samples
        if a.test_frac > 0:   # whole participants are held out; never used for training or model selection
            pool, te = group_split(samples, a.test_frac, a.seed + 1, a.group_regex)
        tr, va = group_split(pool, a.val_frac, a.seed, a.group_regex)
        print("classes:", classes, "| train:", len(tr), "val:", len(va), "test:", len(te))
        tr_set = ClipDataset(tr, a.frames, a.size, train=True)
        va_set = ClipDataset(va, a.frames, a.size, train=False)
        train_labels = [y for _, y in tr]

    counts = Counter(train_labels)
    n_cls = len(classes)
    cnt = np.array([counts.get(i, 1) for i in range(n_cls)], dtype=np.float32)
    print("train class counts:", dict(zip(classes, cnt.astype(int))))

    # Class imbalance: focal loss with inverse-frequency alpha, plus a mild
    # sampler. (Using both at full strength double-counts, so alpha is sqrt-scaled.)
    alpha = (1.0 / np.sqrt(cnt)); alpha = alpha / alpha.sum() * n_cls
    sample_w = [1.0 / np.sqrt(cnt[y]) for y in train_labels]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    kw = dict(batch_size=a.batch_size, num_workers=0 if a.synthetic else a.workers,
              pin_memory=device.type == "cuda")
    tr_loader = DataLoader(tr_set, sampler=sampler, drop_last=len(tr_set) > a.batch_size, **kw)
    va_loader = DataLoader(va_set, shuffle=False, **kw)

    model = MorpheusNet(n_cls, hidden=a.hidden, pretrained=not (a.no_pretrained or a.synthetic),
                        freeze_backbone=a.warmup_epochs > 0, pool=a.pool).to(device)
    criterion = FocalLoss(gamma=a.gamma, alpha=alpha).to(device)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features")]
    opt = torch.optim.Adam([
        {"params": model.features.parameters(), "lr": a.backbone_lr},
        {"params": head_params, "lr": a.lr},
    ], weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.lr_step, gamma=a.lr_decay)

    if a.overfit_one_batch:
        # Stage 1 (paper, Sec. V): a correct pipeline must drive loss on ONE batch to ~0.
        x, y = next(iter(tr_loader))
        x, y = x.to(device), y.to(device)
        model.eval()  # dropout off so memorisation is possible
        for step in range(1, 151):
            loss = criterion(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 25 == 0 or step == 1:
                print(f"step {step:3d} | loss {loss.item():.5f}")
        print("PASS: gradient flow OK" if loss.item() < 0.05 else
              "FAIL: loss did not collapse - check data/labels/lr before full training")
        return
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "val_f1"]}
    best_f1, bad = -1.0, 0
    for ep in range(1, a.epochs + 1):
        if ep == a.warmup_epochs + 1 and a.warmup_epochs > 0:
            model.set_backbone_trainable(True)
            print("-> unfroze CNN backbone for fine-tuning")
        t0 = time.time()
        tl, ta, _, _, _ = run_epoch(model, tr_loader, criterion, device, opt, scaler)
        vl, va_acc, vf1, ys, ps = run_epoch(model, va_loader, criterion, device)
        sched.step()
        for k, v in zip(hist, [tl, vl, ta, va_acc, vf1]):
            hist[k].append(v)
        print(f"ep {ep:02d} | train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} "
              f"acc {va_acc:.3f} macroF1 {vf1:.3f} | {time.time()-t0:.0f}s")
        if vf1 > best_f1:
            best_f1, bad = vf1, 0
            torch.save({"model": model.state_dict(), "classes": classes, "frames": a.frames,
                        "size": a.size, "hidden": a.hidden, "pool": a.pool}, out / "best.pt")
            best_pred = (ys, ps)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break

    ys, ps = best_pred
    report = classification_report(ys, ps, target_names=classes, digits=3, zero_division=0)
    print("\nBest validation macro-F1: %.3f\n%s" % (best_f1, report))
    (out / "report.txt").write_text(report)
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    plot_history(hist, out / "loss_curve.png")
    plot_confusion(confusion_matrix(ys, ps, labels=range(n_cls)), classes, out / "confusion.png")
    if te:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
        model.eval()
        te_loader = DataLoader(ClipDataset(te, a.frames, a.size, train=False), shuffle=False, **kw)
        probs, yt = [], []
        with torch.no_grad():
            for x, y in te_loader:
                probs.append(torch.softmax(model(x.to(device)).float(), 1).cpu().numpy())
                yt += y.tolist()
        probs, yt = np.concatenate(probs), np.array(yt)
        # Labels are per VIDEO, so also score per video: mean probability over its windows.
        vid = [Path(p).name.rsplit("__w", 1)[0] for p, _ in te]
        uniq = sorted(set(vid))
        vp = np.array([probs[[i for i, v in enumerate(vid) if v == u]].mean(0).argmax() for u in uniq])
        vy = np.array([yt[vid.index(u)] for u in uniq])
        labels = list(range(n_cls))
        txt = ("TEST (held-out participants)\nwindow-level:\n"
               + classification_report(yt, probs.argmax(1), labels=labels, target_names=classes,
                                       digits=3, zero_division=0)
               + f"\nvideo-level (mean prob over windows), {len(uniq)} videos: "
                 f"acc {np.mean(vp == vy):.3f}, macro-F1 {f1_score(vy, vp, average='macro'):.3f}\n")
        print(txt)
        (out / "report_test.txt").write_text(txt)
    print(f"Saved checkpoint, curves and report to {out}/")


if __name__ == "__main__":
    main()
