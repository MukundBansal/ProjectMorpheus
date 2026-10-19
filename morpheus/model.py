"""Morpheus-Temporal Vision model: MobileNetV2 (per-frame CNN) + stacked LSTM (temporal).

Input  : (B, T, C, H, W) clip of webcam frames
Output : (B, num_classes) logits
"""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class MorpheusNet(nn.Module):
    def __init__(self, num_classes=3, hidden=256, lstm_layers=2, dropout=0.3,
                 pretrained=True, freeze_backbone=True, pool="last"):
        super().__init__()
        assert pool in ("last", "mean")
        self.pool_mode = pool  # "last" = final hidden state h_T, as in the paper (Eq. 2)
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features          # -> (N, 1280, h, w)
        self.pool = nn.AdaptiveAvgPool2d(1)        # -> (N, 1280, 1, 1)
        self.feat_dim = 1280

        self.proj = nn.Sequential(
            nn.Linear(self.feat_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(
            input_size=hidden, hidden_size=hidden, num_layers=lstm_layers,
            batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        self.set_backbone_trainable(not freeze_backbone)

    def set_backbone_trainable(self, trainable: bool):
        for p in self.features.parameters():
            p.requires_grad = trainable

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)              # fold time into batch for the CNN
        f = self.pool(self.features(x)).flatten(1)  # (B*T, 1280)
        f = self.proj(f).reshape(b, t, -1)          # (B, T, hidden)
        out, _ = self.lstm(f)                       # (B, T, hidden)
        # Paper: the final hidden state h_T feeds the linear head. "mean" is an ablation option.
        feat = out[:, -1] if self.pool_mode == "last" else out.mean(dim=1)
        return self.head(feat)


class MorpheusLRCN(nn.Module):
    """Direct implementation of paper Eq. (1)-(2):
    MobileNetV2 backbone -> 1280-D features -> Stacked LSTM(1280, hidden) -> Linear head.
    This matches the architecture trained in the Colab notebook.
    """
    def __init__(self, num_classes=2, hidden=256, lstm_layers=2, dropout=0.3,
                 pretrained=True, freeze_backbone=False):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.backbone = backbone.features          # (N, 1280, h, w)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.lstm = nn.LSTM(1280, hidden, num_layers=lstm_layers, batch_first=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x):
        b, t, c, h, w = x.shape
        f = self.pool(self.backbone(x.reshape(b * t, c, h, w))).flatten(1)   # (B*T, 1280)
        _, (h, _) = self.lstm(f.view(b, t, -1))
        return self.fc(self.drop(h[-1]))


def load_checkpoint(ckpt_path, device="cpu"):
    """Loads either MorpheusLRCN (Colab training) or MorpheusNet checkpoint.
    Returns: (model, meta_dict)
    """
    ck = torch.load(ckpt_path, map_location=device)
    state = ck.get("model", ck)
    cfg = ck.get("config", {})

    classes = ck.get("classes") or cfg.get("CLASS_NAMES", ["Engaged", "Fatigued"])
    T = ck.get("frames") or cfg.get("T", 16)
    size = ck.get("size") or cfg.get("CROP", 112)
    hidden = ck.get("hidden") or cfg.get("HIDDEN", 256)
    layers = ck.get("lstm_layers") or cfg.get("LSTM_LAYERS", 2)
    dropout = ck.get("dropout") or cfg.get("DROPOUT", 0.3)
    pool = ck.get("pool") or cfg.get("POOL", "last")

    # Detect architecture based on key names
    if any(k.startswith("backbone.") for k in state.keys()) or any(k.startswith("fc.") for k in state.keys()):
        model = MorpheusLRCN(num_classes=len(classes), hidden=hidden, lstm_layers=layers,
                             dropout=dropout, pretrained=False)
    else:
        model = MorpheusNet(num_classes=len(classes), hidden=hidden, lstm_layers=layers,
                            dropout=dropout, pretrained=False, pool=pool)

    model.load_state_dict(state)
    model.to(device)
    model.eval()
    meta = {
        "classes": classes,
        "frames": T,
        "size": size,
        "hidden": hidden,
        "epoch": ck.get("epoch"),
        "val_macro_f1": ck.get("val_macro_f1"),
    }
    return model, meta


if __name__ == "__main__":
    m = MorpheusNet(pretrained=False)
    y = m(torch.randn(2, 8, 3, 112, 112))
    print("MorpheusNet:", y.shape, sum(p.numel() for p in m.parameters() if p.requires_grad), "params")

    l = MorpheusLRCN(pretrained=False)
    yl = l(torch.randn(2, 8, 3, 112, 112))
    print("MorpheusLRCN:", yl.shape, sum(p.numel() for p in l.parameters() if p.requires_grad), "params")

