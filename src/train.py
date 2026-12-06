"""Training loops for all four modules. Run: python -m src.train"""
import os
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score)

from src.models import RGBCNN, PointNetSeg, APUClassifier, TurnaroundGRU
from src.data import (generate_rgb_dataset, generate_lidar_dataset,
                      generate_thermal_dataset, generate_turnaround_dataset)


# -----------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------
def _loader(*arrays, batch_size=32, shuffle=True):
    tensors = []
    for a in arrays:
        t = torch.as_tensor(a)
        # Ensure we do not pass a dimensionless 0-D scalar tensor to TensorDataset
        if t.ndim == 0:
            t = t.unsqueeze(0)
        tensors.append(t)
    ds = TensorDataset(*tensors)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def _iou(pred_box, true_box):
    """IoU between two normalized xyxy boxes."""
    x1 = max(pred_box[0], true_box[0]); y1 = max(pred_box[1], true_box[1])
    x2 = min(pred_box[2], true_box[2]); y2 = min(pred_box[3], true_box[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, pred_box[2] - pred_box[0]) * max(0.0, pred_box[3] - pred_box[1])
    a2 = max(0.0, true_box[2] - true_box[0]) * max(0.0, true_box[3] - true_box[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


# -----------------------------------------------------------------------
# Module 1a  -  RGB detector
# -----------------------------------------------------------------------
def train_rgb(cfg):
    print("\n=== Training RGB detector ===")
    p = cfg["rgb"]; s = cfg["synthetic"]
    Xtr, ytr, btr = generate_rgb_dataset(s["n_rgb_train"], p["img_size"],
                                          p["num_classes"], seed=cfg["seed"])
    Xva, yva, bva = generate_rgb_dataset(s["n_rgb_val"], p["img_size"],
                                          p["num_classes"], seed=cfg["seed"]+1)
    # NHWC uint8 -> NCHW float
    to_t = lambda x: torch.as_tensor(x).permute(0, 3, 1, 2).float() / 255.0
    Xtr_t, Xva_t = to_t(Xtr), to_t(Xva)
    ytr_t = torch.as_tensor(ytr).float(); btr_t = torch.as_tensor(btr).float()
    yva_t = torch.as_tensor(yva).float(); bva_t = torch.as_tensor(bva).float()

    dl_tr = _loader(Xtr_t, ytr_t, btr_t, batch_size=p["batch_size"])
    dl_va = _loader(Xva_t, yva_t, bva_t, batch_size=p["batch_size"], shuffle=False)

    model = RGBCNN(p["num_classes"], pretrained=True).to(cfg["device"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    bce = nn.BCEWithLogitsLoss()
    l1  = nn.SmoothL1Loss(reduction="none")

    for ep in range(p["epochs"]):
        model.train(); tot = 0.0
        for x, y, b in dl_tr:
            x, y, b = x.to(cfg["device"]), y.to(cfg["device"]), b.to(cfg["device"])
            cls, box = model(x)
            loss_cls = bce(cls, y)
            mask = y.unsqueeze(-1)                      # only bbox-present classes
            loss_box = (l1(box, b) * mask).sum() / (mask.sum() + 1e-6)
            loss = loss_cls + 2.0 * loss_box
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  epoch {ep+1}/{p['epochs']}  loss={tot/len(dl_tr):.4f}")

    # eval
    model.eval()
    ious, correct, n = [], 0, 0
    with torch.no_grad():
        for x, y, b in dl_va:
            x, y, b = x.to(cfg["device"]), y.to(cfg["device"]), b.to(cfg["device"])
            cls, box = model(x)
            pred = (torch.sigmoid(cls) > 0.5).float()
            correct += (pred == y).sum().item(); n += y.numel()
            for i in range(x.size(0)):
                for c in range(p["num_classes"]):
                    if y[i, c] > 0.5:
                        ious.append(_iou(box[i, c].tolist(), b[i, c].tolist()))
    print(f"  val presence accuracy = {correct/n:.4f}")
    print(f"  val mean IoU (present) = {np.mean(ious):.4f}")
    os.makedirs(cfg["paths encampments"] if "paths encampments" in cfg else cfg["paths"]["checkpoint_dir"], exist_ok=True)
    torch.save(model.state_dict(),
               os.path.join(cfg["paths"]["checkpoint_dir"], "rgb_cnn.pt"))
    return {"acc": correct/n, "mean_iou": float(np.mean(ious))}


# -----------------------------------------------------------------------
# Module 1b  -  LiDAR segmentation
# -----------------------------------------------------------------------
def train_lidar(cfg):
    print("\n=== Training LiDAR segmenter ===")
    p = cfg["lidar"]; s = cfg["synthetic"]
    Xtr, ytr = generate_lidar_dataset(s["n_lidar_train"], p["n_points"],
                                       p["num_classes"], seed=cfg["seed"])
    Xva, yva = generate_lidar_dataset(s["n_lidar_val"], p["n_points"],
                                       p["num_classes"], seed=cfg["seed"]+1)
    dl_tr = _loader(Xtr, ytr, batch_size=p["batch_size"])
    dl_va = _loader(Xva, yva, batch_size=p["batch_size"], shuffle=False)

    model = PointNetSeg(p["in_channels"], p["num_classes"]).to(cfg["device"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    ce  = nn.CrossEntropyLoss(ignore_index=-1)

    for ep in range(p["epochs"]):
        model.train(); tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(cfg["device"]), y.to(cfg["device"])
            logits = model(x)                               # (B, N, C)
            loss = ce(logits.reshape(-1, p["num_classes"]),
                      y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  epoch {ep+1}/{p['epochs']}  loss={tot/len(dl_tr):.4f}")

    # mIoU
    model.eval()
    ious = {c: [] for c in range(p["num_classes"])}
    with torch.no_grad():
        for x, y in dl_va:
            x, y = x.to(cfg["device"]), y.to(cfg["device"])
            pred = model(x).argmax(-1)
            for c in range(p["num_classes"]):
                tp = ((pred == c) & (y == c)).sum().item()
                fp = ((pred == c) & (y != c)).sum().item()
                fn = ((pred != c) & (y == c)).sum().item()
                if tp + fp + fn > 0:
                    ious[c].append(tp / (tp + fp + fn + 1e-6))
    per_class = {c: float(np.mean(v)) if v else 0.0 for c, v in ious.items()}
    miou = float(np.mean(list(per_class.values())))
    print(f"  mIoU = {miou:.4f} | per-class = {per_class}")
    torch.save(model.state_dict(),
               os.path.join(cfg["paths"]["checkpoint_dir"], "lidar_seg.pt"))
    return {"miou": miou, "per_class": per_class}


# -----------------------------------------------------------------------
# Module 2  -  APU classifier
# -----------------------------------------------------------------------
def train_apu(cfg):
    print("\n=== Training APU classifier ===")
    p = cfg["apu"]; s = cfg["synthetic"]
    Xtr, ytr = generate_thermal_dataset(s["n_thermal_train"], p["img_size"], seed=cfg["seed"])
    Xva, yva = generate_thermal_dataset(s["n_thermal_val"], p["img_size"], seed=cfg["seed"]+1)
    # NHWC uint8 -> NCHW float 3-channel
    to_t = lambda x: torch.as_tensor(x).float().unsqueeze(1).repeat(1,3,1,1) / 255.0
    dl_tr = _loader(to_t(Xtr), ytr, batch_size=p["batch_size"])
    dl_va = _loader(to_t(Xva), yva, batch_size=p["batch_size"], shuffle=False)

    model = APUClassifier(2, pretrained=True).to(cfg["device"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()

    for ep in range(p["epochs"]):
        model.train(); tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(cfg["device"]), y.to(cfg["device"])
            logits = model(x)
            loss = ce(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  epoch {ep+1}/{p['epochs']}  loss={tot/len(dl_tr):.4f}")

    # eval
    model.eval(); y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in dl_va:
            x = x.to(cfg["device"])
            pred = model(x).argmax(-1).cpu().numpy()
            y_pred.extend(pred.tolist()); y_true.extend(y.numpy().tolist())
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="binary")
    print(f"  accuracy = {acc:.4f}  f1 = {f1:.4f}")
    torch.save(model.state_dict(),
               os.path.join(cfg["paths"]["checkpoint_dir"], "apu_clf.pt"))
    return {"acc": acc, "f1": f1}


# -----------------------------------------------------------------------
# Module 3  -  Turnaround GRU
# -----------------------------------------------------------------------
def train_turnaround(cfg):
    print("\n=== Training turnaround GRU ===")
    p = cfg["turnaround"]; s = cfg["synthetic"]
    Xs_tr, Xf_tr, y_tr = generate_turnaround_dataset(
        s["n_turnaround_train"], p["seq_len"], p["n_milestones"], p["n_static"],
        seed=cfg["seed"])
    Xs_va, Xf_va, y_va = generate_turnaround_dataset(
        s["n_turnaround_val"], p["seq_len"], p["n_milestones"], p["n_static"],
        seed=cfg["seed"]+1)
    dl_tr = _loader(Xs_tr, Xf_tr, y_tr, batch_size=p["batch_size"])
    dl_va = _loader(Xs_va, Xf_va, y_va, batch_size=p["batch_size"], shuffle=False)

    model = TurnaroundGRU(p["n_milestones"], p["n_static"], p["hidden"]).to(cfg["device"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    mse = nn.MSELoss(); bce = nn.BCEWithLogitsLoss()

    for ep in range(p["epochs"]):
        model.train(); tot = 0.0
        for xs, xf, y in dl_tr:
            xs, xf, y = xs.to(cfg["device"]), xf.to(cfg["device"]), y.to(cfg["device"])
            y_off, y_logit = model(xs, xf)
            flag = (y > p_delay_threshold(cfg)).float()
            loss = mse(y_off, y) + 0.5 * bce(y_logit, flag)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  epoch {ep+1}/{p['epochs']}  loss={tot/len(dl_tr):.4f}")

    # eval
    model.eval(); preds, trues = [], []
    with torch.no_grad():
        for xs, xf, y in dl_va:
            xs, xf = xs.to(cfg["device"]), xf.to(cfg["device"])
            y_off, _ = model(xs, xf)
            preds.extend(y_off.cpu().numpy().tolist())
            trues.extend(y.numpy().tolist())
    mae  = mean_absolute_error(trues, preds)
    rmse = float(np.sqrt(mean_squared_error(trues, preds)))
    r2   = r2_score(trues, preds)
    print(f"  MAE={mae:.2f} min  RMSE={rmse:.2f} min  R2={r2:.3f}")
    torch.save(model.state_dict(),
               os.path.join(cfg["paths"]["checkpoint_dir"], "turnaround_gru.pt"))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def p_delay_threshold(cfg):
    return cfg["fusion"]["delay_risk_threshold_min"]


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------
def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    os.makedirs(cfg["paths"]["checkpoint_dir"], exist_ok=True)

    results = {}
    results["rgb"]        = train_rgb(cfg)
    results["lidar"]      = train_lidar(cfg)
    results["apu"]        = train_apu(cfg)
    results["turnaround"] = train_turnaround(cfg)

    print("\n=== FINAL RESULTS ===")
    for k, v in results.items():
        print(f"  {k}: {v}")

    with open(os.path.join(cfg["paths"]["checkpoint_dir"], "results.yaml"), "w") as f:
        yaml.safe_dump(results, f)


if __name__ == "__main__":
    main()
