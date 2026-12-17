"""
STEP 4 - Train the Swin Transformer land-cover / disturbance segmenter (macro-corridor tier).

    python 04_train_swin.py                                    # Swin-T + UperNet, pretrained weights
    python 04_train_swin.py --epochs 40 --batch-size 4
    python 04_train_swin.py --init openmmlab/upernet-swin-small
    python 04_train_swin.py --init scratch-tiny --epochs 2     # tiny random model: smoke test only

Model: Swin Transformer encoder (shifted-window attention, W-MSA / SW-MSA) + UperNet decoder, from
Hugging Face `transformers` - the same architecture family MMSegmentation uses, but it installs
with one `pip install` (MMSegmentation/mmcv is notoriously hard to install, especially on Windows).
Pretrained weights are downloaded from the Hugging Face Hub the first time (needs internet).

GPU strongly recommended (Google Colab / Kaggle free GPUs work). On CPU use --init scratch-tiny only.

Outputs: work/models/best/ (model folder), work/models/metrics.json
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config as C
from utils import to_network_input

N = len(C.CLASS_NAMES)


# ----------------------------------------------------------------------------- model
def build_model(init):
    from transformers import SwinConfig, UperNetConfig, UperNetForSemanticSegmentation
    id2label = dict(enumerate(C.CLASS_NAMES))
    label2id = {v: k for k, v in id2label.items()}
    if init == "scratch-tiny":                       # tiny random Swin: for testing the code only
        bb = SwinConfig(embed_dim=24, depths=[1, 1, 2, 1], num_heads=[2, 2, 4, 4], window_size=7,
                        out_features=["stage1", "stage2", "stage3", "stage4"])
        cfg = UperNetConfig(backbone_config=bb, num_labels=N, hidden_size=64, use_auxiliary_head=False,
                            id2label=id2label, label2id=label2id)
        return UperNetForSemanticSegmentation(cfg)
    return UperNetForSemanticSegmentation.from_pretrained(
        init, num_labels=N, id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True, use_auxiliary_head=False)   # new 6-class head


# ----------------------------------------------------------------------------- data
class TileSet(Dataset):
    def __init__(self, split, augment):
        idx = pd.read_csv(C.P["tile_index"])
        self.names = idx[idx.split == split].tile.tolist()
        self.dir, self.augment = C.TILES / split, augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        with rasterio.open(self.dir / f"img_{n}.tif") as s:
            x = s.read([1, 2, 3]).astype("float32") / 10000.0           # R,G,B reflectance
        with rasterio.open(self.dir / f"lbl_{n}.tif") as s:
            y = s.read(1)
        if self.augment:
            x = x * np.random.uniform(0.9, 1.1)                         # brightness jitter
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        x = to_network_input(x)
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y).astype("int64")))


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    cm = np.zeros((N, N), dtype=np.int64)
    for x, y in loader:
        logits = model(pixel_values=x.to(device)).logits
        pred = logits.argmax(1).cpu().numpy()
        y = y.numpy()
        ok = y != C.IGNORE
        cm += np.bincount(y[ok] * N + pred[ok], minlength=N * N).reshape(N, N)
    return cm


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou, prec, rec = tp / (tp + fp + fn), tp / (tp + fp), tp / (tp + fn)
    present = cm.sum(1) > 0
    res = {"mIoU": float(np.nanmean(iou[present])) if present.any() else float("nan"),
           "pixel_accuracy": float(tp.sum() / max(cm.sum(), 1)), "per_class": {}}
    for i, name in enumerate(C.CLASS_NAMES):
        res["per_class"][name] = {k: (None if np.isnan(v[i]) else round(float(v[i]), 4))
                                  for k, v in (("IoU", iou), ("precision", prec), ("recall", rec))}
        res["per_class"][name]["support_px"] = int(cm.sum(1)[i])
    return res


# ----------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=C.DEFAULT_INIT, help="hub id, or 'scratch-tiny'")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no-class-weights", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, "| init:", args.init)
    if device == "cpu" and args.init != "scratch-tiny":
        print("! Training Swin-T on CPU is very slow. Use a GPU (e.g. Colab) for real training.")

    train_ds, val_ds, test_ds = (TileSet("train", True), TileSet("val", False), TileSet("test", False))
    print(f"tiles: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    if len(train_ds) == 0:
        raise SystemExit("No training tiles. Run 03_make_tiles.py (and use a bigger TRAIN_BBOX).")
    mk = lambda ds, sh: DataLoader(ds, batch_size=args.batch_size, shuffle=sh, num_workers=args.workers,
                                   drop_last=False)
    train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

    # class weights: inverse square-root frequency of the TRAIN tiles
    idx = pd.read_csv(C.P["tile_index"])
    counts = idx[idx.split == "train"][[f"px_{k}" for k in C.CLASS_NAMES]].sum().values.astype(float)
    w = np.where(counts > 0, 1 / np.sqrt(np.maximum(counts, 1) / counts.sum()), 0.0)
    w = w / w[w > 0].mean()
    weight = None if args.no_class_weights else torch.tensor(np.clip(w, 0, 5), dtype=torch.float32, device=device)

    model = build_model(args.init).to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    body = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}],
                            weight_decay=0.01)
    total = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (1 - it / max(total, 1)) ** 0.9)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, t0 = -1.0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(pixel_values=x).logits
            loss = F.cross_entropy(logits.float(), y, weight=weight, ignore_index=C.IGNORE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        msg = f"epoch {ep:3d}/{args.epochs}  loss {run / len(train_dl):.4f}"
        if len(val_ds):
            m = metrics_from_cm(evaluate(model, val_dl, device))
            msg += f"  val mIoU {m['mIoU']:.4f}"
            score = m["mIoU"]
        else:
            score = -run
        if score > best:
            best = score
            model.save_pretrained(C.P["best_model"])
        print(msg + f"  ({time.time() - t0:.0f}s)")

    # final evaluation of the best checkpoint
    from transformers import UperNetForSemanticSegmentation
    model = UperNetForSemanticSegmentation.from_pretrained(C.P["best_model"]).to(device)
    out = {"init": args.init, "epochs": args.epochs, "classes": C.CLASS_NAMES,
           "note": "Scores measure agreement with the label raster (WorldCover unless you burned your "
                   "own annotations) on spatially held-out blocks."}
    for name, ds, dl in (("val", val_ds, val_dl), ("test", test_ds, test_dl)):
        if len(ds):
            out[name] = metrics_from_cm(evaluate(model, dl, device))
            print(f"{name}: mIoU {out[name]['mIoU']:.4f}  pixel acc {out[name]['pixel_accuracy']:.4f}")
            for k, v in out[name]["per_class"].items():
                print(f"   {k:13s} IoU {v['IoU']}  P {v['precision']}  R {v['recall']}")
    C.P["metrics"].write_text(json.dumps(out, indent=2))
    print("Saved model to", C.P["best_model"], "and metrics to", C.P["metrics"])
    print("Flowchart check: are mIoU / precision / recall acceptable? If not -> tune and retrain.")


if __name__ == "__main__":
    main()
