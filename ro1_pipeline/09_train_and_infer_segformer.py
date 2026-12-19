"""
09 - RO2 Micro-Asset tier: SegFormer defect segmentation + physical quantification.

    python 09_train_and_infer_segformer.py --mode gpu --epochs 40 --batch-size 4 --seed 42
    python 09_train_and_infer_segformer.py --mode demo --epochs 40 --batch-size 4 --seed 42

Revisions vs baseline:
  * Replaces heavily weighted CE (which caused systematic positive area bias where MAE == bias)
    with unbiased Cross-Entropy + Multi-Class Soft Dice loss (optimizing IoU directly without
    prior-shift overprediction).
  * Segment-grouped split ensures >= 20 held-out test tiles with zero segment leakage.
  * Selects best checkpoint by validation mIoU_defects; logs seed, loss, and exact CLI command.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import random
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config as C
import ro2_utils as U
from utils import write_geotiff

NC = len(C.UAV_CLASS_NAMES)


def build_model(mode, init=None):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    id2label = dict(enumerate(C.UAV_CLASS_NAMES))
    label2id = {v: k for k, v in id2label.items()}
    if mode == "demo" and init in (None, "scratch-tiny"):
        cfg = SegformerConfig(
            num_channels=3, num_encoder_blocks=4, depths=[2, 2, 2, 2], sr_ratios=[8, 4, 2, 1],
            hidden_sizes=[32, 64, 128, 160], patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
            num_attention_heads=[1, 2, 4, 4], mlp_ratios=[2, 2, 2, 2], decoder_hidden_size=128,
            num_labels=NC, id2label=id2label, label2id=label2id)
        return SegformerForSemanticSegmentation(cfg), "scratch-tiny"
    init = init or "nvidia/segformer-b0-finetuned-ade-512-512"
    return SegformerForSemanticSegmentation.from_pretrained(
        init, num_labels=NC, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True), init


def forward(model, x):
    logits = model(pixel_values=x).logits
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def ce_dice_loss(logits, targets, dice_weight=0.5, smooth=1.0):
    """Unbiased CE + Multi-Class Soft Dice: handles rare defects without systematic area overprediction."""
    ce = F.cross_entropy(logits, targets)
    probs = torch.softmax(logits, dim=1)
    oh = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * oh).sum(dim=dims)
    denom = probs.sum(dim=dims) + oh.sum(dim=dims)
    present = oh.sum(dim=dims) > 0
    dice = (2.0 * inter + smooth) / (denom + smooth)
    dice_loss = 1.0 - dice[present].mean()
    return (1.0 - dice_weight) * ce + dice_weight * dice_loss


def normalise(x):
    return (np.clip(x, 0, 1) - np.array(C.IMAGENET_MEAN, "float32")[:, None, None]) / \
        np.array(C.IMAGENET_STD, "float32")[:, None, None]


def read_image_only(t):
    with rasterio.open(C.UAV_TILES / f"{t}_img.tif") as s:
        x = s.read().astype("float32") / 255.0
    return torch.from_numpy(np.ascontiguousarray(normalise(x)))


class UavTiles(Dataset):
    def __init__(self, tile_ids, augment):
        self.ids, self.augment = list(tile_ids), augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        t = self.ids[i]
        with rasterio.open(C.UAV_TILES / f"{t}_img.tif") as s:
            x = s.read().astype("float32") / 255.0
        with rasterio.open(C.UAV_TILES / f"{t}_mask.tif") as s:
            y = s.read(1)
        if self.augment:
            x = x * np.random.uniform(0.85, 1.15)
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        x = normalise(x)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y).astype("int64"))


def split_by_segment(idx, seed, min_test_tiles=20):
    """Segment-grouped split ensuring at least `min_test_tiles` held-out test tiles when data permit."""
    rng = np.random.default_rng(seed)
    segs = np.array(sorted(idx.segment_id.unique()))
    rng.shuffle(segs)
    counts = idx.groupby("segment_id").size().to_dict()
    n = len(segs)
    if n < 3:
        of = {s: "train" for s in segs}
    else:
        target_test_segs = max(1, round(C.UAV_SPLIT[2] * n))
        test_segs, test_tiles = [], 0
        for s in segs:
            # Stop once both segment share and minimum test tiles are satisfied (leaving room for val+train)
            if (len(test_segs) < target_test_segs or test_tiles < min_test_tiles) and len(test_segs) < n - 2:
                test_segs.append(s)
                test_tiles += counts[s]
            else:
                break
        rem = [s for s in segs if s not in set(test_segs)]
        n_val = max(1, min(len(rem) - 1, round(C.UAV_SPLIT[1] * n)))
        val_segs = rem[:n_val]
        train_segs = rem[n_val:]
        of = {s: "test" for s in test_segs}
        of.update({s: "val" for s in val_segs})
        of.update({s: "train" for s in train_segs})
    out = idx[["tile_id", "segment_id"]].copy()
    out["split"] = out.segment_id.map(of)
    return out


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou, prec, rec = tp / (tp + fp + fn), tp / (tp + fp), tp / (tp + fn)
    present = cm.sum(1) > 0
    res = {"mIoU": float(np.nanmean(iou[present])),
           "mIoU_defects": float(np.nanmean(iou[1:][present[1:]])) if present[1:].any() else None,
           "pixel_accuracy": float(tp.sum() / max(cm.sum(), 1)), "per_class": {}}
    for i, n in enumerate(C.UAV_CLASS_NAMES):
        res["per_class"][n] = {k: (None if np.isnan(v[i]) else round(float(v[i]), 4))
                               for k, v in (("IoU", iou), ("precision", prec), ("recall", rec))}
        res["per_class"][n]["support_px"] = int(cm.sum(1)[i])
    return res


@torch.no_grad()
def confusion(model, loader, device):
    model.eval()
    cm = np.zeros((NC, NC), np.int64)
    for x, y in loader:
        pred = forward(model, x.to(device)).argmax(1).cpu().numpy()
        y = y.numpy()
        cm += np.bincount(y.ravel() * NC + pred.ravel(), minlength=NC * NC).reshape(NC, NC)
    return cm


class MemTracker:
    def __init__(self, device):
        self.device, self.peak = device, 0.0
        try:
            import psutil
            self.proc = psutil.Process()
        except ImportError:
            self.proc = None
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def update(self):
        if self.device == "cuda":
            self.peak = torch.cuda.max_memory_allocated() / 2**20
        elif self.proc is not None:
            self.peak = max(self.peak, self.proc.memory_info().rss / 2**20)

    def value(self):
        self.update()
        return round(self.peak, 1) if self.peak else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["demo", "gpu"], default="gpu" if torch.cuda.is_available() else "demo")
    ap.add_argument("--init", default=None, help="hub id or 'scratch-tiny'")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--loss", choices=["ce_dice", "weighted_ce"], default="ce_dice")
    ap.add_argument("--min-test-tiles", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--no-pipe-mask", action="store_true")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    cmd = " ".join(sys.argv)
    print(f"CMD: python {cmd} | seed={args.seed} | loss={args.loss}")

    if args.batch_size < 2:
        raise SystemExit("--batch-size must be >= 2")
    epochs = args.epochs
    lr = args.lr or (1.5e-3 if args.mode == "demo" else 2.5e-4)
    torch.set_num_threads(args.threads)
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{U.SIM_TAG}]" if U.is_simulated() else "[real data]", "device:", device, "| mode:", args.mode)

    if not C.P["uav_index"].exists():
        raise SystemExit("No UAV tile index. Run 08_make_ro2_synthetic_demo.py first.")
    idx = pd.read_csv(C.P["uav_index"])
    if "has_mask" not in idx:
        idx["has_mask"] = True
    idx["has_mask"] = idx["has_mask"].astype(bool).values & np.array([(C.UAV_TILES / f"{t}_mask.tif").exists() for t in idx.tile_id])
    sp = split_by_segment(idx[idx.has_mask], args.seed, min_test_tiles=args.min_test_tiles)
    if (~idx.has_mask).any():
        sp = pd.concat([sp, idx.loc[~idx.has_mask, ["tile_id", "segment_id"]].assign(split="inference")], ignore_index=True)
    sp.to_csv(C.P["uav_split"], index=False)
    ids = {s: sp[sp.split == s].tile_id.tolist() for s in ("train", "val", "test")}
    print("tiles:", {k: len(v) for k, v in ids.items()},
          "| segments:", {s: sp[sp.split == s].segment_id.nunique() for s in ids})
    mk = lambda t, aug, sh: DataLoader(UavTiles(t, aug), batch_size=args.batch_size, shuffle=sh,
                                       num_workers=args.workers)
    train_dl, val_dl, test_dl = mk(ids["train"], True, True), mk(ids["val"], False, False), mk(ids["test"], False, False)

    model, init_name = build_model(args.mode, args.init)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    mem = MemTracker(device)
    train_time = 0.0

    if not args.skip_train:
        weight = None
        if args.loss == "weighted_ce":
            counts = np.zeros(NC)
            for t in ids["train"]:
                with rasterio.open(C.UAV_TILES / f"{t}_mask.tif") as s:
                    counts += np.bincount(s.read(1).ravel(), minlength=NC)
            w = 1 / np.sqrt(np.maximum(counts, 1) / counts.sum())
            w = np.clip(w / w.mean(), 0.1, 10)
            print("class weights (legacy weighted_ce):", dict(zip(C.UAV_CLASS_NAMES, w.round(2))))
            weight = torch.tensor(w, dtype=torch.float32, device=device)
        else:
            print("loss: unbiased CE (0.5) + Multi-Class Soft Dice (0.5)")

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total = epochs * len(train_dl)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (1 - it / max(total, 1)) ** 0.9)
        use_amp = device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, t0 = -1.0, time.time()
        for ep in range(1, epochs + 1):
            model.train(); run = 0.0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                    logits = forward(model, x)
                if args.loss == "ce_dice":
                    loss = ce_dice_loss(logits.float(), y, dice_weight=0.5)
                else:
                    loss = F.cross_entropy(logits.float(), y, weight=weight)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                run += loss.item(); mem.update()
            msg = f"epoch {ep:3d}/{epochs} loss {run / len(train_dl):.4f}"
            score = -run
            if len(val_dl.dataset):
                m = metrics_from_cm(confusion(model, val_dl, device))
                score = m["mIoU_defects"] if m["mIoU_defects"] is not None else m["mIoU"]
                msg += f"  val mIoU {m['mIoU']:.4f}  val mIoU(def) {score:.4f}"
            if score > best:
                best = score; model.save_pretrained(C.P["uav_model"])
            if ep % 5 == 0 or ep == 1 or ep == epochs:
                print(msg)
        train_time = time.time() - t0

    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(C.P["uav_model"]).to(device).eval()

    out = {"simulated": U.is_simulated(), "command": f"python {cmd}", "seed": args.seed,
           "loss": args.loss, "mode": args.mode, "model": init_name, "device": device,
           "parameters": int(n_params), "epochs": epochs, "batch_size": args.batch_size,
           "train_time_s": round(train_time, 1), "gsd_m": C.UAV_GSD_M, "classes": C.UAV_CLASS_NAMES,
           "tiles": {k: len(v) for k, v in ids.items()}}
    for name, dl in (("val", val_dl), ("test", test_dl)):
        if len(dl.dataset):
            out[name] = metrics_from_cm(confusion(model, dl, device))
            print(f"{name}: mIoU {out[name]['mIoU']:.4f}  mIoU(defects) {out[name]['mIoU_defects']}")
            for k, v in out[name]["per_class"].items():
                print(f"   {k:13s} IoU {v['IoU']}  P {v['precision']}  R {v['recall']}")

    times = []
    with torch.no_grad():
        probe = ids["test"] or ids["train"]
        x0, _ = UavTiles(probe[:1], False)[0]
        forward(model, x0[None].to(device))
        for t in probe:
            x, _ = UavTiles([t], False)[0]
            x = x[None].to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            forward(model, x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t1)
            mem.update()
    out["inference_sec_per_tile"] = round(float(np.mean(times)), 4)
    out["peak_memory_mb"] = mem.value()
    print(f"inference {out['inference_sec_per_tile']} s/tile | peak memory {out['peak_memory_mb']} MB")

    # clean stale predictions
    if C.UAV_PRED.exists():
        for old in C.UAV_PRED.glob("*.tif"):
            old.unlink()
    C.UAV_PRED.mkdir(parents=True, exist_ok=True)

    rows = []
    split_of = dict(zip(sp.tile_id, sp.split))
    with torch.no_grad():
        for _, r in idx.iterrows():
            t = r.tile_id
            if r.has_mask:
                x, gt = UavTiles([t], False)[0]
            else:
                x, gt = read_image_only(t), None
            pred = forward(model, x[None].to(device)).argmax(1)[0].cpu().numpy().astype("uint8")
            with rasterio.open(C.UAV_TILES / f"{t}_img.tif") as s:
                tr, crs = s.transform, s.crs
            write_geotiff(C.UAV_PRED / f"{t}_pred.tif", pred, tr, crs)
            pipe_path = C.UAV_TILES / f"{t}_pipe.tif"
            roi = None
            if pipe_path.exists() and not args.no_pipe_mask:
                with rasterio.open(pipe_path) as s:
                    roi = s.read(1)
            gsd = float(r.gsd_m)
            mp = U.tile_defect_metrics(pred, gsd, roi)
            mg = U.tile_defect_metrics(gt.numpy(), gsd, roi) if gt is not None else None
            row = dict(tile_id=t, segment_id=r.segment_id, split=split_of[t], gsd_m=gsd,
                       inspected_area_cm2=mp["inspected_area_cm2"])
            for k in ("corrosion_area_cm2", "coating_loss_area_cm2", "crack_length_m", "defect_density"):
                row["pred_" + k] = mp[k]
                row["gt_" + k] = mg[k] if mg is not None else np.nan
            row["pred_defect_area_cm2"] = mp["defect_density"] * mp["inspected_area_cm2"]
            row["gt_defect_area_cm2"] = mg["defect_density"] * mg["inspected_area_cm2"] if mg is not None else np.nan
            rows.append(row)
    tiles = pd.DataFrame(rows)
    tiles.to_csv(C.P["uav_tile_defects"], index=False)

    seg = gpd.read_file(C.P["segments"], layer="segments")[["segment_id", "length_m"]]
    g = tiles.groupby("segment_id").agg(
        n_tiles=("tile_id", "count"),
        n_tiles_train=("split", lambda s: int((s == "train").sum())),
        inspected_area_cm2=("inspected_area_cm2", "sum"),
        corrosion_area_cm2=("pred_corrosion_area_cm2", "sum"),
        coating_loss_area_cm2=("pred_coating_loss_area_cm2", "sum"),
        crack_length_m=("pred_crack_length_m", "sum"),
        _defect=("pred_defect_area_cm2", "sum"),
        gt_corrosion_area_cm2=("gt_corrosion_area_cm2", lambda s: s.sum(min_count=1)),
        gt_coating_loss_area_cm2=("gt_coating_loss_area_cm2", lambda s: s.sum(min_count=1)),
        gt_crack_length_m=("gt_crack_length_m", lambda s: s.sum(min_count=1))).reset_index()
    g["defect_density"] = g.pop("_defect") / g["inspected_area_cm2"]
    g["pred_in_sample_frac"] = g.pop("n_tiles_train") / g["n_tiles"]
    segs = seg.merge(g, on="segment_id", how="left")
    segs["uav_inspected"] = segs["n_tiles"].fillna(0) > 0
    segs["n_tiles"] = segs["n_tiles"].fillna(0).astype(int)
    segs.to_csv(C.P["uav_segment_defects"], index=False)
    C.P["uav_metrics"].write_text(json.dumps(out, indent=2))
    print(f"UAV-inspected segments: {int(segs.uav_inspected.sum())}/{len(segs)} "
          f"(uninspected = NaN, not zero) | saved {C.P['uav_segment_defects'].name}, {C.P['uav_metrics'].name}")


if __name__ == "__main__":
    main()
