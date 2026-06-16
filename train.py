"""
Training script for Grapher-NCA / Grapher-MedNCA.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --variant patch_grapher --multilevel
    python train.py --config configs/default.yaml --variant baseline --no-multilevel
"""

import argparse
import copy
import yaml
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data.isic_dataset import build_dataloaders
from models import BaselineNCA, PatchGrapherNCA, GrapherMedNCA, build_nca_module
from utils.metrics import DiceLoss, MultiLevelDiceLoss, dice_score, iou_score


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ImageNet denorm constants
_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])


# ---------------------------------------------------------------------------
# Exponential Moving Average (EMA)
# ---------------------------------------------------------------------------

class ModelEMA:
    """
    Maintains a shadow copy of model weights as an exponential moving average.

    EMA_weights = decay * EMA_weights + (1 - decay) * current_weights

    Why: val Dice is noisy with only 100 images. EMA smooths weight updates
    across epochs, producing more stable and typically higher val/test scores
    than the raw model at any single epoch.

    Usage:
        ema = ModelEMA(model, decay=0.999)
        # after each optimizer step:
        ema.update(model)
        # to evaluate with EMA weights:
        with ema.average_parameters():
            val_metrics = evaluate(model, ...)
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        # Deep copy — EMA shadow lives separately from the training model
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        # Disable gradients on shadow — it's never trained directly
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        """Call after every optimizer.step()."""
        for ema_p, model_p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)
        # Also update buffers (BatchNorm running stats etc.)
        for ema_b, model_b in zip(self.shadow.buffers(), model.buffers()):
            ema_b.copy_(model_b)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict):
        self.shadow.load_state_dict(state_dict)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(cfg: dict) -> nn.Module:
    mc   = cfg["model"]
    gcfg = mc.get("grapher", {})
    gcfg["patch_size"] = mc.get("patch", {}).get("patch_size", 16)

    common = dict(
        nca_channels=mc["nca_channels"],
        hidden_size=mc["hidden_size"],
        nca_steps=mc["nca_steps"],
        async_update_rate=mc["async_update_rate"],
        in_channels=3,
        out_channels=1,
        grapher_cfg=gcfg,
    )

    if mc.get("multilevel", False):
        mlcfg = mc.get("multilevel_config", {})
        return GrapherMedNCA(
            **common,
            downsample_factor=mlcfg.get("downsample_factor", 4),
            level1_variant=mlcfg.get("level1_module", "patch_grapher"),
            level2_variant=mlcfg.get("level2_module", "baseline"),
        )
    else:
        return build_nca_module(variant=mc["variant"], **common)


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """Convert normalised (C,H,W) tensor → (H,W,3) float numpy array."""
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * _STD + _MEAN
    return np.clip(img, 0, 1)


def make_overlay(image: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    Colour-coded overlay on the input image:
      Green  = True Positive  (pred=1, gt=1)
      Red    = False Positive (pred=1, gt=0)
      Blue   = False Negative (pred=0, gt=1)
    """
    overlay = image.copy()
    tp = (pred == 1) & (gt == 1)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)
    alpha = 0.45
    overlay[tp] = overlay[tp] * (1 - alpha) + np.array([0.0, 1.0, 0.0]) * alpha
    overlay[fp] = overlay[fp] * (1 - alpha) + np.array([1.0, 0.0, 0.0]) * alpha
    overlay[fn] = overlay[fn] * (1 - alpha) + np.array([0.0, 0.4, 1.0]) * alpha
    return np.clip(overlay, 0, 1)


# ---------------------------------------------------------------------------
# Visualisation: per-epoch prediction grid
# ---------------------------------------------------------------------------

def save_prediction_grid(
    images:   torch.Tensor,
    masks:    torch.Tensor,
    logits:   torch.Tensor,
    save_path: Path,
    epoch: int,
    max_samples: int = 8,
    threshold: float = 0.5,
):
    N      = min(len(images), max_samples)
    images = images[:N].cpu()
    masks  = masks[:N].cpu()
    logits = logits[:N].cpu()

    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    fig = plt.figure(figsize=(5 * 4, 5 * N + 1), facecolor="#1a1a2e")
    fig.suptitle(
        f"Epoch {epoch}  —  Predictions vs Ground Truth",
        fontsize=16, color="white", y=1.0,
    )

    for i in range(N):
        img_np  = denormalize(images[i])
        gt_np   = masks[i, 0].numpy()
        pred_np = preds[i, 0].numpy()
        prob_np = probs[i, 0].numpy()
        overlay = make_overlay(img_np, pred_np, gt_np)

        d = dice_score(logits[i:i+1], masks[i:i+1])
        u = iou_score(logits[i:i+1],  masks[i:i+1])

        for j, (panel, title, cmap) in enumerate([
            (img_np,  "Input Image",  None),
            (gt_np,   "Ground Truth", "gray"),
            (prob_np, f"Prediction\nDice {d:.3f}  IoU {u:.3f}", "hot"),
            (overlay, "Overlay\n■TP ■FP ■FN", None),
        ]):
            ax = fig.add_subplot(N, 4, i * 4 + j + 1)
            ax.imshow(panel, cmap=cmap, vmin=0, vmax=1)
            ax.set_title(title, fontsize=9, color="white", pad=4)
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")

        if i == 0:
            ax = fig.axes[3]
            legend_elements = [
                Patch(facecolor=(0, 1, 0),   label="True Positive"),
                Patch(facecolor=(1, 0, 0),   label="False Positive"),
                Patch(facecolor=(0, 0.4, 1), label="False Negative"),
            ]
            ax.legend(handles=legend_elements, loc="lower right",
                      fontsize=7, framealpha=0.6, facecolor="#1a1a2e",
                      labelcolor="white")

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Saved prediction grid → {save_path}")


# ---------------------------------------------------------------------------
# Visualisation: best & worst predictions
# ---------------------------------------------------------------------------

def save_best_worst(
    images:   torch.Tensor,
    masks:    torch.Tensor,
    logits:   torch.Tensor,
    save_path: Path,
    epoch: int,
    n: int = 4,
    threshold: float = 0.5,
):
    images = images.cpu()
    masks  = masks.cpu()
    logits = logits.cpu()

    scores    = [dice_score(logits[i:i+1], masks[i:i+1]) for i in range(len(images))]
    scores_t  = torch.tensor(scores)
    best_idx  = scores_t.topk(n).indices.tolist()
    worst_idx = scores_t.topk(n, largest=False).indices.tolist()

    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    fig, axes = plt.subplots(2 * n, 4, figsize=(16, 4 * 2 * n), facecolor="#1a1a2e")
    fig.suptitle(
        f"Epoch {epoch}  —  Best (top) & Worst (bottom) Predictions",
        fontsize=14, color="white",
    )

    for row, (label, indices) in enumerate([("BEST", best_idx), ("WORST", worst_idx)]):
        for col_i, idx in enumerate(indices):
            base_row = row * n + col_i
            img_np  = denormalize(images[idx])
            gt_np   = masks[idx, 0].numpy()
            pred_np = preds[idx, 0].numpy()
            prob_np = probs[idx, 0].numpy()
            overlay = make_overlay(img_np, pred_np, gt_np)
            d = scores[idx]

            for j, (panel, title, cmap) in enumerate([
                (img_np,  "Input",             None),
                (gt_np,   "GT Mask",           "gray"),
                (prob_np, f"Pred Dice={d:.3f}", "hot"),
                (overlay, "Overlay",           None),
            ]):
                ax = axes[base_row, j]
                ax.imshow(panel, cmap=cmap, vmin=0, vmax=1)
                prefix = f"[{label}] " if j == 0 else ""
                ax.set_title(f"{prefix}{title}", fontsize=9, color="white", pad=3)
                ax.axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Saved best/worst grid → {save_path}")


# ---------------------------------------------------------------------------
# Visualisation: training curves
# ---------------------------------------------------------------------------

def save_training_curves(history: dict, save_path: Path):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig = plt.figure(figsize=(18, 10), facecolor="#1a1a2e")
    fig.suptitle("Training Curves", fontsize=16, color="white")
    specs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    panels = [
        ("Loss",       "train_loss", "val_loss",     "#e74c3c", "#c0392b"),
        ("Dice Score", "train_dice", "val_dice",     "#2ecc71", "#27ae60"),
        ("IoU Score",  "train_iou",  "val_iou",      "#3498db", "#2980b9"),
    ]

    for i, (title, tk, vk, tc, vc) in enumerate(panels):
        ax = fig.add_subplot(specs[0, i])
        ax.set_facecolor("#0d0d1a")
        ax.plot(epochs, history[tk], color=tc, lw=2, label="Train")
        ax.plot(epochs, history[vk], color=vc, lw=2, linestyle="--", label="Val")
        # Plot EMA val line if available
        ema_key = f"ema_{vk}"
        if ema_key in history and history[ema_key]:
            ax.plot(epochs, history[ema_key], color="white", lw=1.5,
                    linestyle=":", label="Val (EMA)")
        ax.set_title(title, color="white", fontsize=12)
        ax.set_xlabel("Epoch", color="#aaa", fontsize=9)
        ax.tick_params(colors="#aaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.legend(fontsize=9, facecolor="#1a1a2e", labelcolor="white")
        ax.grid(alpha=0.15, color="white")

    # Learning rate
    ax_lr = fig.add_subplot(specs[1, 0])
    ax_lr.set_facecolor("#0d0d1a")
    ax_lr.plot(epochs, history["lr"], color="#f39c12", lw=2)
    ax_lr.set_title("Learning Rate", color="white", fontsize=12)
    ax_lr.set_xlabel("Epoch", color="#aaa", fontsize=9)
    ax_lr.tick_params(colors="#aaa")
    for spine in ax_lr.spines.values():
        spine.set_edgecolor("#444")
    ax_lr.grid(alpha=0.15, color="white")

    # Dice vs IoU scatter
    ax_sc = fig.add_subplot(specs[1, 1])
    ax_sc.set_facecolor("#0d0d1a")
    sc = ax_sc.scatter(history["val_dice"], history["val_iou"],
                       c=epochs, cmap="plasma", s=30, zorder=3)
    plt.colorbar(sc, ax=ax_sc, label="Epoch").ax.yaxis.label.set_color("white")
    ax_sc.set_title("Val Dice vs IoU", color="white", fontsize=12)
    ax_sc.set_xlabel("Dice", color="#aaa", fontsize=9)
    ax_sc.set_ylabel("IoU",  color="#aaa", fontsize=9)
    ax_sc.tick_params(colors="#aaa")
    for spine in ax_sc.spines.values():
        spine.set_edgecolor("#444")
    ax_sc.grid(alpha=0.15, color="white")

    # Summary box
    best_epoch = int(np.argmax(history["val_dice"])) + 1
    best_dice  = max(history["val_dice"])
    ax_ann = fig.add_subplot(specs[1, 2])
    ax_ann.set_facecolor("#0d0d1a")
    ax_ann.axis("off")
    ema_best = max(history["ema_val_dice"]) if history.get("ema_val_dice") else None
    ema_line = f"Best EMA Val Dice: {ema_best:.4f}\n" if ema_best else ""
    summary = (
        f"Best Val Dice    : {best_dice:.4f}  (epoch {best_epoch})\n"
        f"{ema_line}"
        f"Best Val IoU     : {max(history['val_iou']):.4f}\n"
        f"Final Train Loss : {history['train_loss'][-1]:.4f}\n"
        f"Final Val Loss   : {history['val_loss'][-1]:.4f}\n"
        f"Total Epochs     : {len(epochs)}"
    )
    ax_ann.text(
        0.1, 0.5, summary,
        transform=ax_ann.transAxes,
        fontsize=11, color="white",
        verticalalignment="center",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#0d0d1a", edgecolor="#555"),
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Saved training curves → {save_path}")


# ---------------------------------------------------------------------------
# Collect a fixed validation batch for visualisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_vis_batch(loader, device, n=8):
    images_all, masks_all = [], []
    for images, masks in loader:
        images_all.append(images)
        masks_all.append(masks)
        if sum(x.shape[0] for x in images_all) >= n:
            break
    images = torch.cat(images_all, dim=0)[:n].to(device)
    masks  = torch.cat(masks_all,  dim=0)[:n].to(device)
    return images, masks


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------

def train_one_epoch(
    model, loader, optimizer, criterion, device,
    is_multilevel, ema=None, grad_clip=1.0, log_every=50,
) -> dict:
    model.train()
    total_loss, total_dice, total_iou = 0.0, 0.0, 0.0

    for step, (images, masks) in enumerate(tqdm(loader, desc="Train", leave=False)):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()

        if is_multilevel:
            outputs = model(images)
            loss    = criterion(outputs, masks)
            logits  = outputs["fine"]
        else:
            logits = model(images)
            loss   = criterion(logits, masks)

        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # Update EMA shadow weights after every step
        if ema is not None:
            ema.update(model)

        total_loss += loss.item()
        total_dice += dice_score(logits.detach(), masks)
        total_iou  += iou_score(logits.detach(), masks)

        if (step + 1) % log_every == 0:
            n = step + 1
            log.info(f"  step {n:4d}  loss={total_loss/n:.4f}  "
                     f"dice={total_dice/n:.4f}  iou={total_iou/n:.4f}")

    n = len(loader)
    return {"loss": total_loss/n, "dice": total_dice/n, "iou": total_iou/n}


@torch.no_grad()
def evaluate(model, loader, criterion, device, is_multilevel, ensemble_runs=1) -> dict:
    model.eval()
    total_loss, total_dice, total_iou = 0.0, 0.0, 0.0

    for images, masks in tqdm(loader, desc="Eval", leave=False):
        images, masks = images.to(device), masks.to(device)

        logit_sum = None
        for _ in range(ensemble_runs):
            if is_multilevel:
                out    = model(images)
                logits = out["fine"]
                if logit_sum is None:
                    loss = criterion(out, masks)
            else:
                logits = model(images)
                if logit_sum is None:
                    loss = criterion(logits, masks)
            logit_sum = logits if logit_sum is None else logit_sum + logits

        logits_avg = logit_sum / ensemble_runs
        total_loss += loss.item()
        total_dice += dice_score(logits_avg, masks)
        total_iou  += iou_score(logits_avg, masks)

    n = len(loader)
    return {"loss": total_loss/n, "dice": total_dice/n, "iou": total_iou/n}


@torch.no_grad()
def get_val_logits(model, images, is_multilevel):
    model.eval()
    if is_multilevel:
        return model(images)["fine"]
    return model(images)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",        type=str, default="configs/default.yaml")
    parser.add_argument("--variant",       type=str, default=None)
    parser.add_argument("--multilevel",    action="store_true",  default=None)
    parser.add_argument("--no-multilevel", dest="multilevel", action="store_false")
    parser.add_argument("--resume",        type=str, default=None)
    parser.add_argument("--vis-every",     type=int, default=5)
    parser.add_argument("--vis-samples",   type=int, default=8)
    parser.add_argument("--ema-decay",     type=float, default=0.999,
                        help="EMA decay rate (default 0.999). Set 0 to disable EMA.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.variant    is not None: cfg["model"]["variant"]    = args.variant
    if args.multilevel is not None: cfg["model"]["multilevel"] = args.multilevel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # ---- Directories ----
    save_dir = Path(cfg["logging"]["save_dir"])
    vis_dir  = save_dir / "visualisations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data ----
    loaders = build_dataloaders(cfg)
    vis_images, vis_masks = collect_vis_batch(loaders["val"], device, n=args.vis_samples)

    # ---- Model ----
    model = build_model(cfg).to(device)
    is_multilevel = cfg["model"].get("multilevel", False)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model: {type(model).__name__}  |  params: {n_params/1e6:.2f}M")

    # ---- EMA ----
    use_ema = args.ema_decay > 0
    ema = ModelEMA(model, decay=args.ema_decay) if use_ema else None
    if use_ema:
        log.info(f"EMA enabled  (decay={args.ema_decay})")

    # ---- Loss ----
    patch_size = cfg.get("training", {}).get("loss_patch_size", 64)
    criterion  = MultiLevelDiceLoss(patch_size=patch_size) if is_multilevel \
                 else DiceLoss(patch_size=patch_size)

    # ---- Optimiser ----
    tc = cfg["training"]
    optimizer = AdamW(model.parameters(), lr=tc["lr"],
                      weight_decay=tc.get("weight_decay", 1e-4))
    scheduler = CosineAnnealingLR(optimizer, T_max=tc["epochs"], eta_min=1e-6)

    start_epoch = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if use_ema and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_epoch = ckpt["epoch"] + 1
        log.info(f"Resumed from epoch {start_epoch}")

    # ---- W&B ----
    use_wandb = cfg["logging"].get("use_wandb", False)
    if use_wandb:
        import wandb
        wandb.init(project=cfg["logging"]["project"],
                   name=cfg["logging"]["run_name"], config=cfg)

    # ---- History ----
    history = {k: [] for k in
               ["train_loss", "train_dice", "train_iou",
                "val_loss",   "val_dice",   "val_iou",
                "ema_val_loss", "ema_val_dice", "ema_val_iou",
                "lr"]}

    grad_clip     = tc.get("grad_clip", 1.0)
    ensemble_runs = tc.get("ensemble_runs", 1)
    log_every     = cfg["logging"].get("log_every", 50)
    save_every    = cfg["logging"].get("save_every", 10)

    # ---- Training loop ----
    for epoch in range(start_epoch, tc["epochs"]):
        log.info(f"=== Epoch {epoch+1}/{tc['epochs']} ===")

        train_m = train_one_epoch(
            model, loaders["train"], optimizer, criterion,
            device, is_multilevel, ema=ema,
            grad_clip=grad_clip, log_every=log_every,
        )
        val_m = evaluate(model, loaders["val"], criterion,
                         device, is_multilevel, ensemble_runs=1)
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        log.info(f"Train  loss={train_m['loss']:.4f}  dice={train_m['dice']:.4f}  iou={train_m['iou']:.4f}")
        log.info(f"Val    loss={val_m['loss']:.4f}  dice={val_m['dice']:.4f}  iou={val_m['iou']:.4f}")

        # ---- EMA evaluation ----
        ema_val_m = {}
        if use_ema:
            ema_val_m = evaluate(ema.shadow, loaders["val"], criterion,
                                 device, is_multilevel, ensemble_runs=1)
            log.info(f"EMA Val  loss={ema_val_m['loss']:.4f}  "
                     f"dice={ema_val_m['dice']:.4f}  iou={ema_val_m['iou']:.4f}")

        # Record history
        for k, v in train_m.items(): history[f"train_{k}"].append(v)
        for k, v in val_m.items():   history[f"val_{k}"].append(v)
        if use_ema:
            for k, v in ema_val_m.items(): history[f"ema_val_{k}"].append(v)
        history["lr"].append(current_lr)

        if use_wandb:
            import wandb
            wandb.log({"epoch": epoch + 1,
                       **{f"train/{k}": v for k, v in train_m.items()},
                       **{f"val/{k}":   v for k, v in val_m.items()},
                       **{f"ema_val/{k}": v for k, v in ema_val_m.items()}})

        # ---- Visualisations ----
        ep1 = epoch + 1
        if ep1 % args.vis_every == 0 or ep1 == 1:
            # Use EMA model for visualisation if available (better predictions)
            vis_model  = ema.shadow if use_ema else model
            vis_logits = get_val_logits(vis_model, vis_images, is_multilevel)

            save_prediction_grid(
                vis_images, vis_masks, vis_logits,
                save_path=vis_dir / f"predictions_epoch_{ep1:04d}.png",
                epoch=ep1, max_samples=args.vis_samples,
            )
            save_best_worst(
                vis_images, vis_masks, vis_logits,
                save_path=vis_dir / f"best_worst_epoch_{ep1:04d}.png",
                epoch=ep1,
            )

        save_training_curves(history, save_path=vis_dir / "training_curves.png")

        # ---- Checkpoints ----
        # Always save latest model (no best-val logic)
        torch.save(
            {"epoch": epoch, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(),
             "ema": ema.state_dict() if use_ema else None},
            save_dir / "last.pth",
        )

        # Always save latest EMA model
        if use_ema:
            torch.save(
                {"epoch": epoch, "model": ema.state_dict()},
                save_dir / "last_ema.pth",
            )

        # Periodic snapshot every save_every epochs
        if ep1 % save_every == 0:
            torch.save(
                {"epoch": epoch, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "ema": ema.state_dict() if use_ema else None},
                save_dir / f"epoch_{ep1:04d}.pth",
            )
            if use_ema:
                torch.save(
                    {"epoch": epoch, "model": ema.state_dict()},
                    save_dir / f"epoch_{ep1:04d}_ema.pth",
                )

    log.info(f"Training complete.")
    log.info(f"Final raw val Dice : {history['val_dice'][-1]:.4f}")
    if use_ema:
        log.info(f"Final EMA val Dice : {history['ema_val_dice'][-1]:.4f}")
    log.info(f"Visualisations     : {vis_dir}")


if __name__ == "__main__":
    main()