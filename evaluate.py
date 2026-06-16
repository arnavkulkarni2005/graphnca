"""
Evaluate a trained Grapher-NCA checkpoint on the test set.

Usage:
    python evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pth
    python evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pth --ensemble 10
"""

import argparse
import yaml
import logging

import torch
from tqdm import tqdm

from data.isic_dataset import build_dataloaders
from utils.metrics import dice_score, iou_score, DiceLoss, MultiLevelDiceLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--ensemble",   type=int, default=10,
                        help="Number of ensemble runs for inference")
    parser.add_argument("--split",      type=str, default="test",
                        choices=["val", "test"])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Import here to avoid circular imports
    from train import build_model
    model = build_model(cfg).to(device)
    is_multilevel = cfg["model"].get("multilevel", False)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    log.info(f"Loaded checkpoint from {args.checkpoint}")

    loaders = build_dataloaders(cfg)
    loader  = loaders[args.split]

    model.eval()
    total_dice, total_iou = 0.0, 0.0
    n = 0

    with torch.no_grad():
        for images, masks in tqdm(loader, desc=f"Evaluating [{args.split}]"):
            images = images.to(device)
            masks  = masks.to(device)

            logit_sum = None
            for _ in range(args.ensemble):
                if is_multilevel:
                    logits = model(images)["fine"]
                else:
                    logits = model(images)
                logit_sum = logits if logit_sum is None else logit_sum + logits

            logits_avg = logit_sum / args.ensemble
            total_dice += dice_score(logits_avg, masks)
            total_iou  += iou_score(logits_avg, masks)
            n += 1

    log.info(f"\n{'='*40}")
    log.info(f"Split:    {args.split}")
    log.info(f"Ensemble: {args.ensemble} runs")
    log.info(f"Dice:     {total_dice / n * 100:.2f}%")
    log.info(f"IoU:      {total_iou  / n * 100:.2f}%")
    log.info(f"{'='*40}")


if __name__ == "__main__":
    main()