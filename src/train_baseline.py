"""Train the small CNN baseline from scratch.

Usage: python src/train_baseline.py [--epochs 20] [--img-size 128]
"""
import argparse
import time

import torch
import torch.nn as nn

from config import CLASS_NAMES, MODEL_DIR, SEED
from data import build_loader, seed_everything
from engine import DEVICE, class_weights, train
from models import SmallCNN


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    seed_everything(SEED)
    print(f"device={DEVICE}")

    train_loader = build_loader("train", args.img_size, args.batch_size, train=True)
    val_loader = build_loader("validation", args.img_size, args.batch_size, train=False)

    model = SmallCNN(num_classes=len(CLASS_NAMES), in_size=args.img_size).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SmallCNN parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights(train_loader).to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    t0 = time.time()
    train(
        model, train_loader, val_loader,
        optimizer=optimizer, criterion=criterion, epochs=args.epochs,
        scheduler=scheduler, tag="baseline",
        ckpt_path=MODEL_DIR / "baseline_cnn.pt",
        extra={"arch": "small_cnn", "img_size": args.img_size,
               "class_names": CLASS_NAMES, "params": n_params},
    )
    print(f"total training time {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
