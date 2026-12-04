"""Fine-tune MobileNetV3-Small (ImageNet weights) with a two-stage schedule.

Stage 1 trains only the new classifier head on frozen features.
Stage 2 unfreezes the last feature blocks and fine-tunes with a small LR.

Usage: python src/train_transfer.py [--head-epochs 8] [--ft-epochs 6]
"""
import argparse
import time

import torch
import torch.nn as nn

from config import CLASS_NAMES, MODEL_DIR, SEED
from data import build_loader, seed_everything
from engine import DEVICE, class_weights, train
from models import build_mobilenet, set_backbone_trainable

IMG_SIZE = 224
UNFREEZE_FROM = 9  # features[9:] is the last ~quarter of the network


def trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-epochs", type=int, default=8)
    ap.add_argument("--ft-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    seed_everything(SEED)
    print(f"device={DEVICE}")

    train_loader = build_loader("train", IMG_SIZE, args.batch_size, train=True)
    val_loader = build_loader("validation", IMG_SIZE, args.batch_size, train=False)

    model = build_mobilenet(len(CLASS_NAMES), pretrained=True).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_loader).to(DEVICE))
    history = []

    # --- Stage 1: linear probe on frozen features -------------------------
    set_backbone_trainable(model, from_block=len(model.features))  # all frozen
    print(f"stage 1 trainable params: {trainable_params(model):,}")
    opt1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.head_epochs)
    h1, _ = train(model, train_loader, val_loader, optimizer=opt1, criterion=criterion,
                  epochs=args.head_epochs, scheduler=sched1, tag="mobilenet/head")
    history += h1

    # --- Stage 2: fine-tune the last blocks -------------------------------
    set_backbone_trainable(model, from_block=UNFREEZE_FROM)
    print(f"stage 2 trainable params: {trainable_params(model):,}")
    opt2 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.ft_epochs)
    h2, best_f1 = train(model, train_loader, val_loader, optimizer=opt2, criterion=criterion,
                        epochs=args.ft_epochs, scheduler=sched2, tag="mobilenet/finetune",
                        ckpt_path=MODEL_DIR / "mobilenetv3_beans.pt",
                        extra={"arch": "mobilenet_v3_small", "img_size": IMG_SIZE,
                               "class_names": CLASS_NAMES, "params": n_params})
    history += h2
    ckpt_path = MODEL_DIR / "mobilenetv3_beans.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["history"] = history
    torch.save(ckpt, ckpt_path)
    print(f"done. best val macro F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()
