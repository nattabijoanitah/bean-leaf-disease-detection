"""Evaluate both models on the held-out test split and write figures + metrics.

Usage: python src/evaluate.py
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from config import (CLASS_NAMES, DISPLAY_NAMES, FIG_DIR, METRICS_PATH,
                    MODEL_DIR, OUTPUT_DIR, SEED)
from data import BeansDataset, build_loader, build_transforms, seed_everything
from engine import DEVICE, evaluate
from models import SmallCNN, build_mobilenet

MODELS = {
    "baseline_cnn": {"file": "baseline_cnn.pt", "arch": "small_cnn"},
    "mobilenetv3": {"file": "mobilenetv3_beans.pt", "arch": "mobilenet_v3_small"},
}


def load_model(spec):
    ckpt = torch.load(MODEL_DIR / spec["file"], map_location="cpu", weights_only=False)
    if spec["arch"] == "small_cnn":
        model = SmallCNN(num_classes=len(CLASS_NAMES), in_size=ckpt["img_size"])
    else:
        model = build_mobilenet(len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    return model, ckpt


def measure_latency(model, img_size, runs=15):
    x = torch.randn(1, 3, img_size, img_size).to(DEVICE)
    with torch.no_grad():
        model(x)
        t0 = time.time()
        for _ in range(runs):
            model(x)
    return (time.time() - t0) / runs * 1000  # ms per image


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    labels = [DISPLAY_NAMES[c].replace(" ", "\n") for c in CLASS_NAMES]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_grid(images, targets, preds, probs, path, n=9):
    wrong = np.where(targets != preds)[0]
    wrong = wrong[np.argsort(-probs[wrong].max(1))][:n]
    cols = 3
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, wrong):
        ax.imshow(images[idx])
        ax.set_title(
            f"true: {DISPLAY_NAMES[CLASS_NAMES[targets[idx]]]}\n"
            f"pred: {DISPLAY_NAMES[CLASS_NAMES[preds[idx]]]} "
            f"({probs[idx].max():.0%})", fontsize=9)
        ax.axis("on")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Test-set errors (most confident mistakes first)", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [int(i) for i in wrong]


def plot_history(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = {"baseline_cnn": "Small CNN (baseline)", "mobilenetv3": "MobileNetV3 (transfer)"}
    for key, hist in histories.items():
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["val_loss"] for h in hist], marker="o", ms=3, label=names[key])
        axes[1].plot(ep, [h["val_macro_f1"] for h in hist], marker="o", ms=3, label=names[key])
    axes[0].set_title("Validation loss"); axes[0].set_xlabel("Epoch")
    axes[1].set_title("Validation macro F1"); axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def disease_safety_metrics(targets, preds):
    """How often does each model tell a farmer a diseased leaf is healthy?"""
    disease = targets != CLASS_NAMES.index("healthy")
    healthy_label = CLASS_NAMES.index("healthy")
    called_healthy = preds == healthy_label
    return {
        "diseased_leaves": int(disease.sum()),
        "diseased_missed_as_healthy": int((disease & called_healthy).sum()),
        "diseased_missed_rate": float((disease & called_healthy).sum() / disease.sum()),
    }


def main() -> None:
    seed_everything(SEED)
    results, test_sets = {}, {}

    for key, spec in MODELS.items():
        model, ckpt = load_model(spec)
        img_size = ckpt["img_size"]
        test_loader = build_loader("test", img_size, 32, train=False)
        criterion = nn.CrossEntropyLoss()
        out = evaluate(model, test_loader, criterion)
        prec, rec, f1, support = precision_recall_fscore_support(
            out["targets"], out["preds"], labels=range(len(CLASS_NAMES)))

        cm = confusion_matrix(out["targets"], out["preds"],
                              labels=range(len(CLASS_NAMES)))
        plot_confusion(cm, f"{spec['arch']} - test confusion matrix",
                       FIG_DIR / f"confusion_{key}.png")

        results[key] = {
            "arch": spec["arch"],
            "img_size": img_size,
            "params": sum(p.numel() for p in model.parameters()),
            "test_loss": out["loss"],
            "accuracy": out["accuracy"],
            "macro_f1": out["macro_f1"],
            "per_class": {
                name: {"precision": float(prec[i]), "recall": float(rec[i]),
                       "f1": float(f1[i]), "support": int(support[i])}
                for i, name in enumerate(CLASS_NAMES)
            },
            "confusion_matrix": cm.tolist(),
            "latency_ms_per_image": measure_latency(model, img_size),
            "safety": disease_safety_metrics(out["targets"], out["preds"]),
        }
        test_sets[key] = out
        print(f"\n=== {key} ({spec['arch']}) ===")
        print(classification_report(out["targets"], out["preds"],
                                    target_names=[DISPLAY_NAMES[c] for c in CLASS_NAMES],
                                    digits=3))

    METRICS_PATH.write_text(json.dumps(results, indent=2))

    # Error grid for the best model.
    best = max(results, key=lambda k: results[k]["macro_f1"])
    ds = BeansDataset("test", build_transforms(results[best]["img_size"], train=False))
    img_list = [ds.ds[i]["image"].convert("RGB") for i in range(len(ds))]
    wrong_idx = plot_error_grid(img_list, test_sets[best]["targets"],
                                test_sets[best]["preds"], test_sets[best]["probs"],
                                FIG_DIR / "error_examples.png")
    results[best]["error_examples"] = wrong_idx
    results["best_model"] = best
    METRICS_PATH.write_text(json.dumps(results, indent=2))

    histories = {}
    for key in MODELS:
        p = MODEL_DIR / MODELS[key]["file"].replace(".pt", ".history.json")
        if p.exists():
            histories[key] = json.loads(p.read_text())
    if histories:
        plot_history(histories, FIG_DIR / "training_curves.png")

    print(f"\nbest model: {best}")
    print(f"metrics written to {METRICS_PATH}")
    for p in sorted(OUTPUT_DIR.rglob("*.png")):
        print("figure:", p.relative_to(OUTPUT_DIR.parent))


if __name__ == "__main__":
    main()
