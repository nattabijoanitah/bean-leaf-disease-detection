"""Training and evaluation loops shared by the baseline and transfer models."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def class_weights(loader) -> torch.Tensor:
    counts = np.bincount(np.array(loader.dataset.labels), minlength=3)
    w = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, criterion=None):
    model.eval()
    all_probs, all_targets = [], []
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        if criterion is not None:
            total_loss += criterion(logits, y).item() * len(y)
        all_probs.append(torch.softmax(logits, dim=1).cpu())
        all_targets.append(y.cpu())
    probs = torch.cat(all_probs).numpy()
    targets = torch.cat(all_targets).numpy()
    preds = probs.argmax(1)
    loss = total_loss / len(targets) if criterion is not None else float("nan")
    return {
        "loss": loss,
        "accuracy": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro"),
        "probs": probs,
        "preds": preds,
        "targets": targets,
    }


def train(model, train_loader, val_loader, *, optimizer, criterion, epochs,
          scheduler=None, tag="model", ckpt_path=None, extra=None, log_every=1):
    """Train and keep the checkpoint with the best validation macro F1."""
    history = []
    best_f1, best_state, best_epoch = -1.0, None, -1
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item() * len(y)
            seen += len(y)

        val = evaluate(model, val_loader, criterion)
        if scheduler is not None:
            scheduler.step()

        rec = {
            "epoch": epoch,
            "train_loss": running / seen,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        }
        history.append(rec)
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % log_every == 0:
            print(f"[{tag}] epoch {epoch:02d}/{epochs} "
                  f"train_loss={rec['train_loss']:.4f} val_loss={val['loss']:.4f} "
                  f"val_acc={val['accuracy']:.4f} val_f1={val['macro_f1']:.4f}")

    model.load_state_dict(best_state)
    print(f"[{tag}] best val macro F1 {best_f1:.4f} at epoch {best_epoch} "
          f"({time.time() - t0:.1f}s)")

    if ckpt_path is not None:
        payload = {"state_dict": best_state, "val_macro_f1": best_f1,
                   "best_epoch": best_epoch, "history": history}
        if extra:
            payload.update(extra)
        torch.save(payload, ckpt_path)
        Path(ckpt_path).with_suffix(".history.json").write_text(json.dumps(history, indent=2))
        print(f"[{tag}] saved checkpoint to {ckpt_path}")

    return history, best_f1
