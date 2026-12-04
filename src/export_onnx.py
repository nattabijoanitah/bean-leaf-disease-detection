"""Export the fine-tuned checkpoint to ONNX for the static web demo.

Usage: python src/export_onnx.py
Writes outputs/models/beanleaf_mobilenetv3.onnx and checks it against PyTorch.
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from config import CLASS_NAMES, MODEL_DIR, HF_MODEL_FILENAME
from models import build_mobilenet

OUT = MODEL_DIR / "beanleaf_mobilenetv3.onnx"


def main() -> None:
    ckpt = torch.load(MODEL_DIR / HF_MODEL_FILENAME, map_location="cpu", weights_only=False)
    model = build_mobilenet(num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, str(OUT),
        input_names=["input"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")

    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(dummy).numpy()
    got = sess.run(None, {"input": dummy.numpy()})[0]
    print("max abs diff:", float(np.abs(ref - got).max()))
    assert np.allclose(ref, got, atol=1e-4), "ONNX output diverges from PyTorch"


if __name__ == "__main__":
    main()
