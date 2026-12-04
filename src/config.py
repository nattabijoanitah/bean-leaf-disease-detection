"""Shared paths and constants for the bean leaf disease project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
HISTORY_BASELINE = OUTPUT_DIR / "history_baseline.json"
HISTORY_TRANSFER = OUTPUT_DIR / "history_transfer.json"

for _d in (DATA_DIR, OUTPUT_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

HF_DATASET = "AI-Lab-Makerere/beans"
HF_MODEL_REPO = "nattabijoanitah/bean-leaf-mobilenetv3"
HF_MODEL_FILENAME = "mobilenetv3_beans.pt"

CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]
DISPLAY_NAMES = {
    "angular_leaf_spot": "Angular Leaf Spot",
    "bean_rust": "Bean Rust",
    "healthy": "Healthy",
}

# Advice shown to farmers in the app.
ADVICE = {
    "angular_leaf_spot": (
        "Angular leaf spot is a fungal disease. Remove and burn badly infected leaves, "
        "avoid working in the field when leaves are wet, and space plants so air moves "
        "between them. Ask your extension officer about a recommended fungicide."
    ),
    "bean_rust": (
        "Bean rust is a fungal disease spread by wind and rain splash. Remove infected "
        "leaves early, avoid overhead watering, and rotate beans with other crops next "
        "season. Ask your extension officer about a recommended fungicide."
    ),
    "healthy": (
        "No disease was detected in this photo. Keep monitoring your field, weed "
        "regularly and keep following good agronomic practices."
    ),
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEED = 42
