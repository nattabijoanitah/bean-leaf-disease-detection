"""Publish the trained model and the Streamlit app to the Hugging Face Hub.

Usage:
    python src/publish_hf.py model
    python src/publish_hf.py space

Authentication: set the HF_TOKEN environment variable (write token), or run
`huggingface-cli login` once. Never hard-code a token in this file.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, create_repo

from config import (HF_MODEL_FILENAME, HF_MODEL_REPO, MODEL_DIR, ROOT)

SPACE_REPO = "nattabijoanitah/bean-leaf-doctor"

SPACE_README = """---
title: Bean Leaf Doctor
colorFrom: green
colorTo: green
sdk: streamlit
sdk_version: 1.36.0
app_file: app.py
pinned: false
license: mit
---

# Bean Leaf Doctor

Screens a photo of a bean leaf for angular leaf spot, bean rust or healthy status.
Built with MobileNetV3-Small fine-tuned on the Makerere AI Lab beans dataset.

Source code and full evaluation: see the GitHub repository linked from the model card at
https://huggingface.co/nattabijoanitah/bean-leaf-mobilenetv3
"""

SPACE_REQUIREMENTS = """streamlit>=1.36
torch>=2.2
torchvision>=0.17
pillow>=10.0
numpy>=1.24
huggingface_hub>=0.23
"""


def get_api(token: str | None) -> HfApi:
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("No token. Set HF_TOKEN (write token) or pass --token.")
    return HfApi(token=token)


def publish_model(api: HfApi) -> None:
    ckpt = MODEL_DIR / HF_MODEL_FILENAME
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found - run src/train_transfer.py first.")
    create_repo(HF_MODEL_REPO, repo_type="model", exist_ok=True, token=api.token)
    api.upload_file(path_or_fileobj=str(ckpt), path_in_repo=HF_MODEL_FILENAME,
                    repo_id=HF_MODEL_REPO)
    api.upload_file(path_or_fileobj=str(ROOT / "docs" / "model_card.md"),
                    path_in_repo="README.md", repo_id=HF_MODEL_REPO)
    print(f"model uploaded: https://huggingface.co/{HF_MODEL_REPO}")


def publish_space(api: HfApi) -> None:
    create_repo(SPACE_REPO, repo_type="space", space_sdk="streamlit",
                exist_ok=True, token=api.token)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy(ROOT / "app.py", stage / "app.py")
        (stage / "src").mkdir()
        for name in ("__init__.py", "config.py", "models.py"):
            shutil.copy(ROOT / "src" / name, stage / "src" / name)
        (stage / "requirements.txt").write_text(SPACE_REQUIREMENTS)
        (stage / "README.md").write_text(SPACE_README)
        api.upload_folder(folder_path=str(stage), repo_id=SPACE_REPO,
                          repo_type="space",
                          commit_message="Deploy bean leaf disease app")
    print(f"space deployed: https://huggingface.co/spaces/{SPACE_REPO}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["model", "space"])
    ap.add_argument("--token", default=None)
    args = ap.parse_args()
    api = get_api(args.token)
    if args.target == "model":
        publish_model(api)
    else:
        publish_space(api)


if __name__ == "__main__":
    main()
