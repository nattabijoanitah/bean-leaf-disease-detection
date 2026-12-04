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

from config import HF_MODEL_FILENAME, MODEL_DIR, ROOT

SPACE_REPO = "nattabijoanitah/bean-leaf-doctor"


def repos_for(api: HfApi) -> tuple[str, str]:
    """Derive repo ids from the token owner so any account can publish."""
    owner = api.whoami()["name"]
    return f"{owner}/bean-leaf-mobilenetv3", f"{owner}/bean-leaf-doctor"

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
https://huggingface.co/{model_repo}
"""

SPACE_REQUIREMENTS = """streamlit>=1.36
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.6.0+cpu
torchvision==0.21.0+cpu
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
    model_repo, _ = repos_for(api)
    ckpt = MODEL_DIR / HF_MODEL_FILENAME
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found - run src/train_transfer.py first.")
    create_repo(model_repo, repo_type="model", exist_ok=True, token=api.token)
    api.upload_file(path_or_fileobj=str(ckpt), path_in_repo=HF_MODEL_FILENAME,
                    repo_id=model_repo)
    api.upload_file(path_or_fileobj=str(ROOT / "docs" / "model_card.md"),
                    path_in_repo="README.md", repo_id=model_repo)
    print(f"model uploaded: https://huggingface.co/{model_repo}")


def publish_space(api: HfApi) -> None:
    model_repo, space_repo = repos_for(api)
    create_repo(space_repo, repo_type="space", space_sdk="streamlit",
                exist_ok=True, token=api.token)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy(ROOT / "app.py", stage / "app.py")
        (stage / "src").mkdir()
        for name in ("__init__.py", "config.py", "models.py"):
            shutil.copy(ROOT / "src" / name, stage / "src" / name)
        (stage / "requirements.txt").write_text(SPACE_REQUIREMENTS)
        (stage / "README.md").write_text(SPACE_README.format(model_repo=model_repo))
        api.upload_folder(folder_path=str(stage), repo_id=space_repo,
                          repo_type="space",
                          commit_message="Deploy bean leaf disease app")
    print(f"space deployed: https://huggingface.co/spaces/{space_repo}")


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
