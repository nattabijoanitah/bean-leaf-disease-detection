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

from huggingface_hub import HfApi, create_repo, repo_exists

from config import HF_MODEL_FILENAME, MODEL_DIR, ROOT


def repos_for(api: HfApi) -> tuple[str, str]:
    """Derive repo ids from the token owner so any account can publish."""
    owner = api.whoami()["name"]
    return f"{owner}/bean-leaf-mobilenetv3", f"{owner}/bean-leaf-doctor"

SPACE_README = """---
title: Bean Leaf Doctor
emoji: 🌿
colorFrom: green
colorTo: green
sdk: static
pinned: false
license: mit
---

# Bean Leaf Doctor

Screens a photo of a bean leaf for angular leaf spot, bean rust or healthy status.
MobileNetV3-Small runs entirely in the browser with ONNX Runtime Web, so the photo
never leaves the phone and the demo needs no server hardware.

Model: https://huggingface.co/{model_repo}
Code and full evaluation: https://github.com/nattabijoanitah/bean-leaf-disease-detection
"""


def get_api(token: str | None) -> HfApi:
    token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token) if token else HfApi()
    try:
        api.whoami()
    except Exception as exc:
        raise SystemExit(
            f"Not authenticated ({type(exc).__name__}). Run `hf auth login` "
            "or set HF_TOKEN."
        ) from None
    return api


def publish_model(api: HfApi) -> None:
    model_repo, _ = repos_for(api)
    ckpt = MODEL_DIR / HF_MODEL_FILENAME
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found - run src/train_transfer.py first.")
    create_repo(model_repo, repo_type="model", exist_ok=True, token=api.token)
    api.upload_file(path_or_fileobj=str(ckpt), path_in_repo=HF_MODEL_FILENAME,
                    repo_id=model_repo)
    onnx_path = MODEL_DIR / "beanleaf_mobilenetv3.onnx"
    if onnx_path.exists():
        api.upload_file(path_or_fileobj=str(onnx_path),
                        path_in_repo="beanleaf_mobilenetv3.onnx", repo_id=model_repo)
    api.upload_file(path_or_fileobj=str(ROOT / "docs" / "model_card.md"),
                    path_in_repo="README.md", repo_id=model_repo)
    print(f"model uploaded: https://huggingface.co/{model_repo}")


def publish_space(api: HfApi) -> None:
    model_repo, space_repo = repos_for(api)
    onnx_path = MODEL_DIR / "beanleaf_mobilenetv3.onnx"
    if not onnx_path.exists():
        raise SystemExit(f"{onnx_path} not found - run src/export_onnx.py first.")
    # New repos must be created as static/docker on the current Hub API;
    # an existing Space's SDK is set by the README front matter.
    if not repo_exists(space_repo, repo_type="space"):
        create_repo(space_repo, repo_type="space", space_sdk="static",
                    exist_ok=True, token=api.token)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in ("index.html", "style.css", "app.js"):
            shutil.copy(ROOT / "space" / name, stage / name)
        shutil.copy(onnx_path, stage / "beanleaf_mobilenetv3.onnx")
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
