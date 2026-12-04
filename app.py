"""Bean Leaf Doctor - Streamlit app for bean leaf disease screening.

Run locally:  streamlit run app.py
"""
import io

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from src.config import (ADVICE, CLASS_NAMES, DISPLAY_NAMES, HF_MODEL_FILENAME,
                        HF_MODEL_REPO, IMAGENET_MEAN, IMAGENET_STD)
from src.models import build_mobilenet

IMG_SIZE = 224
MAX_UPLOAD_MB = 10
MIN_SIDE = 64
UNCERTAIN_BELOW = 0.55
LOCAL_FALLBACK = "outputs/models/mobilenetv3_beans.pt"

st.set_page_config(page_title="Bean Leaf Doctor", page_icon=None, layout="centered")

st.markdown(
    """
    <style>
      .block-container {max-width: 720px; padding-top: 1.6rem;}
      .verdict {border-radius: 14px; padding: 18px 20px; margin: 6px 0 12px 0;}
      .verdict h2 {margin: 0 0 4px 0; font-size: 1.55rem;}
      .verdict p {margin: 0; font-size: 1rem;}
      .healthy {background: #e8f5e9; border-left: 6px solid #2e7d32;}
      .disease {background: #fdecea; border-left: 6px solid #c62828;}
      .unsure  {background: #fff8e1; border-left: 6px solid #f9a825;}
      .note {font-size: 0.85rem; color: #555;}
      @media (max-width: 640px) { .verdict h2 {font-size: 1.3rem;} }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the model (first run only)...")
def load_model():
    """Load the fine-tuned MobileNetV3 checkpoint from the Hugging Face Hub."""
    path = None
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=HF_MODEL_FILENAME)
    except Exception:
        import os
        if os.path.exists(LOCAL_FALLBACK):
            path = LOCAL_FALLBACK
    if path is None:
        return None, None

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_mobilenet(num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("img_size", IMG_SIZE)


def preprocess(image: Image.Image, img_size: int) -> torch.Tensor:
    tf = transforms.Compose([
        transforms.Resize(img_size + 32),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tf(image).unsqueeze(0)


def leaf_visible_fraction(image: Image.Image) -> float:
    """Share of the frame that looks like foliage (saturated, not too dark)."""
    import numpy as np
    a = np.asarray(image.convert("HSV"), dtype=np.float32) / 255.0
    return float(((a[..., 1] > 0.25) & (a[..., 2] > 0.18)).mean())


def read_image(raw: bytes):
    """Return (image, error_message). Validates the upload before it reaches the model."""
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        return None, f"That file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller photo."
    try:
        image = Image.open(io.BytesIO(raw))
        image.verify()
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None, ("That file could not be opened as an image. "
                      "Please upload a JPG, PNG or WEBP photo.")
    if min(image.size) < MIN_SIDE:
        return None, (f"The photo is too small ({image.size[0]}x{image.size[1]}). "
                      "Please upload an image at least 64 pixels wide and tall.")
    return image, None


def verdict_html(title: str, subtitle: str, css: str) -> str:
    return f'<div class="verdict {css}"><h2>{title}</h2><p>{subtitle}</p></div>'


st.title("Bean Leaf Doctor")
st.write(
    "Take a clear photo of a single bean leaf and this tool will tell you whether it looks "
    "**healthy**, has **angular leaf spot**, or has **bean rust**."
)
st.caption("Built for smallholder bean farmers and extension workers in Uganda.")

model, img_size = load_model()
if model is None:
    st.error(
        "The model could not be loaded. Check your internet connection and reload the page, "
        "or download the model from the Hugging Face Hub repository listed in the README."
    )
    st.stop()

st.divider()

tab_camera, tab_upload = st.tabs(["Take a photo", "Upload a photo"])
image_source = None
with tab_camera:
    shot = st.camera_input("Point the camera at one leaf, filling most of the frame")
with tab_upload:
    uploaded = st.file_uploader("Choose a JPG, PNG or WEBP photo", type=["jpg", "jpeg", "png", "webp"])

if shot is not None:
    image_source = shot
elif uploaded is not None:
    image_source = uploaded

if image_source is not None:
    image, error = read_image(image_source.getvalue())
    if error:
        st.error(error)
        st.stop()

    st.image(image, caption="Your photo", width="stretch")

    coverage = leaf_visible_fraction(image)
    if coverage < 0.12:
        st.warning(
            "Very little leaf is visible in this photo. Move closer so one leaf fills most of "
            "the frame - the result below may be unreliable."
        )

    with st.spinner("Checking the leaf..."):
        with torch.no_grad():
            probs = F.softmax(model(preprocess(image, img_size)), dim=1)[0].numpy()

    top = int(probs.argmax())
    confidence = float(probs[top])
    label = CLASS_NAMES[top]

    if confidence < UNCERTAIN_BELOW:
        st.markdown(
            verdict_html(
                "Not sure about this one",
                f"The model's best guess is {DISPLAY_NAMES[label]} "
                f"({confidence:.0%} confidence), which is too low to trust. "
                "Try again with a sharp, well-lit close-up of a single leaf.",
                "unsure",
            ),
            unsafe_allow_html=True,
        )
    elif label == "healthy":
        st.markdown(
            verdict_html(
                f"Healthy leaf ({confidence:.0%} confidence)",
                "No disease was detected. Keep monitoring your field.",
                "healthy",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            verdict_html(
                f"Possible {DISPLAY_NAMES[label]} ({confidence:.0%} confidence)",
                "Signs of disease were detected in this photo. Check the advice below.",
                "disease",
            ),
            unsafe_allow_html=True,
        )

    st.subheader("What to do")
    st.write(ADVICE[label])

    st.subheader("How sure is the model?")
    for i in sorted(range(len(CLASS_NAMES)), key=lambda k: -probs[k]):
        st.progress(float(probs[i]), text=f"{DISPLAY_NAMES[CLASS_NAMES[i]]}: {probs[i]:.0%}")

    st.divider()
    st.info(
        "This is a screening aid, not a diagnosis. If the leaf looks badly affected, or if "
        "many plants are affected, contact your extension officer before spending money on "
        "chemicals. The model was trained on photos from a limited number of fields in Uganda "
        "and may be less accurate on other varieties, phone cameras or lighting conditions."
    )

with st.expander("About this tool"):
    st.markdown(
        """
        **Model:** MobileNetV3-Small pre-trained on ImageNet and fine-tuned on the
        [Makerere AI Lab beans dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
        (1,034 training / 133 validation / 128 test images).

        **Classes:** angular leaf spot, bean rust, healthy.

        Test-set performance, confusion matrix and error analysis are in the project README.

        **Privacy:** photos are processed in memory for the prediction and are not stored.
        """
    )
