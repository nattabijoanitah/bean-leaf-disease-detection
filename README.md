# Bean Leaf Doctor

**A phone-friendly screening tool that tells Ugandan bean farmers whether a leaf is healthy,
has angular leaf spot, or has bean rust.**

- **Hosted app:** https://nattly-bean-leaf-doctor.static.hf.space
- **Model on Hugging Face:** https://huggingface.co/nattly/bean-leaf-mobilenetv3
- **Authors:** Nattabi Joanitah and Namugwanya Rahmah

---

## 1. Problem

Smallholder bean farmers in Uganda often cannot identify leaf disease early. By the time the
symptoms are obvious the infection has spread, and farmers either lose part of the harvest or
spray the wrong chemical. Extension workers are too few to visit every field.

We build an image classifier that takes **one photo of a bean leaf** and returns one of three
labels — *angular leaf spot*, *bean rust* or *healthy* — with a confidence score, plain-language
advice and a reminder that it is a screening aid, not a diagnosis. It is deployed as a web app
that works on a basic Android phone.

## 2. Data

| | |
|---|---|
| Source | [AI-Lab-Makerere/beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans) on Hugging Face |
| Licence | MIT |
| Content | 1,034 train / 133 validation / 128 test images, 500x500 RGB, photographed in Uganda |
| Classes | `angular_leaf_spot` (345/44/43), `bean_rust` (348/45/43), `healthy` (341/44/42) |

We use the **official splits unchanged**. They were collected from different fields, so the test
set measures how the model behaves on new farms rather than on photos from the same field. No
images had to be removed: all 1,295 decode correctly.

Preparation: RGB conversion, resize for each model (112px baseline, `Resize(256)+CenterCrop(224)`
for transfer), ImageNet normalisation. Training augmentation: random resized crop (65–100%),
horizontal/vertical flips, ±20° rotation and mild colour jitter.

### Exploratory data analysis

`notebooks/01_eda.ipynb` (executed with outputs):

![Samples per class](outputs/figures/eda_samples.png)

![Colour statistics per class](outputs/figures/eda_colour_features.png)

| Insight | Why it matters |
|---|---|
| Classes are balanced (341–348 per class in train) | Accuracy and macro F1 agree; no resampling needed. The 128-image test set is small (~43 per class), so per-class numbers are noisy. |
| Every image is 500x500 | Resolution is a modelling choice, not a cleaning problem. |
| Healthy leaves are brighter (luma 0.51 vs 0.45 for rust) and greenest (green index 0.15 vs 0.08) | Colour/lighting is partly confounded with the label — a shortcut risk. |
| Bean-rust photos show less leaf area (median 0.86 vs 0.92) | Framing (how close the photographer stands) is another shortcut. |
| Only 2 of 128 test images have a near-duplicate in train (8x8 average hash, distance ≤ 4) | No meaningful leakage between splits. |

## 3. Models

Both models see the same train/validation split and are selected by **validation macro F1**; the
test set is touched once, at the end.

| | Baseline | Final model |
|---|---|---|
| Architecture | small CNN from scratch (4 conv blocks, BN, GAP) | MobileNetV3-Small, ImageNet weights |
| Input | 112x112 | 224x224 |
| Parameters | 1,173,987 | 1,520,931 |
| Training | 12 epochs, AdamW, cosine LR 1e-3 | Stage 1: head only, 6 epochs, lr 1e-3. Stage 2: last 4 blocks unfrozen, 5 epochs, lr 2e-4 |
| Loss | class-weighted cross-entropy | class-weighted cross-entropy |
| Best val macro F1 | 0.872 | 0.963 |
| Training time (CPU) | 7.7 min | 2.1 min |

Cross-entropy class weights are used in both models. With near-equal class counts the weights are
close to 1 and simply guard against the small imbalance in the training split.

Why transfer learning: 1,034 images is far too few to learn leaf textures from scratch. A network
that already recognises edges and textures from ImageNet only needs to learn the lesion patterns,
which is why it wins with ~2 minutes of fine-tuning.

## 4. Results (held-out test set, 128 images)

| Model | Accuracy | Macro F1 | ALS F1 | Rust F1 | Healthy F1 | Diseased leaves called healthy | Latency (CPU) |
|---|---|---|---|---|---|---|---|
| Small CNN (baseline) | 0.805 | 0.799 | 0.860 | 0.693 | 0.842 | 13 of 86 (15.1%) | 8 ms |
| **MobileNetV3-Small** | **0.883** | **0.882** | 0.848 | 0.810 | 0.988 | **1 of 86 (1.2%)** | 10 ms |

![Confusion matrix - MobileNetV3](outputs/figures/confusion_mobilenetv3.png)
![Confusion matrix - baseline](outputs/figures/confusion_baseline_cnn.png)
![Training curves](outputs/figures/training_curves.png)

**Where the model fails.** Almost every error is a confusion between the two diseases: 10 of 43
rust leaves are called angular leaf spot, 4 angular-leaf-spot leaves are called rust, and one rust
leaf is called healthy. The healthy class is never confused with either disease (42/42).

![Test errors](outputs/figures/error_examples.png)

Likely causes, checked by eye against the error gallery:

1. **Genuinely similar symptoms.** Early angular leaf spot and rust both appear as small brown
   spots; the two diseases differ mainly in lesion shape and where they sit on the leaf, which is
   hard to see at 224px when the whole plant fills the frame.
2. **Confident mistakes.** Some rust leaves are called angular leaf spot at 92–95% confidence, so
   a confidence threshold alone would not catch them. The app's advice for both diseases
   (remove infected leaves, avoid overhead watering, consult an extension officer) is deliberately
   similar, so a mix-up between them does not change the farmer's immediate action much.
3. **Field shift.** Validation macro F1 is 0.963 but test is 0.882. The test fields differ from
   the training fields (different soil, lighting, growth stage), so the gap is the cost of
   generalising to new farms — the honest number to quote is the test one.
4. **Framing.** Some errors are photos of whole plants rather than a single leaf, which the
   dataset never really teaches the model to handle.

## 5. Responsible use

**Who could be harmed.** A farmer who trusts a wrong answer: a *healthy* verdict on a diseased
leaf (1.2% of diseased test leaves) delays treatment and can cost part of the harvest; a *disease*
verdict on a healthy leaf wastes money on fungicide and exposes the farmer to unnecessary
chemicals. Because both treatment paths for the two diseases are similar, the most dangerous
error is disease → healthy, which is why we track it explicitly above.

**Bias in the data.**

- One country, one implementing partner, a limited number of fields and phone cameras. Accuracy
  on other varieties, regions or newer phones is unknown.
- Colour and brightness differ systematically by class, and rust photos are framed differently
  from the others, so part of the 88% could come from capture conditions rather than symptoms.
- Hands, blue gloves and similar backgrounds appear in many photos; the model may use them.
- Only three classes. Other diseases (anthracnose, bacterial blight) and pest damage are out of
  scope and will be forced into one of the three labels.

**Mitigations built into the app.** The verdict is labelled "possible", confidence is shown, a
low-confidence answer (<55%) becomes "Not sure about this one", a photo with almost no leaf
triggers a warning, and every result carries a "screening aid, not a diagnosis — contact your
extension officer" message. Photos are processed in memory and not stored.

## 6. The application

The hosted app is a **static site with client-side inference**: MobileNetV3 is exported to ONNX
and runs in the browser with ONNX Runtime Web (WASM), so the photo never leaves the phone and the
demo needs no server. It accepts a camera photo or an upload, validates it (file type, size,
minimum dimensions, image decodability), shows the prediction with a plain-language verdict,
advice, and the three class probabilities. The layout is single-column with a 720px maximum
width, so it stacks cleanly on phone screens. The first visit downloads the ~6 MB model.

`app.py` is the same interface in Streamlit (torch on the server) for local use; `space/` holds
the static front end.

![App result screen](docs/app_screenshot.png)

## 7. Running the project

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. EDA (optional; figures are already in outputs/figures)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# 2. Training (downloads the dataset on first run)
cd src
python train_baseline.py --epochs 12 --img-size 112 --batch-size 48
python train_transfer.py --head-epochs 6 --ft-epochs 5

# 3. Evaluation -> outputs/metrics.json + figures
python evaluate.py

# 4. Export ONNX for the browser demo
cd ..
python src/export_onnx.py

# 5. Run the app locally (Streamlit)
streamlit run app.py
```

The app downloads the trained weights from the Hugging Face Hub
(`nattly/bean-leaf-mobilenetv3`). To publish a new model or the static Space:

```bash
export HF_TOKEN=hf_...          # write token, never commit it
python src/publish_hf.py model
python src/publish_hf.py space
```

### Repository layout

```
app.py                     Streamlit application for local use
space/                     static app deployed to Hugging Face Spaces (ONNX in the browser)
src/config.py              paths, class names, advice text
src/data.py                dataset loading, transforms, dataloaders
src/models.py              SmallCNN and MobileNetV3 builders
src/engine.py              training/evaluation loops
src/train_baseline.py      baseline training
src/train_transfer.py      two-stage MobileNetV3 fine-tuning
src/evaluate.py            test metrics, confusion matrices, error gallery
src/export_onnx.py         export the trained model to ONNX and verify it
src/publish_hf.py          upload model / deploy the static Space
notebooks/01_eda.ipynb     exploratory analysis (executed)
outputs/figures/           EDA, confusion matrices, curves, errors
docs/model_card.md         Hugging Face model card
docs/presentation_outline.md  timed two-speaker outline for the video
docs/presentation.pptx     the 12-slide deck used in the presentation
```

Trained weights are **not** committed; `outputs/models/*.pt` is git-ignored.

## 8. Limitations and improvements

- **Small, single-region dataset.** Mitigation: collect photos from more districts and phone
  models; the app's confidence threshold is a stop-gap, not a fix.
- **Rust vs angular leaf spot** is the bottleneck. Grad-CAM or lesion segmentation could force
  the model to look at lesions instead of leaf colour, and a dedicated two-stage "disease vs
  healthy, then which disease" design would put the decision where the harm is.
- **Colour/framing shortcuts.** Train with stronger colour jitter, grayscale dropout and random
  zoom-out to break the correlation between framing and label.
- **Only three classes.** Add anthracnose and pest damage, or return "unknown".
- **Offline use.** Inference already runs on the device in the browser demo, but the model and
  runtime are downloaded on first visit. Packaging them into an Android app (TFLite/ONNX) would
  make it work with no data at all, which matters in rural areas.
- **No field evaluation yet.** Accuracy on real farmer photos is unknown; a small pilot with
  extension workers would be the next step.

## 9. Contributions

| Member | Contribution |
|---|---|
| Nattabi Joanitah | Problem framing, dataset setup and EDA notebook, repository and deployment (Hugging Face model, Space), app UI and validation, README |
| Namugwanya Rahmah | Model design and training (baseline CNN and MobileNetV3 transfer learning), evaluation protocol, confusion matrices and error analysis, responsible-use analysis |

## 10. Sources

- Dataset: Makerere AI Lab, *beans* — https://huggingface.co/datasets/AI-Lab-Makerere/beans (MIT)
- MobileNetV3: Howard et al., *Searching for MobileNetV3* (2019) — used via
  `torchvision.models.mobilenet_v3_small` with ImageNet weights
- Libraries: PyTorch, torchvision, Hugging Face `datasets` and `huggingface_hub`, scikit-learn,
  Streamlit, matplotlib
- Advice text adapted from general extension guidance on angular leaf spot and bean rust; it is
  not a substitute for local agronomic advice.

Code in this repository was written for this project. Library calls and standard training
recipes (transfer learning with a frozen head, then partial fine-tuning) follow the official
PyTorch/Streamlit documentation.
