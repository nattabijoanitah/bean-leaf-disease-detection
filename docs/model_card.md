---
license: mit
language: en
library_name: pytorch
tags:
  - image-classification
  - plant-disease
  - beans
  - mobilenetv3
datasets:
  - AI-Lab-Makerere/beans
metrics:
  - accuracy
  - f1
---

# Bean Leaf Doctor — model card

MobileNetV3-Small fine-tuned to classify photos of bean leaves as **angular leaf spot**,
**bean rust** or **healthy**. Built as an Applied Data Science capstone project.

## Training data

[Makerere AI Lab beans dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
(MIT licence): 1,034 train / 133 validation / 128 test images photographed in Uganda.
Official splits are used as published. Training augmentation: random resized crop
(0.65–1.0), horizontal and vertical flips, ±20° rotation, colour jitter.

## Training procedure

1. ImageNet-pretrained MobileNetV3-Small, classifier replaced with a 3-way head.
2. Stage 1: features frozen, head trained for 6 epochs (AdamW, lr 1e-3, cosine decay).
3. Stage 2: last feature blocks unfrozen, fine-tuned 5 epochs (AdamW, lr 2e-4).
4. Input: RGB, `Resize(256)` then `CenterCrop(224)`, ImageNet normalisation.
5. Class-weighted cross-entropy; checkpoint selected by validation macro F1 (0.963).

## Evaluation (128 held-out test images, new fields)

| Metric | Value |
| --- | --- |
| Accuracy | 88.3% |
| Macro F1 | 0.882 |
| Diseased leaves predicted healthy | 1.2% (1 of 86) |
| Latency per image (CPU) | 10 ms |

Per-class recall: angular leaf spot 0.91, bean rust 0.74, healthy 1.00.
Baseline for comparison (SmallCNN from scratch): 80.5% accuracy, 0.799 macro F1,
15.1% of diseased leaves predicted healthy.

## Intended use

A screening aid for smallholder bean farmers and extension workers. It is **not** a
diagnosis and should not replace an extension officer's field assessment.

## Limitations

* Trained on one Ugandan dataset from a limited number of fields; other varieties, regions,
  phone cameras and lighting conditions may reduce accuracy.
* Only three classes; other diseases and pests (e.g. anthracnose, aphids) are outside scope
  and may be misclassified as one of the three.
* Colour/brightness and framing differ between classes in the dataset, so part of the learned
  signal may be confounded with capture conditions rather than symptoms.
* The wrong labels are sometimes made confidently (69–95%), so a confidence threshold alone
  does not catch every error.

## Links

* Live app: https://nattly-bean-leaf-doctor.static.hf.space (runs this model in the browser
  through ONNX Runtime Web; photo never leaves the device)
* Space page: https://huggingface.co/spaces/nattly/bean-leaf-doctor
* Code, figures and full error analysis:
  https://github.com/nattabijoanitah/bean-leaf-disease-detection

## Citation

Dataset: Makerere AI Lab, *beans* (2020), https://huggingface.co/datasets/AI-Lab-Makerere/beans
