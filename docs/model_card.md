# Bean Leaf Doctor — model card

MobileNetV3-Small fine-tuned to classify photos of bean leaves as **angular leaf spot**,
**bean rust** or **healthy**.

## Training data

[Makerere AI Lab beans dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
(MIT licence): 1,034 train / 133 validation / 128 test images photographed in Uganda.
Official splits are used as published. Training augmentation: random resized crop,
flips, ±20° rotation, colour jitter.

## Training procedure

1. ImageNet-pretrained MobileNetV3-Small, classifier replaced with a 3-way head.
2. Stage 1: features frozen, head trained for 8 epochs (AdamW, lr 1e-3, cosine decay).
3. Stage 2: last feature blocks unfrozen, fine-tuned 6 epochs (AdamW, lr 2e-4).
4. Input: RGB, `Resize(256)` then `CenterCrop(224)`, ImageNet normalisation.
5. Checkpoint selected by validation macro F1.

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

Evaluation metrics and error analysis are in the GitHub repository:
https://github.com/nattabijoanitah/bean-leaf-disease-detection
