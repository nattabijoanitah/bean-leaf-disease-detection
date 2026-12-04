# Video presentation outline (12–14 minutes)

Both members must appear. Record at 1080p, upload to YouTube as **unlisted**, and set the
link to "anyone with the link". Keep the live demo recorded in one take.

| Time | Speaker | Content |
|------|---------|---------|
| 0:00–1:30 | Joanitah | **Problem.** Smallholder bean farmers in Uganda lose harvest because leaf disease is identified late. Introduce the two diseases (angular leaf spot, bean rust) and the healthy class. State the goal: a phone-friendly web app that screens one leaf photo. Mention who it helps: farmers and extension workers. |
| 1:30–3:00 | Joanitah | **Data.** Makerere AI Lab beans dataset on Hugging Face, CC BY 4.0, 1,034/133/128 images at 500×500, collected in Uganda. Official splits kept. Show the sample grid and class counts. |
| 3:00–5:00 | Joanitah | **EDA insights.** (1) classes are balanced; (2) all photos 500×500; (3) healthy leaves are brighter and greener, rust darkest — colour is a possible shortcut; (4) rust photos show less leaf area — framing shortcut; (5) only 2 near-duplicates between train and test. Explain why this matters for responsible use. |
| 5:00–7:30 | Rahmah | **Models and training.** Baseline: 1.2M-parameter CNN from scratch at 112px, 12 epochs. Strong model: MobileNetV3-Small, ImageNet pretrained, two-stage fine-tune at 224px (frozen head 8 epochs, last blocks 6 epochs). Same train/validation split, checkpoint picked on validation macro F1. Explain transfer learning in one sentence each. |
| 7:30–10:00 | Rahmah | **Results.** Show the comparison table (accuracy, macro F1, per-class F1, latency) and both confusion matrices. Show the error gallery and explain causes: early-stage lesions that look like healthy mottling, and shadow/lighting differences. Discuss the safety metric: how often a diseased leaf is called healthy. |
| 10:00–12:00 | Rahmah (driving), Joanitah (narration) | **Live demo.** Open the hosted app on a phone (screen mirror) and on a laptop. Upload a healthy leaf, then a rust leaf, then a blurry/irrelevant image to show the invalid/uncertain message. Point out the confidence bars and the advice text. |
| 12:00–13:30 | Joanitah | **Responsible use and limitations.** Who is harmed by mistakes: a farmer who sprays unnecessarily, or skips treatment after a false "healthy". Bias: one Ugandan dataset, colour/framing confounds, three classes only, small test set. Mitigations: confidence threshold, "not a diagnosis" message, advising contact with extension officers. |
| 13:30–14:00 | Both | **Improvements and close.** More fields/phones, lesion segmentation, offline model, more diseases, farmer feedback loop. Links: GitHub repo, app, HF model. Thank the examiner. |

## Demo checklist before recording

- [ ] App opens in an incognito window (no login requested).
- [ ] Phone browser test done (portrait mode, uploaded from gallery).
- [ ] Three demo images ready: healthy, rust, invalid (e.g. a text document).
- [ ] Confusion matrices and comparison table open in a second tab.
