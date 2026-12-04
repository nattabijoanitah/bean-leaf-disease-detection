const CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"];
const DISPLAY = {
  angular_leaf_spot: "Angular Leaf Spot",
  bean_rust: "Bean Rust",
  healthy: "Healthy",
};
const ADVICE = {
  angular_leaf_spot:
    "Angular leaf spot is a fungal disease. Remove and burn badly infected leaves, avoid " +
    "working in the field when leaves are wet, and space plants so air moves between them. " +
    "Ask your extension officer about a recommended fungicide.",
  bean_rust:
    "Bean rust is a fungal disease spread by wind and rain splash. Remove infected leaves " +
    "early, avoid overhead watering, and rotate beans with other crops next season. " +
    "Ask your extension officer about a recommended fungicide.",
  healthy:
    "No disease was detected in this photo. Keep monitoring your field, weed regularly and " +
    "keep following good agronomic practices.",
};

const MAX_MB = 10;
const MIN_SIDE = 64;
const SIZE = 224;
const RESIZE = 256;
const UNCERTAIN_BELOW = 0.55;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const MODEL_URL = "beanleaf_mobilenetv3.onnx";

const el = (id) => document.getElementById(id);
const statusEl = el("status");
const errorEl = el("error");
const resultEl = el("result");
const pickerEl = el("picker");

let session = null;
let currentUrl = null;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1;

function setStatus(text, ready) {
  statusEl.textContent = text;
  statusEl.classList.toggle("ready", !!ready);
}

function showError(message) {
  errorEl.textContent = message;
  errorEl.hidden = false;
}

function clearError() {
  errorEl.textContent = "";
  errorEl.hidden = true;
}

async function loadModel() {
  try {
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });
    setStatus("Model ready. Add a photo to check a leaf.", true);
  } catch (err) {
    setStatus("");
    showError(
      "The model could not be loaded. Check your internet connection and reload the page."
    );
  }
}

function toCanvas(bitmap) {
  const scale = RESIZE / Math.min(bitmap.width, bitmap.height);
  const w = Math.max(RESIZE, Math.round(bitmap.width * scale));
  const h = Math.max(RESIZE, Math.round(bitmap.height * scale));

  const stage = document.createElement("canvas");
  stage.width = w;
  stage.height = h;
  const sctx = stage.getContext("2d");
  sctx.imageSmoothingEnabled = true;
  sctx.imageSmoothingQuality = "high";
  sctx.drawImage(bitmap, 0, 0, w, h);

  const crop = document.createElement("canvas");
  crop.width = SIZE;
  crop.height = SIZE;
  const cctx = crop.getContext("2d");
  cctx.imageSmoothingEnabled = true;
  cctx.imageSmoothingQuality = "high";
  cctx.drawImage(stage, Math.round((w - SIZE) / 2), Math.round((h - SIZE) / 2), SIZE, SIZE, 0, 0, SIZE, SIZE);
  return crop;
}

function toTensor(canvas) {
  const data = canvas.getContext("2d").getImageData(0, 0, SIZE, SIZE).data;
  const plane = SIZE * SIZE;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * plane + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return new ort.Tensor("float32", out, [1, 3, SIZE, SIZE]);
}

function leafCoverage(bitmap) {
  const side = 96;
  const scale = Math.min(1, side / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * scale));
  const h = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h).data;
  let hits = 0;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    const sat = mx === 0 ? 0 : (mx - mn) / mx;
    if (sat > 0.25 && mx > 0.18) hits++;
  }
  return hits / (w * h);
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

function renderBars(probs) {
  const host = el("bars");
  host.innerHTML = "";
  const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]);
  order.forEach((i, rank) => {
    const pct = Math.round(probs[i] * 100);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML =
      '<div class="bar-label"><span>' + DISPLAY[CLASS_NAMES[i]] + "</span><span>" + pct + "%</span></div>" +
      '<div class="bar-track"><div class="bar-fill' + (rank === 0 ? " top" : "") +
      '" style="width:' + pct + '%"></div></div>';
    host.appendChild(row);
  });
}

function showVerdict(label, confidence) {
  const box = el("verdict");
  const title = el("verdict-title");
  const sub = el("verdict-sub");
  box.className = "verdict";
  if (confidence < UNCERTAIN_BELOW) {
    box.classList.add("unsure");
    title.textContent = "Not sure about this one";
    sub.textContent =
      "The model's best guess is " + DISPLAY[label] + " (" + Math.round(confidence * 100) +
      "% confidence), which is too low to trust. Try again with a sharp, well-lit close-up of a single leaf.";
  } else if (label === "healthy") {
    box.classList.add("healthy");
    title.textContent = "Healthy leaf (" + Math.round(confidence * 100) + "% confidence)";
    sub.textContent = "No disease was detected. Keep monitoring your field.";
  } else {
    box.classList.add("disease");
    title.textContent =
      "Possible " + DISPLAY[label] + " (" + Math.round(confidence * 100) + "% confidence)";
    sub.textContent = "Signs of disease were detected in this photo. Check the advice below.";
  }
}

async function handleFile(file) {
  clearError();
  if (!file) return;

  if (file.size > MAX_MB * 1024 * 1024) {
    showError("That file is larger than " + MAX_MB + " MB. Please upload a smaller photo.");
    return;
  }

  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch (err) {
    showError("That file could not be opened as an image. Please upload a JPG, PNG or WEBP photo.");
    return;
  }

  if (Math.min(bitmap.width, bitmap.height) < MIN_SIDE) {
    showError(
      "The photo is too small (" + bitmap.width + "x" + bitmap.height +
      "). Please upload an image at least 64 pixels wide and tall."
    );
    bitmap.close();
    return;
  }

  if (!session) {
    showError("The model is still loading. Wait a moment and try again.");
    return;
  }

  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl = URL.createObjectURL(file);
  el("preview").src = currentUrl;

  const tensor = toTensor(toCanvas(bitmap));
  const coverage = leafCoverage(bitmap);
  bitmap.close();

  setStatus("Checking the leaf\u2026");
  let probs;
  try {
    const out = await session.run({ input: tensor });
    probs = softmax(Array.from(out.logits.data));
  } catch (err) {
    setStatus("Model ready. Add a photo to check a leaf.", true);
    showError("Something went wrong while checking this photo. Please try again.");
    return;
  }

  const top = probs.indexOf(Math.max(...probs));
  const label = CLASS_NAMES[top];

  pickerEl.hidden = true;
  resultEl.hidden = false;
  el("coverage-warning").hidden = coverage >= 0.12;

  showVerdict(label, probs[top]);
  el("advice").textContent = ADVICE[label];
  renderBars(probs);
  setStatus("Model ready. Add a photo to check a leaf.", true);
}

el("btn-camera").addEventListener("click", () => el("file-camera").click());
el("btn-upload").addEventListener("click", () => el("file-upload").click());
el("file-camera").addEventListener("change", (e) => {
  handleFile(e.target.files[0]);
  e.target.value = "";
});
el("file-upload").addEventListener("change", (e) => {
  handleFile(e.target.files[0]);
  e.target.value = "";
});
el("btn-reset").addEventListener("click", () => {
  resultEl.hidden = true;
  pickerEl.hidden = false;
  clearError();
});

loadModel();
