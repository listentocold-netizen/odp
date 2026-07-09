const input = document.getElementById("imageInput");
const inferBtn = document.getElementById("inferBtn");
const message = document.getElementById("message");
const statusEl = document.getElementById("status");
const originalPreview = document.getElementById("originalPreview");
const resultImage = document.getElementById("resultImage");
const elapsed = document.getElementById("elapsed");
const count = document.getElementById("count");
const detectionList = document.getElementById("detectionList");
const modelName = document.getElementById("modelName");
const inferParams = document.getElementById("inferParams");
const classNames = document.getElementById("classNames");

let selectedFile = null;

checkHealth();

input.addEventListener("change", () => {
  selectedFile = input.files[0] || null;
  inferBtn.disabled = !selectedFile;
  setMessage(selectedFile ? selectedFile.name : "");
  resultImage.removeAttribute("src");
  resultImage.parentElement.classList.remove("has-image");
  elapsed.textContent = "";
  renderDetections([]);

  if (selectedFile) {
    originalPreview.src = URL.createObjectURL(selectedFile);
    originalPreview.parentElement.classList.add("has-image");
  }
});

inferBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  inferBtn.disabled = true;
  setMessage("正在推理...");

  const form = new FormData();
  form.append("file", selectedFile);

  try {
    const response = await fetch("/api/infer/image", {
      method: "POST",
      body: form,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(formatApiError(data.detail));
    }

    if (data.annotated_image_url) {
      resultImage.src = `${data.annotated_image_url}?t=${Date.now()}`;
      resultImage.parentElement.classList.add("has-image");
    }
    elapsed.textContent = `${data.elapsed_ms} ms`;
    renderDetections(data.detections || []);
    setMessage(data.detections && data.detections.length ? "检测完成" : "未检测到疑似区域");
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    inferBtn.disabled = !selectedFile;
  }
});

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    renderHealth(data);
    if (data.ok && data.model) {
      statusEl.textContent = "TN5000 模型已就绪";
      statusEl.className = "status ok";
    } else if (data.model && data.class_contract && !data.class_contract.ok) {
      statusEl.textContent = "类别配置异常";
      statusEl.className = "status bad";
    } else {
      statusEl.textContent = "未找到模型";
      statusEl.className = "status bad";
    }
  } catch {
    statusEl.textContent = "后端未连接";
    statusEl.className = "status bad";
  }
}

function formatApiError(detail) {
  if (!detail) return "推理失败";
  if (typeof detail === "string") return detail;
  if (detail.message) return detail.message;
  if (detail.code) return detail.code;
  return "推理失败";
}

function renderHealth(data) {
  modelName.textContent = data.model_name || "-";
  const infer = data.infer || {};
  inferParams.textContent = [
    `conf=${formatValue(infer.conf)}`,
    `iou=${formatValue(infer.iou)}`,
    `imgsz=${formatValue(infer.imgsz)}`,
  ].join(" · ");

  const names = data.dataset && data.dataset.display_names
    ? data.dataset.display_names
    : data.dataset && data.dataset.names
      ? data.dataset.names
      : {};
  const labels = Object.entries(names).map(([id, name]) => `${id}:${name}`);
  classNames.textContent = labels.length ? labels.join(" / ") : "-";
}

function renderDetections(detections) {
  count.textContent = `${detections.length} 项`;
  detectionList.innerHTML = "";
  if (!detections.length) {
    detectionList.className = "list empty";
    detectionList.textContent = "未检测到疑似区域";
    return;
  }

  detectionList.className = "list";
  detections.forEach((det) => {
    const item = document.createElement("div");
    item.className = "item";
    const bbox = det.bbox || {};
    item.innerHTML = `
      <strong>${escapeHtml(det.display_name || det.class_name || String(det.class_id))}</strong>
      <span>${((det.confidence || 0) * 100).toFixed(1)}%</span>
      <span class="bbox">bbox: ${bbox.x1}, ${bbox.y1}, ${bbox.x2}, ${bbox.y2}</span>
    `;
    detectionList.appendChild(item);
  });
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.className = isError ? "message error" : "message";
}

function formatValue(value) {
  return value === undefined || value === null ? "-" : value;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
