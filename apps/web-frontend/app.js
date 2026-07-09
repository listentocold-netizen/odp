const imageInput = document.getElementById("imageInput");
const folderInput = document.getElementById("folderInput");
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
const singleModeBtn = document.getElementById("singleModeBtn");
const folderModeBtn = document.getElementById("folderModeBtn");
const dropzone = document.querySelector(".dropzone");
const dropTitle = document.querySelector(".drop-title");
const dropSubtitle = document.querySelector(".drop-subtitle");
const batchSummary = document.getElementById("batchSummary");
const batchList = document.getElementById("batchList");

let mode = "single";
let selectedFile = null;
let selectedFiles = [];

checkHealth();
setMode("single");

singleModeBtn.addEventListener("click", () => setMode("single"));
folderModeBtn.addEventListener("click", () => setMode("folder"));

dropzone.addEventListener("click", (event) => {
  event.preventDefault();
  openPicker();
});

dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    openPicker();
  }
});

imageInput.addEventListener("click", (event) => event.stopPropagation());
folderInput.addEventListener("click", (event) => event.stopPropagation());

function openPicker() {
  if (mode === "folder") {
    folderInput.click();
  } else {
    imageInput.click();
  }
}

imageInput.addEventListener("change", () => {
  selectedFile = imageInput.files[0] || null;
  selectedFiles = [];
  inferBtn.disabled = !selectedFile;
  setMessage(selectedFile ? selectedFile.name : "");
  resetResultViews();
  resetBatchViews();

  if (selectedFile) {
    originalPreview.src = URL.createObjectURL(selectedFile);
    originalPreview.parentElement.classList.add("has-image");
  }
});

folderInput.addEventListener("change", () => {
  selectedFile = null;
  selectedFiles = Array.from(folderInput.files || []).filter(isSupportedImage);
  inferBtn.disabled = selectedFiles.length === 0;
  setMessage(selectedFiles.length ? `已选择 ${selectedFiles.length} 张图片` : "未找到支持的图片");
  resetResultViews();
  resetBatchViews();

  if (selectedFiles.length) {
    originalPreview.src = URL.createObjectURL(selectedFiles[0]);
    originalPreview.parentElement.classList.add("has-image");
    batchSummary.textContent = `待检测 ${selectedFiles.length} 张`;
  }
});

inferBtn.addEventListener("click", async () => {
  if (mode === "folder") {
    await inferFolder();
  } else {
    await inferSingle();
  }
});

async function inferSingle() {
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

    renderPrimaryResult(data);
    setMessage(data.message || (data.has_detections ? "检测完成" : "未检测到疑似区域"));
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    inferBtn.disabled = !selectedFile;
  }
}

async function inferFolder() {
  if (!selectedFiles.length) return;
  inferBtn.disabled = true;
  setMessage(`正在批量推理 ${selectedFiles.length} 张图片...`);

  const form = new FormData();
  selectedFiles.forEach((file) => form.append("files", file, file.webkitRelativePath || file.name));

  try {
    const response = await fetch("/api/infer/folder", {
      method: "POST",
      body: form,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(formatApiError(data.detail));
    }

    renderBatchResults(data);
    const firstSuccess = (data.items || []).find((item) => item.success);
    if (firstSuccess) {
      renderPrimaryResult(firstSuccess);
    }
    setMessage(data.message || "批量检测完成");
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    inferBtn.disabled = selectedFiles.length === 0;
  }
}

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

function setMode(nextMode) {
  mode = nextMode;
  selectedFile = null;
  selectedFiles = [];
  imageInput.value = "";
  folderInput.value = "";
  inferBtn.disabled = true;
  resetResultViews();
  resetBatchViews();

  singleModeBtn.classList.toggle("active", mode === "single");
  folderModeBtn.classList.toggle("active", mode === "folder");
  if (mode === "folder") {
    dropTitle.textContent = "选择一个图片文件夹";
    dropSubtitle.textContent = "会检测文件夹内的 JPG、PNG、BMP";
    inferBtn.textContent = "开始批量检测";
    setMessage("");
  } else {
    dropTitle.textContent = "选择一张超声图片";
    dropSubtitle.textContent = "支持 JPG、PNG、BMP";
    inferBtn.textContent = "开始检测";
    setMessage("");
  }
}

function renderPrimaryResult(data) {
  if (data.uploaded_image_url) {
    originalPreview.src = `${data.uploaded_image_url}?t=${Date.now()}`;
    originalPreview.parentElement.classList.add("has-image");
  }
  if (data.annotated_image_url) {
    resultImage.src = `${data.annotated_image_url}?t=${Date.now()}`;
    resultImage.parentElement.classList.add("has-image");
  }
  elapsed.textContent = `${data.elapsed_ms} ms`;
  renderDetections(data.detections || []);
}

function renderBatchResults(data) {
  const items = data.items || [];
  batchSummary.textContent = `${data.processed}/${data.total} 成功 · ${data.with_detections} 张有结果`;
  batchList.innerHTML = "";

  if (!items.length) {
    batchList.className = "batch-list empty";
    batchList.textContent = "没有可显示的批量结果";
    return;
  }

  batchList.className = "batch-list";
  items.forEach((item, index) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = item.success ? "batch-item" : "batch-item failed";
    const statusText = item.success
      ? item.has_detections
        ? `${item.detections.length} 项`
        : "未检测到疑似区域"
      : item.error && item.error.message
        ? item.error.message
        : "失败";
    row.innerHTML = `
      <span>${index + 1}. ${escapeHtml(item.original_filename || "unknown")}</span>
      <strong>${escapeHtml(statusText)}</strong>
    `;
    row.addEventListener("click", () => {
      if (item.success) {
        renderPrimaryResult(item);
        setMessage(item.message || "已切换结果");
      } else {
        setMessage(statusText, true);
      }
    });
    batchList.appendChild(row);
  });
}

function resetResultViews() {
  resultImage.removeAttribute("src");
  resultImage.parentElement.classList.remove("has-image");
  originalPreview.removeAttribute("src");
  originalPreview.parentElement.classList.remove("has-image");
  elapsed.textContent = "";
  renderDetections([]);
}

function resetBatchViews() {
  batchSummary.textContent = mode === "folder" ? "未选择文件夹" : "单张模式";
  batchList.className = "batch-list empty";
  batchList.textContent = mode === "folder"
    ? "选择文件夹后显示每张图片的检测结果"
    : "单张模式下不显示批量结果";
}

function isSupportedImage(file) {
  return [".jpg", ".jpeg", ".png", ".bmp"].some((suffix) =>
    file.name.toLowerCase().endsWith(suffix),
  );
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
