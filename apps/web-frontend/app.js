const input = document.getElementById("imageInput");
const inferBtn = document.getElementById("inferBtn");
const message = document.getElementById("message");
const statusEl = document.getElementById("status");
const originalPreview = document.getElementById("originalPreview");
const resultImage = document.getElementById("resultImage");
const elapsed = document.getElementById("elapsed");
const count = document.getElementById("count");
const detectionList = document.getElementById("detectionList");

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
      throw new Error(data.detail || "推理失败");
    }

    if (data.annotated_image_url) {
      resultImage.src = `${data.annotated_image_url}?t=${Date.now()}`;
      resultImage.parentElement.classList.add("has-image");
    }
    elapsed.textContent = `${data.elapsed_ms} ms`;
    renderDetections(data.detections || []);
    setMessage("检测完成");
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
    if (data.ok && data.model) {
      statusEl.textContent = "模型已就绪";
      statusEl.className = "status ok";
    } else {
      statusEl.textContent = "未找到模型";
      statusEl.className = "status bad";
    }
  } catch {
    statusEl.textContent = "后端未连接";
    statusEl.className = "status bad";
  }
}

function renderDetections(detections) {
  count.textContent = `${detections.length} 项`;
  detectionList.innerHTML = "";
  if (!detections.length) {
    detectionList.className = "list empty";
    detectionList.textContent = "暂无检测结果";
    return;
  }

  detectionList.className = "list";
  detections.forEach((det) => {
    const item = document.createElement("div");
    item.className = "item";
    const bbox = det.bbox || {};
    item.innerHTML = `
      <strong>${escapeHtml(det.class_name || String(det.class_id))}</strong>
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

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

