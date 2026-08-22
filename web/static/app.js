const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const fileChip = document.getElementById("fileChip");
const fileChipName = document.getElementById("fileChipName");
const fileChipSize = document.getElementById("fileChipSize");
const fileChipRemove = document.getElementById("fileChipRemove");

const uploadBtn = document.getElementById("uploadBtn");
const uploadBtnSpinner = uploadBtn.querySelector(".btn-spinner");
const uploadBtnLabel = uploadBtn.querySelector(".btn-label");
const cancelBtn = document.getElementById("cancelBtn");

const progressCard = document.getElementById("progressCard");
const progressFill = document.getElementById("progressFill");
const statusText = document.getElementById("statusText");
const stepper = document.getElementById("stepper");
const stepEls = Array.from(stepper.querySelectorAll(".step"));

const resultCard = document.getElementById("resultCard");
const tabOutput = document.getElementById("tabOutput");
const bpmText = document.getElementById("bpmText");
const copyBtn = document.getElementById("copyBtn");
const downloadTxtBtn = document.getElementById("downloadTxtBtn");
const downloadGpBtn = document.getElementById("downloadGpBtn");
const restartBtn = document.getElementById("restartBtn");
const previewPlayer = document.getElementById("previewPlayer");
const previewAudio = document.getElementById("previewAudio");

const toastStack = document.getElementById("toastStack");

let currentJobId = null;
let pollTimer = null;
let selectedFile = null;

// ---------------- Toasts ----------------
function toast(message, type = "error") {
  const el = document.createElement("div");
  el.className = `toast ${type === "success" ? "success" : ""}`;
  el.innerHTML = `<span>${type === "success" ? "✅" : "⚠️"}</span><span>${escapeHtml(message)}</span><button class="toast-close">✕</button>`;
  el.querySelector(".toast-close").onclick = () => el.remove();
  toastStack.appendChild(el);
  setTimeout(() => el.remove(), 7000);
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// ---------------- File selection ----------------
function formatSize(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} КБ`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
}

function selectFile(file) {
  selectedFile = file;
  fileChipName.textContent = file.name;
  fileChipSize.textContent = formatSize(file.size);
  fileChip.hidden = false;
  dropzone.hidden = true;
  uploadBtn.disabled = false;
}

function clearFile() {
  selectedFile = null;
  fileInput.value = "";
  fileChip.hidden = true;
  dropzone.hidden = false;
  uploadBtn.disabled = true;
}

dropzone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) selectFile(fileInput.files[0]);
});

fileChipRemove.addEventListener("click", clearFile);

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});

["dragleave", "dragend"].forEach((evt) => {
  dropzone.addEventListener(evt, () => dropzone.classList.remove("dragover"));
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) selectFile(file);
});

// ---------------- Upload / polling ----------------
uploadBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  resetResultUI();
  progressCard.hidden = false;
  cancelBtn.hidden = false;
  setUploading(true);
  setStepper(0, "active");
  statusText.textContent = "Загружаем файл на сервер...";
  progressFill.style.width = "4%";

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/api/jobs", { method: "POST", body: formData });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Ошибка сервера (${res.status})`);
    }
    const data = await res.json();
    currentJobId = data.job_id;
    pollTimer = setInterval(pollJob, 1000);
  } catch (err) {
    toast(err.message);
    progressCard.hidden = true;
    finishUI();
  }
});

cancelBtn.addEventListener("click", async () => {
  if (!currentJobId) return;
  cancelBtn.disabled = true;
  statusText.textContent = "Отменяем...";
  try {
    await fetch(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
  } catch (err) {
    // статус всё равно подтянется через поллинг
  }
});

async function pollJob() {
  if (!currentJobId) return;
  try {
    const res = await fetch(`/api/jobs/${currentJobId}`);
    if (!res.ok) throw new Error(`Задача не найдена (${res.status})`);
    const job = await res.json();
    applyProgress(job);

    if (job.status === "done") {
      stopPolling();
      showResult(job);
      finishUI();
    } else if (job.status === "error") {
      stopPolling();
      setStepperError();
      toast(job.error || "Неизвестная ошибка при обработке.");
      finishUI();
    }
  } catch (err) {
    stopPolling();
    toast(err.message);
    finishUI();
  }
}

function applyProgress(job) {
  const total = job.total_steps || 4;
  const pct = Math.max(4, Math.min(100, Math.round((job.step / total) * 100)));
  progressFill.style.width = `${pct}%`;
  statusText.textContent = job.message || "Обработка...";
  setStepper(job.step, job.status === "done" ? "done" : "active");
}

function setStepper(currentStep, modeForCurrent) {
  stepEls.forEach((el, idx) => {
    const n = idx + 1;
    el.classList.remove("active", "done", "error");
    const isPastOrDone = n < currentStep || (n === currentStep && modeForCurrent === "done");
    if (isPastOrDone) {
      el.classList.add("done");
    } else if (n === currentStep) {
      el.classList.add("active");
    }
  });
}

function setStepperError() {
  const activeIdx = stepEls.findIndex((el) => el.classList.contains("active"));
  const idx = activeIdx === -1 ? 0 : activeIdx;
  stepEls[idx].classList.remove("active");
  stepEls[idx].classList.add("error");
}

function showResult(job) {
  resultCard.hidden = false;
  tabOutput.textContent = job.tab_text || "";
  bpmText.textContent = job.bpm ? `~${job.bpm} BPM` : "";
  toast("Табулатура готова!", "success");

  downloadTxtBtn.onclick = () => {
    window.location.href = `/api/jobs/${currentJobId}/download.txt`;
  };

  if (job.gp5_available) {
    downloadGpBtn.hidden = false;
    downloadGpBtn.onclick = () => {
      window.location.href = `/api/jobs/${currentJobId}/download.gp5`;
    };
  } else {
    downloadGpBtn.hidden = true;
  }

  if (job.preview_available) {
    previewPlayer.hidden = false;
    previewAudio.src = `/api/jobs/${currentJobId}/preview.wav`;
  } else {
    previewPlayer.hidden = true;
    previewAudio.removeAttribute("src");
  }

  resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
}

copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(tabOutput.textContent);
    toast("Табулатура скопирована в буфер обмена.", "success");
  } catch (err) {
    toast("Не удалось скопировать — скопируйте вручную.");
  }
});

restartBtn.addEventListener("click", () => {
  resetResultUI();
  progressCard.hidden = true;
  resultCard.hidden = true;
  previewPlayer.hidden = true;
  previewAudio.pause();
  previewAudio.removeAttribute("src");
  clearFile();
  window.scrollTo({ top: 0, behavior: "smooth" });
});

function setUploading(isUploading) {
  uploadBtn.disabled = isUploading;
  uploadBtnSpinner.hidden = !isUploading;
  uploadBtnLabel.textContent = isUploading ? "Обработка..." : "⚡ Разбить на табы";
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function finishUI() {
  cancelBtn.hidden = true;
  cancelBtn.disabled = false;
  setUploading(false);
  uploadBtn.disabled = !selectedFile;
}

function resetResultUI() {
  currentJobId = null;
  stopPolling();
  setStepper(0);
  progressFill.style.width = "0%";
}
