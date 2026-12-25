const state = {
  videoId: null,
  frames: [],
  currentFrame: 1,
  objects: [],
  selectedObjectId: null,
  showMask: true,
  engines: null,
};

const palette = ["#00e5a3", "#4dabf7", "#ffd43b", "#ff8787", "#b197fc"];

function setProgress(pct, text) {
  document.getElementById("progressBar").style.width = `${Math.max(0, Math.min(100, pct))}%`;
  document.getElementById("progressText").textContent = text;
}

function setPipelineButtonsEnabled(enabled) {
  const ids = [
    "btnAddObject",
    "btnClearPoints",
    "btnAutoRemoveTop",
    "btnAutoRemove",
    "btnTrack",
    "btnDepth",
    "btnMatting",
    "btnTemporal",
    "btnExport",
  ];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el) el.disabled = !enabled;
  }
}

function showPipelineResult(res) {
  const box = document.getElementById("pipelineResult");
  if (!box) return;
  if (!res) {
    box.style.display = "none";
    box.innerHTML = "";
    return;
  }
  const qcInfo =
    typeof res.qc_reprocessed_frames === "number"
      ? `QC: ${res.qc_passed_frames || 0}/${res.exported_frames || 0} OK (${res.qc_reprocessed_frames} corregidos)`
      : `${res.exported_frames || 0} frames`;
  const linkHtml = res.download_url
    ? `<br /><a href="${ApiClient.url(res.download_url)}" target="_blank" style="color:#00e5a3;text-decoration:underline;">Descargar resultado</a>`
    : "";
  const warnHtml =
    res.warnings && res.warnings.length
      ? `<br /><small style="color:#ffd43b;">${res.warnings.join(" | ")}</small>`
      : "";
  box.innerHTML = `${qcInfo}${linkHtml}${warnHtml}`;
  box.style.display = "block";
}

async function pollJob(jobId, onDone) {
  const timer = setInterval(async () => {
    try {
      const job = await ApiClient.getJob(jobId);
      setProgress(job.progress, job.message);
      if (job.status === "completed") {
        clearInterval(timer);
        if (onDone) await onDone(job.result);
      } else if (job.status === "failed") {
        clearInterval(timer);
        setProgress(0, `Error: ${job.error || "desconocido"}`);
      }
    } catch (err) {
      clearInterval(timer);
      setProgress(0, err.message);
    }
  }, 500);
}

function renderObjectsList() {
  const list = document.getElementById("objectsList");
  list.innerHTML = "";
  for (const obj of state.objects) {
    const li = document.createElement("li");
    li.className = `object-item ${obj.object_id === state.selectedObjectId ? "selected" : ""}`;
    li.innerHTML = `<span><span class="swatch" style="background:${obj.color}"></span>${obj.label}</span><small>${obj.object_id}</small>`;
    li.onclick = async () => {
      state.selectedObjectId = obj.object_id;
      renderObjectsList();
      await refreshOverlay();
    };
    list.appendChild(li);
  }
}

async function refreshOverlay() {
  const obj = state.objects.find((o) => o.object_id === state.selectedObjectId);
  if (!obj) {
    VideoPlayer.renderPoints([]);
    await VideoPlayer.renderMask(null, "#00e5a3", false);
    return;
  }
  const pts = obj.points_by_frame[String(state.currentFrame)] || [];
  VideoPlayer.renderPoints(pts);
  const maskUrl = `/api/selection/${state.videoId}/objects/${obj.object_id}/mask/${state.currentFrame}?t=${Date.now()}`;
  await VideoPlayer.renderMask(maskUrl, obj.color, state.showMask);
}

async function showFrame(index) {
  if (!state.frames.length) return;
  const clamped = Math.max(1, Math.min(state.frames.length, index));
  state.currentFrame = clamped;
  Timeline.configure(state.frames.length, clamped);
  await VideoPlayer.renderFrame(state.frames[clamped - 1].url);
  await refreshOverlay();
}

async function runAutoRemove() {
  if (!state.videoId) return;
  if (!state.objects.length) {
    setProgress(0, "Selecciona al menos un objeto en el primer fotograma.");
    return;
  }
  showPipelineResult(null);
  const format = document.getElementById("exportFormat").value;
  const ids = state.objects.map((o) => o.object_id);
  try {
    setProgress(2, "Iniciando pipeline automático fotograma a fotograma...");
    const job = await ApiClient.autoRemove(state.videoId, {
      object_ids: ids,
      seed_frame_index: state.currentFrame,
      export_format: format,
      preserve_audio: true,
      use_depth: true,
      depth_engine: "depth_anything_v2",
      matting_mode: "auto",
      temporal_engine: "auto",
      resume: true,
      allow_flow_fallback: true,
    });
    pollJob(job.job_id, (res) => {
      showPipelineResult(res);
      if (res && res.download_url) {
        window.open(ApiClient.url(res.download_url), "_blank");
      }
      setProgress(
        100,
        `Completado: ${res?.exported_frames || 0} frames (${res?.qc_reprocessed_frames || 0} corregidos en QC).`
      );
    });
  } catch (err) {
    setProgress(0, err.message);
  }
}

async function initStatus() {
  try {
    const [health, engines] = await Promise.all([ApiClient.health(), ApiClient.enginesStatus()]);
    state.engines = engines;
    document.getElementById("engineBadge").textContent = health.ffmpeg ? "FFmpeg OK" : "Sin FFmpeg";
    const list = document.getElementById("enginesList");
    const rows = [
      ...(engines.selection || []),
      engines.tracking,
      ...(Array.isArray(engines.depth) ? engines.depth : [engines.depth]),
      engines.matting,
      ...(Array.isArray(engines.temporal) ? engines.temporal : [engines.temporal]),
    ].filter(Boolean);
    list.innerHTML = rows
      .map(
        (r) =>
          `<li class="engine-item" title="${r.description || ""}"><span>${r.engine}</span><span class="${r.available ? "status-ok" : "status-off"}">${r.available ? "Activo" : "Pendiente"}</span></li>`
      )
      .join("");
  } catch (err) {
    document.getElementById("engineBadge").textContent = "API desconectada";
  }
}

document.getElementById("videoInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  showPipelineResult(null);
  setProgress(20, "Subiendo vídeo...");
  try {
    const meta = await ApiClient.uploadVideo(file);
    state.videoId = meta.video_id;
    state.frames = [];
    state.objects = [];
    state.selectedObjectId = null;
    document.getElementById("videoInfo").textContent =
      `${meta.filename} (${meta.width}x${meta.height}, ${meta.fps.toFixed(2)} fps, ${meta.frame_count} frames)`;
    document.getElementById("btnExtract").disabled = false;
    setPipelineButtonsEnabled(true);
    setProgress(100, "Vídeo importado.");
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("btnExtract").addEventListener("click", async () => {
  if (!state.videoId) return;
  try {
    const job = await ApiClient.extractFrames(state.videoId);
    pollJob(job.job_id, async () => {
      const data = await ApiClient.listFrames(state.videoId);
      state.frames = data.frames;
      if (state.frames.length) {
        await showFrame(1);
      }
    });
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("btnAddObject").addEventListener("click", async () => {
  if (!state.videoId) return;
  const label = `Objeto ${state.objects.length + 1}`;
  const color = palette[state.objects.length % palette.length];
  const obj = await ApiClient.createObject(state.videoId, label, color);
  state.objects.push(obj);
  state.selectedObjectId = obj.object_id;
  renderObjectsList();
});

document.getElementById("btnClearPoints").addEventListener("click", async () => {
  if (!state.videoId || !state.selectedObjectId) return;
  try {
    await ApiClient.clearPoints(state.videoId, state.selectedObjectId, state.currentFrame);
    const obj = state.objects.find((o) => o.object_id === state.selectedObjectId);
    if (obj) delete obj.points_by_frame[String(state.currentFrame)];
    await refreshOverlay();
    setProgress(100, "Puntos y máscara limpiados para este fotograma.");
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("toolPositive").addEventListener("click", () => SelectionTool.setMode("positive"));
document.getElementById("toolNegative").addEventListener("click", () => SelectionTool.setMode("negative"));
document.getElementById("toggleMaskPreview").addEventListener("change", async (e) => {
  state.showMask = e.target.checked;
  await refreshOverlay();
});

document.getElementById("pointsCanvas").addEventListener("click", async (e) => {
  if (!state.videoId || !state.frames.length) return;
  if (!state.selectedObjectId) {
    document.getElementById("btnAddObject").click();
    return;
  }
  const pt = SelectionTool.canvasToImageCoords(e.currentTarget, e);
  const engine = document.getElementById("selectionEngine").value;
  try {
    setProgress(40, `Segmentando con ${engine}...`);
    const res = await ApiClient.addPoints(state.videoId, state.selectedObjectId, state.currentFrame, [pt], engine);
    const obj = state.objects.find((o) => o.object_id === state.selectedObjectId);
    if (obj) obj.points_by_frame[String(state.currentFrame)] = res.points;
    await refreshOverlay();
    setProgress(100, "Máscara actualizada.");
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("btnAutoRemoveTop").addEventListener("click", runAutoRemove);
document.getElementById("btnAutoRemove").addEventListener("click", runAutoRemove);

document.getElementById("btnTrack").addEventListener("click", async () => {
  if (!state.videoId) return;
  try {
    const ids = state.objects.map((o) => o.object_id);
    const job = await ApiClient.startTracking(state.videoId, ids, state.currentFrame);
    pollJob(job.job_id, () => refreshOverlay());
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("btnDepth").addEventListener("click", async () => {
  if (!state.videoId) return;
  try {
    const job = await ApiClient.startDepth(state.videoId, "depth_anything_v2");
    pollJob(job.job_id);
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("btnMatting").addEventListener("click", async () => {
  if (!state.videoId) return;
  try {
    const ids = state.objects.map((o) => o.object_id);
    const mode = state.engines?.matting?.available ? "pymatting" : "guided_filter";
    const job = await ApiClient.startMatting(state.videoId, ids, mode);
    pollJob(job.job_id);
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("btnTemporal").addEventListener("click", async () => {
  if (!state.videoId) return;
  try {
    const ids = state.objects.map((o) => o.object_id);
    const job = await ApiClient.startTemporal(state.videoId, ids, "farneback");
    pollJob(job.job_id, () => refreshOverlay());
  } catch (err) {
    setProgress(0, err.message);
  }
});

document.getElementById("frameSlider").addEventListener("input", (e) => showFrame(Number(e.target.value)));
document.getElementById("btnPrevFrame").addEventListener("click", () => showFrame(state.currentFrame - 1));
document.getElementById("btnNextFrame").addEventListener("click", () => showFrame(state.currentFrame + 1));

document.getElementById("btnExport").addEventListener("click", async () => {
  if (!state.videoId) return;
  const format = document.getElementById("exportFormat").value;
  try {
    const ids = state.objects.map((o) => o.object_id);
    const job = await ApiClient.startExport(state.videoId, ids, format);
    pollJob(job.job_id, (res) => {
      showPipelineResult(res);
      if (res && res.download_url) {
        window.open(ApiClient.url(res.download_url), "_blank");
      }
      setProgress(100, `Exportación completada (${res?.exported_frames || 0} frames).`);
    });
  } catch (err) {
    setProgress(0, err.message);
  }
});

initStatus();
