window.APP_API_BASE = window.APP_API_BASE || "";

const ApiClient = {
  url(path) {
    return `${window.APP_API_BASE}${path}`;
  },

  async request(path, options = {}) {
    const res = await fetch(this.url(path), options);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        detail = body.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  },

  health() {
    return this.request("/api/health");
  },

  enginesStatus() {
    return this.request("/api/processing/engines");
  },

  pipelineStatus(videoId) {
    return this.request(`/api/processing/${videoId}/status`);
  },

  pipelineState(videoId) {
    return this.request(`/api/processing/${videoId}/pipeline-state`);
  },

  autoRemove(videoId, payload = {}) {
    return this.request(`/api/processing/${videoId}/auto-remove`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  uploadVideo(file) {
    const form = new FormData();
    form.append("file", file);
    return this.request("/api/videos/upload", { method: "POST", body: form });
  },

  extractFrames(videoId, maxFrames = null) {
    return this.request(`/api/frames/${videoId}/extract`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ max_frames: maxFrames }),
    });
  },

  listFrames(videoId) {
    return this.request(`/api/frames/${videoId}`);
  },

  createObject(videoId, label, color) {
    return this.request(`/api/selection/${videoId}/objects`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, color }),
    });
  },

  listObjects(videoId) {
    return this.request(`/api/selection/${videoId}/objects`);
  },

  addPoints(videoId, objectId, frameIndex, points, engine = "grabcut") {
    return this.request(`/api/selection/${videoId}/objects/${objectId}/points`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frame_index: frameIndex,
        points,
        generate_mask: true,
        engine,
      }),
    });
  },

  clearPoints(videoId, objectId, frameIndex) {
    return this.request(`/api/selection/${videoId}/objects/${objectId}/points/${frameIndex}`, {
      method: "DELETE",
    });
  },

  startTracking(videoId, objectIds, seedFrameIndex = null, reverse = false) {
    return this.request(`/api/processing/${videoId}/track`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        object_ids: objectIds,
        seed_frame_index: seedFrameIndex,
        reverse,
      }),
    });
  },

  startDepth(videoId, engine = "depth_anything_v2") {
    return this.request(`/api/processing/${videoId}/depth`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ engine }),
    });
  },

  startMatting(videoId, objectIds, mode = "guided_filter") {
    return this.request(`/api/processing/${videoId}/matting`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ object_ids: objectIds, mode }),
    });
  },

  startTemporal(videoId, objectIds, engine = "farneback") {
    return this.request(`/api/processing/${videoId}/temporal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ object_ids: objectIds, engine }),
    });
  },

  startExport(videoId, objectIds, exportFormat) {
    return this.request(`/api/export/${videoId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        object_ids: objectIds,
        export_format: exportFormat,
        preserve_audio: true,
        feather_radius: 1,
        prefer_matting_masks: true,
      }),
    });
  },

  getJob(jobId) {
    return this.request(`/api/processing/jobs/${jobId}`);
  },
};
