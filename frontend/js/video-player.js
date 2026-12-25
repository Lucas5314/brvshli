const VideoPlayer = {
  frameCanvas: document.getElementById("frameCanvas"),
  maskCanvas: document.getElementById("maskCanvas"),
  pointsCanvas: document.getElementById("pointsCanvas"),
  emptyState: document.getElementById("emptyState"),
  currentWidth: 0,
  currentHeight: 0,

  async renderFrame(frameUrl) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = ApiClient.url(frameUrl);
    });
    this.currentWidth = img.naturalWidth;
    this.currentHeight = img.naturalHeight;
    for (const c of [this.frameCanvas, this.maskCanvas, this.pointsCanvas]) {
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
    }
    const ctx = this.frameCanvas.getContext("2d");
    ctx.clearRect(0, 0, img.naturalWidth, img.naturalHeight);
    ctx.drawImage(img, 0, 0);
    this.emptyState.style.display = "none";
  },

  async renderMask(maskUrl, colorHex = "#00e5a3", visible = true) {
    const ctx = this.maskCanvas.getContext("2d");
    ctx.clearRect(0, 0, this.maskCanvas.width, this.maskCanvas.height);
    if (!visible || !maskUrl) return;

    const sep = maskUrl.includes("?") ? "&" : "?";
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise((resolve) => {
      img.onload = resolve;
      img.onerror = resolve;
      img.src = ApiClient.url(`${maskUrl}${sep}t=${Date.now()}`);
    });
    if (!img.naturalWidth) return;

    ctx.drawImage(img, 0, 0, this.maskCanvas.width, this.maskCanvas.height);
    const imgData = ctx.getImageData(0, 0, this.maskCanvas.width, this.maskCanvas.height);
    const d = imgData.data;
    const r = parseInt(colorHex.slice(1, 3), 16);
    const g = parseInt(colorHex.slice(3, 5), 16);
    const b = parseInt(colorHex.slice(5, 7), 16);
    for (let i = 0; i < d.length; i += 4) {
      const val = d[i];
      d[i] = r;
      d[i + 1] = g;
      d[i + 2] = b;
      d[i + 3] = val > 127 ? 110 : 0;
    }
    ctx.putImageData(imgData, 0, 0);
  },

  renderPoints(points = []) {
    const ctx = this.pointsCanvas.getContext("2d");
    ctx.clearRect(0, 0, this.pointsCanvas.width, this.pointsCanvas.height);
    for (const p of points) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, Math.max(5, this.currentWidth / 160), 0, Math.PI * 2);
      ctx.fillStyle = p.label === 1 ? "#00e5a3" : "#ff5c72";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  },
};
