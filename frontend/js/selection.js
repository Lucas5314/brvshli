const SelectionTool = {
  mode: "positive",

  setMode(mode) {
    this.mode = mode;
    document.querySelectorAll(".tool").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
  },

  canvasToImageCoords(canvas, event) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: Math.max(0, Math.round((event.clientX - rect.left) * scaleX)),
      y: Math.max(0, Math.round((event.clientY - rect.top) * scaleY)),
      label: this.mode === "positive" ? 1 : 0,
    };
  },
};
