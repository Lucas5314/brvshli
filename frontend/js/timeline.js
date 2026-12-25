const Timeline = {
  slider: document.getElementById("frameSlider"),
  counter: document.getElementById("frameCounter"),
  prevBtn: document.getElementById("btnPrevFrame"),
  nextBtn: document.getElementById("btnNextFrame"),

  configure(totalFrames, currentIndex = 1) {
    this.slider.min = 1;
    this.slider.max = Math.max(1, totalFrames);
    this.slider.value = currentIndex;
    const enabled = totalFrames > 0;
    this.slider.disabled = !enabled;
    this.prevBtn.disabled = !enabled;
    this.nextBtn.disabled = !enabled;
    this.counter.textContent = `${totalFrames > 0 ? currentIndex : 0} / ${totalFrames}`;
  },
};
