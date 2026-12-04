window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

// Material'ın anlık gezinmesiyle uyumlu: her sayfa geçişinde matematiği yeniden diz.
if (typeof document$ !== "undefined") {
  document$.subscribe(() => {
    // İlk yüklemede MathJax henüz hazır olmayabilir; kendi otomatik dizgisi devralır.
    if (!window.MathJax || !MathJax.startup) return;
    MathJax.startup.output.clearCache();
    MathJax.typesetClear();
    MathJax.texReset();
    MathJax.typesetPromise();
  });
}
