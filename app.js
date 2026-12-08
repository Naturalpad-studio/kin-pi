/**
 * Kin-Pi Project Page Interactions
 * - Hero welcome dance selector + Pause/Play control + prefers-reduced-motion compliance
 * - Viewport-aware auto-playback for the 19 held-out validation motion videos
 * - Sticky header scroll state (IntersectionObserver sentinel)
 * - 19-embodiment validation gallery split filter
 * - Native <dialog closedby="any"> figure lightbox with Safari light-dismiss fallback
 * - One-click BibTeX clipboard copy with accessible polite live-region feedback
 */

(() => {
  // 1. Sticky navbar state via lightweight IntersectionObserver sentinel
  const header = document.querySelector(".site-header");
  const sentinel = document.getElementById("nav-sentinel");
  if (header && sentinel && "IntersectionObserver" in window) {
    const navObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          header.classList.toggle("is-scrolled", !entry.isIntersecting);
        }
      },
      { threshold: 0 }
    );
    navObserver.observe(sentinel);
  }

  // 2. Hero welcome animation: Pause/Play control + prefers-reduced-motion support
  const heroVideo = document.getElementById("hero-dance-video");
  const toggleBtn = document.getElementById("hero-video-toggle");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  const updateToggleLabel = () => {
    if (!heroVideo || !toggleBtn) return;
    const paused = heroVideo.paused;
    const labelEl = toggleBtn.querySelector("[data-label]");
    if (labelEl) {
      labelEl.textContent = paused ? "Play animation" : "Pause animation";
    }
    const pauseIcon = toggleBtn.querySelector("[data-icon='pause']");
    const playIcon = toggleBtn.querySelector("[data-icon='play']");
    if (pauseIcon && playIcon) {
      pauseIcon.hidden = paused;
      playIcon.hidden = !paused;
    }
  };

  if (heroVideo && toggleBtn) {
    const applyReducedMotion = (prefersReduced) => {
      if (prefersReduced) {
        heroVideo.removeAttribute("autoplay");
        heroVideo.pause();
      }
      updateToggleLabel();
    };

    applyReducedMotion(reducedMotion.matches);
    reducedMotion.addEventListener("change", (event) => {
      applyReducedMotion(event.matches);
    });

    heroVideo.addEventListener("play", updateToggleLabel);
    heroVideo.addEventListener("pause", updateToggleLabel);

    toggleBtn.addEventListener("click", () => {
      if (heroVideo.paused) {
        heroVideo.play().catch(() => {});
      } else {
        heroVideo.pause();
      }
    });
  }

  // 3. Compact Hero 10-Dance Welcome Switcher
  const dancePills = Array.from(document.querySelectorAll(".hero-dance-pill"));
  const nextDanceBtn = document.getElementById("hero-next-dance");
  const heroDanceStatus = document.getElementById("hero-dance-status");
  let activeDanceIdx = 0;

  const selectHeroDance = (index, userTriggered = true) => {
    if (!dancePills.length || !heroVideo) return;
    const safeIdx = ((index % dancePills.length) + dancePills.length) % dancePills.length;
    activeDanceIdx = safeIdx;
    const pill = dancePills[safeIdx];
    const { slug, title } = pill.dataset;

    for (const p of dancePills) {
      p.setAttribute("aria-pressed", String(p === pill));
    }

    const wasPlaying = !heroVideo.paused;
    heroVideo.poster = `media/candidates/${slug}.webp`;
    const srcEl = heroVideo.querySelector("source");
    if (srcEl) {
      srcEl.src = `media/candidates/${slug}.mp4`;
    } else {
      heroVideo.src = `media/candidates/${slug}.mp4`;
    }
    heroVideo.load();
    if ((userTriggered ? wasPlaying : true) && !reducedMotion.matches) {
      heroVideo.play().catch(() => {});
    }

    if (heroDanceStatus) {
      heroDanceStatus.innerHTML = "";
      const em = document.createElement("em");
      em.textContent = title;
      heroDanceStatus.append(
        "Trained on 40 humans and 6 robots, zero-shot generalizing to 12 unseen robots · ",
        em
      );
    }
  };

  if (dancePills.length) {
    dancePills.forEach((pill, idx) => {
      pill.addEventListener("click", () => selectHeroDance(idx, true));
    });
    if (nextDanceBtn) {
      nextDanceBtn.addEventListener("click", () => selectHeroDance(activeDanceIdx + 1, true));
    }
    const params = new URLSearchParams(window.location.search);
    const initialSlug = params.get("dance");
    if (initialSlug) {
      const idx = dancePills.findIndex((p) => p.dataset.slug === initialSlug);
      if (idx >= 0) selectHeroDance(idx, false);
    }
  }

  // 4. Viewport-aware playback for the 19 held-out validation motion videos
  const valVideos = Array.from(document.querySelectorAll(".val-video"));
  if (valVideos.length) {
    for (const v of valVideos) {
      v.addEventListener("click", () => {
        if (v.paused) {
          v.play().catch(() => {});
        } else {
          v.pause();
        }
      });
    }
    if ("IntersectionObserver" in window && !reducedMotion.matches) {
      const valObserver = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            const v = entry.target;
            if (entry.isIntersecting && !v.closest("[hidden]")) {
              v.play().catch(() => {});
            } else {
              v.pause();
            }
          }
        },
        { rootMargin: "120px 0px", threshold: 0.15 }
      );
      for (const v of valVideos) {
        valObserver.observe(v);
      }
    }
  }

  // 5. Filter pills for the 19-embodiment validation motion grid
  const filterBtns = Array.from(document.querySelectorAll(".filter-pill"));
  const robotCards = Array.from(document.querySelectorAll(".robot-card"));
  const rosterStatus = document.getElementById("roster-status");

  for (const btn of filterBtns) {
    btn.addEventListener("click", () => {
      const target = btn.dataset.filter;
      for (const b of filterBtns) {
        b.setAttribute("aria-pressed", String(b === btn));
      }
      let shown = 0;
      for (const card of robotCards) {
        const match = target === "all" || card.dataset.split === target;
        card.hidden = !match;
        const vid = card.querySelector("video");
        if (vid) {
          if (!match) {
            vid.pause();
          } else if (!reducedMotion.matches) {
            vid.play().catch(() => {});
          }
        }
        if (match) shown += 1;
      }
      if (rosterStatus) {
        rosterStatus.textContent = `Showing ${shown} validation rollouts.`;
      }
    });
  }

  // 6. Native <dialog closedby="any"> lightbox for high-res paper figures
  const lightbox = document.getElementById("figure-lightbox");
  const lightboxTitle = document.getElementById("lightbox-title");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCaption = document.getElementById("lightbox-caption");

  if (lightbox && lightboxTitle && lightboxImg && lightboxCaption) {
    for (const trigger of document.querySelectorAll("[data-lightbox-src]")) {
      trigger.addEventListener("click", () => {
        lightboxTitle.textContent = trigger.dataset.lightboxTitle || "Figure";
        lightboxImg.src = trigger.dataset.lightboxSrc;
        lightboxImg.alt = trigger.dataset.lightboxAlt || "";
        lightboxImg.hidden = false;
        lightboxCaption.textContent = trigger.dataset.lightboxCaption || "";
        lightbox.showModal();
      });
    }

    // Light-dismiss fallback for browsers without native <dialog closedby="any"> (Safari)
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const isOutside = (e) => {
        const r = lightbox.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      lightbox.addEventListener("pointerdown", (e) => {
        pressedOutside = isOutside(e);
      });
      lightbox.addEventListener("pointerup", (e) => {
        if (pressedOutside && isOutside(e)) {
          lightbox.close();
        }
      });
    }
  }

  // 7. One-click BibTeX copy with accessible live status
  const copyBtn = document.getElementById("copy-bibtex-btn");
  const bibtexCode = document.getElementById("bibtex-code");
  const copyStatus = document.getElementById("copy-status");

  if (copyBtn && bibtexCode) {
    let resetTimer = null;
    copyBtn.addEventListener("click", async () => {
      const text = bibtexCode.textContent.trim();
      try {
        await navigator.clipboard.writeText(text);
        if (copyStatus) copyStatus.textContent = "Copied!";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(bibtexCode);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        if (copyStatus) copyStatus.textContent = "Selected, press Ctrl/Cmd+C";
      }
      clearTimeout(resetTimer);
      resetTimer = setTimeout(() => {
        if (copyStatus) copyStatus.textContent = "";
      }, 2600);
    });
  }
})();
