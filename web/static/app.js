"use strict";

const MODAL_NOTES = {
  bleeding: "Участок активного кровотечения. Модель уверенно различает свежую кровь и нормальную слизистую.",
  ulcer: "Язвенный дефект слизистой. Требует подтверждения врачом.",
  erosion: "Поверхностное повреждение слизистой без глубокого дефекта.",
  angiectasia: "Сосудистая мальформация — потенциальный источник кровотечения.",
  polyp: "Полиповидное образование.",
};

const $ = (id) => document.getElementById(id);
const video = $("video");
const trackEl = $("tl-track");
const epsEl = $("tl-eps");
const playheadEl = $("tl-playhead");
const rulerEl = $("tl-ruler");
const listEl = $("findings-list");
const btnPlay = $("btn-play");
const stage = document.querySelector(".stage");
const timelineScroll = $("tl-scroll");
const timelineContent = $("tl-content");
const pan = $("tl-pan");
const zoomLevels = [1, 2, 4, 8];

let zoomIndex = 0;

let current = null;
let activeId = null;

function setPlayIcon(playing) {
  btnPlay.innerHTML = playing ? '<i data-lucide="pause"></i>' : '<i data-lucide="play"></i>';
  const label = playing ? "Пауза" : "Воспроизвести";
  btnPlay.setAttribute("aria-label", label);
  btnPlay.title = label;
  if (window.lucide) window.lucide.createIcons();
}

function selectVideo(study) {
  current = study;
  activeId = null;
  pendingSeek = null;
  stage.classList.remove("failed");
  stage.classList.add("loading");
  $("stage-status").innerHTML = '<i data-lucide="loader"></i>';
  $("stage-finding").hidden = true;
  video.src = `/media/${current.id}.mp4`;

  $("t-dur").textContent = fmt(current.duration_ms);
  setZoom(0);
  renderEpisodes();
  renderFindings();
  renderStrip();
  updatePlayhead(0);
  closeModal();
}

function renderRuler() {
  rulerEl.innerHTML = "";
  const dur = current.duration_ms;
  const minimumStep = dur * 62 / Math.max(1, trackEl.clientWidth);
  const steps = [1000, 2000, 5000, 10000, 15000, 30000, 60000, 120000, 300000];
  const step = steps.find((interval) => interval >= minimumStep) || dur;
  const ticks = [0];
  for (let t = step; t <= dur - step / 2; t += step) ticks.push(t);
  ticks.push(dur);
  for (const t of ticks) {
    const d = document.createElement("div");
    d.className = "tick";
    d.style.left = (t / dur) * 100 + "%";
    d.textContent = fmt(t);
    rulerEl.appendChild(d);
  }
}

function renderEpisodes() {
  epsEl.innerHTML = "";
  const dur = current.duration_ms;
  current.episodes.forEach((ep) => {
    const el = document.createElement("button");
    el.type = "button";
    el.className = "ep";
    el.dataset.id = ep.id;
    el.style.left = (ep.start_ms / dur) * 100 + "%";
    el.style.width = ((ep.end_ms - ep.start_ms) / dur) * 100 + "%";
    el.style.backgroundColor = CLASS_COLORS[ep.class_id] || "#888";
    el.title = `${ep.name_ru} · ${fmt(ep.start_ms)}–${fmt(ep.end_ms)}`;
    el.setAttribute("aria-label", el.title);
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      openModal(ep);
    });
    epsEl.appendChild(el);
  });
}

function renderStrip() {
  const stripEl = $("tl-strip");
  stripEl.innerHTML = "";

  (current.strip || []).forEach((src) => {
    const im = document.createElement("img");
    im.src = src;
    im.alt = "";
    im.draggable = false;
    stripEl.appendChild(im);
  });
}

function renderFindings() {
  listEl.innerHTML = "";
  $("find-count").textContent = String(current.episodes.length);
  if (!current.episodes.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "Для этой записи у модели нет отмеченных эпизодов.";
    listEl.appendChild(li);
    return;
  }
  current.episodes.forEach((ep) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.className = "finding-item";
    btn.dataset.id = ep.id;
    btn.style.setProperty("--finding-color", CLASS_COLORS[ep.class_id] || "#888");
    btn.innerHTML = `
      ${ep.thumb ? `<img class="finding-thumb" src="${ep.thumb}" alt="" loading="lazy">` : ""}
      <span class="finding-main">
        <span class="finding-name"><span class="finding-dot"></span>${CLASS_NAMES[ep.class_id] || ep.class_id}</span>
        <span class="finding-meta">${fmt(ep.start_ms)}–${fmt(ep.end_ms)}</span>
      </span>
      <span class="finding-score" aria-label="Уверенность модели ${Math.round(ep.score * 100)}%">${Math.round(ep.score * 100)}%</span>
      <i data-lucide="chevron-right"></i>`;
    btn.addEventListener("click", () => openModal(ep));
    li.appendChild(btn);
    listEl.appendChild(li);
  });
}

function syncPan() {
  const max = timelineScroll.scrollWidth - timelineScroll.clientWidth;
  pan.hidden = max <= 0;
  pan.max = max;
  pan.value = timelineScroll.scrollLeft;
}

function setZoom(index, anchor) {
  const next = Math.max(0, Math.min(index, zoomLevels.length - 1));
  const width = timelineScroll.clientWidth;
  const oldWidth = timelineContent.clientWidth;
  const playheadX = (video.currentTime * 1000 / current.duration_ms) * oldWidth - timelineScroll.scrollLeft;
  const offset = anchor ?? (playheadX >= 0 && playheadX <= width ? playheadX : width / 2);
  const fraction = (timelineScroll.scrollLeft + offset) / Math.max(1, oldWidth);

  zoomIndex = next;
  timelineContent.style.width = `${zoomLevels[next] * 100}%`;
  timelineScroll.scrollLeft = fraction * timelineContent.clientWidth - offset;
  $("zoom-out").disabled = next === 0;
  $("zoom-in").disabled = next === zoomLevels.length - 1;
  $("zoom-reset").textContent = `${zoomLevels[next]}×`;
  renderRuler();
  syncPan();
}

function revealPlayhead(time) {
  const position = (time * 1000 / current.duration_ms) * timelineContent.clientWidth;
  const left = timelineScroll.scrollLeft;
  const width = timelineScroll.clientWidth;
  if (position < left || position > left + width) {
    timelineScroll.scrollLeft = position - width / 3;
  }
}

$("zoom-out").addEventListener("click", () => setZoom(zoomIndex - 1));
$("zoom-in").addEventListener("click", () => setZoom(zoomIndex + 1));
$("zoom-reset").addEventListener("click", () => { if (current) setZoom(0); });
pan.addEventListener("input", () => { timelineScroll.scrollLeft = Number(pan.value); });
timelineScroll.addEventListener("scroll", syncPan);
new ResizeObserver(() => {
  if (current) renderRuler();
  syncPan();
}).observe(timelineScroll);

let lastWheelZoom = -Infinity;
timelineScroll.addEventListener("wheel", (event) => {
  if (!event.ctrlKey || !current || !event.deltaY) return;
  event.preventDefault();
  if (event.timeStamp - lastWheelZoom < 180) return;
  lastWheelZoom = event.timeStamp;
  setZoom(zoomIndex + Math.sign(-event.deltaY), event.clientX - timelineScroll.getBoundingClientRect().left);
}, { passive: false });

function updatePlayhead(tSec) {
  if (!current) return;
  const dur = current.duration_ms / 1000;
  const pct = Math.min(100, Math.max(0, (tSec / dur) * 100));
  playheadEl.style.left = pct + "%";
  $("t-cur").textContent = fmt(tSec * 1000);
  $("frame-number").textContent = `Кадр ${Math.floor(tSec * current.fps + 0.0001) + 1}`;
  highlightActive(tSec * 1000);
}

function highlightActive(tMs) {
  const episode = current.episodes.find((ep) => tMs >= ep.start_ms && tMs <= ep.end_ms);
  const found = episode?.id ?? null;
  if (found === activeId) return;
  activeId = found;
  const badge = $("stage-finding");
  badge.hidden = !episode || !$("toggle-findings").checked;
  if (episode) {
    badge.style.setProperty("--finding-color", CLASS_COLORS[episode.class_id] || "#888");
    $("stage-finding-name").textContent = CLASS_NAMES[episode.class_id] || episode.class_id;
  }
  document.querySelectorAll(".tl-eps .ep").forEach((el) => {
    el.classList.toggle("active", el.dataset.id === found);
  });
  document.querySelectorAll(".finding-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.id === found);
  });
}

let pendingSeek = null;

function seek(ms) {
  if (!current) return;
  if (!Number.isFinite(video.duration)) {
    pendingSeek = ms;
    return;
  }
  video.currentTime = Math.min(video.duration - 0.02, Math.max(0, ms / 1000));
}

function openModal(ep) {
  video.pause();
  setPlayIcon(false);
  // The thumbnail is the precomputed peak frame.
  seek(ep.peak_ms);
  $("modal-dot").style.background = CLASS_COLORS[ep.class_id] || "#888";
  $("modal-title").textContent = CLASS_NAMES[ep.class_id] || ep.class_id;
  $("modal-peak").textContent = fmt(ep.peak_ms);
  $("modal-range").textContent = `${fmt(ep.start_ms)} – ${fmt(ep.end_ms)}`;
  $("modal-conf").textContent = Math.round(ep.score * 100) + "%";
  $("modal-conf-bar").style.width = Math.round(ep.score * 100) + "%";
  $("modal-note").textContent = MODAL_NOTES[ep.class_id] || "";
  $("modal-thumb").src = ep.thumb || "";
  $("modal-conf-bar").style.background = CLASS_COLORS[ep.class_id] || "#888";
  if (!$("modal").open) $("modal").showModal();
  updatePlayhead(ep.peak_ms / 1000);
  revealPlayhead(ep.peak_ms / 1000);
}

function closeModal() {
  $("modal").close();
}

video.addEventListener("loadedmetadata", () => {
  if (pendingSeek !== null) {
    seek(pendingSeek);
    pendingSeek = null;
  }
});
video.addEventListener("loadeddata", () => stage.classList.remove("loading"));
video.addEventListener("error", () => {
  stage.classList.remove("loading");
  stage.classList.add("failed");
  $("stage-status").textContent = "Не удалось открыть видео";
});

function togglePlayback() {
  if (video.paused) video.play().catch(console.error);
  else video.pause();
}

// transport
btnPlay.addEventListener("click", togglePlayback);
video.addEventListener("play", () => setPlayIcon(true));
video.addEventListener("pause", () => setPlayIcon(false));
video.addEventListener("timeupdate", () => {
  updatePlayhead(video.currentTime);
  if (current && !video.paused) revealPlayhead(video.currentTime);
});
video.addEventListener("ended", () => setPlayIcon(false));

function frameStep(dir) {
  if (!video.duration || !current) return;
  video.pause();
  const dt = 1 / current.fps;
  video.currentTime = Math.min(video.duration - 0.02,
    Math.max(0, video.currentTime + dir * dt));
  revealPlayhead(video.currentTime);
}
$("btn-prev").addEventListener("click", () => frameStep(-1));
$("btn-next").addEventListener("click", () => frameStep(1));

document.addEventListener("keydown", (e) => {
  if (e.defaultPrevented || $("modal").open || e.target.closest(".video-picker, input")) return;
  if (e.target === timelineScroll && (e.code === "ArrowLeft" || e.code === "ArrowRight")) return;
  if (e.code === "Space" && !e.target.closest("button, a")) {
    e.preventDefault();
    togglePlayback();
  }
  else if (e.code === "ArrowLeft") { e.preventDefault(); frameStep(-1); }
  else if (e.code === "ArrowRight") { e.preventDefault(); frameStep(1); }
});

// Mouse and pen scrub immediately. Touch can scroll the timeline or tap a frame.
let scrubPointer = null;
function scrub(clientX) {
  const viewport = timelineScroll.getBoundingClientRect();
  const x = Math.min(viewport.right, Math.max(viewport.left, clientX));
  const track = trackEl.getBoundingClientRect();
  seek(((x - track.left) / track.width) * current.duration_ms);
}
trackEl.addEventListener("pointerdown", (event) => {
  if (!current || event.button !== 0 || event.pointerType === "touch" || event.target.closest(".ep")) return;
  scrubPointer = event.pointerId;
  trackEl.setPointerCapture(scrubPointer);
  video.pause();
  scrub(event.clientX);
});
trackEl.addEventListener("pointermove", (event) => {
  if (event.pointerId === scrubPointer) scrub(event.clientX);
});
trackEl.addEventListener("lostpointercapture", () => { scrubPointer = null; });
trackEl.addEventListener("click", (event) => {
  if (current && event.pointerType === "touch" && !event.target.closest(".ep")) {
    video.pause();
    scrub(event.clientX);
  }
});

// modal close
$("modal-close").addEventListener("click", closeModal);
$("modal").addEventListener("click", (e) => { if (e.target.id === "modal") closeModal(); });

// findings toggle
$("toggle-findings").addEventListener("change", (e) => {
  epsEl.hidden = !e.target.checked;
  $("tl-strip").classList.toggle("is-monochrome", e.target.checked);
  $("stage-finding").hidden = !e.target.checked || activeId === null;
});

loadStudies().then((studies) => {
  bindStudyPicker(studies, (study) => {
    selectVideo(study);
    window.lucide?.createIcons();
  });
}).catch(showStudyError);
window.lucide?.createIcons();
