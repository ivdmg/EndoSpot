"use strict";

const CLASS_COLORS = {
  bleeding: "#b9332d",
  ulcer: "#926008",
  erosion: "#6945a9",
  angiectasia: "#087685",
  polyp: "#235bb1",
  normal_clean_mucosa: "#686868",
};
const CLASS_NAMES = {
  bleeding: "Кровотечение",
  ulcer: "Язва",
  erosion: "Эрозия",
  angiectasia: "Ангиоэктазия",
  polyp: "Полип",
  normal_clean_mucosa: "Норма",
};

function fmt(ms) {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

async function loadStudies() {
  const response = await fetch("/api/videos");
  if (!response.ok) throw new Error(`Study list: HTTP ${response.status}`);
  const studies = await response.json();
  if (!studies.length) throw new Error("Empty study list");
  return studies;
}

function bindStudyPicker(studies, onSelect) {
  const picker = document.getElementById("study-picker");
  const summary = picker.querySelector("summary");
  const title = document.getElementById("study-title");
  const options = document.getElementById("study-options");
  const requested = new URLSearchParams(location.search).get("study");
  let selected;

  function selectStudy(study) {
    if (selected === study) return;
    selected = study;
    title.textContent = study.title;
    const url = new URL(location.href);
    url.searchParams.set("study", study.id);
    history.replaceState(null, "", url);
    for (const button of options.children) {
      button.setAttribute("aria-pressed", String(button.dataset.study === study.id));
    }
    onSelect(study);
  }

  for (const study of studies) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.study = study.id;
    button.textContent = study.title;
    button.addEventListener("click", () => {
      picker.open = false;
      summary.focus();
      selectStudy(study);
    });
    options.append(button);
  }

  document.addEventListener("click", (event) => {
    if (!picker.contains(event.target)) picker.open = false;
  });
  picker.addEventListener("focusout", (event) => {
    if (event.relatedTarget && !picker.contains(event.relatedTarget)) picker.open = false;
  });
  picker.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && picker.open) {
      event.preventDefault();
      picker.open = false;
      summary.focus();
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const buttons = [...options.children];
      const index = buttons.indexOf(event.target);
      const direction = event.key === "ArrowDown" ? 1 : -1;
      picker.open = true;
      const next = index < 0 ? buttons.indexOf(options.querySelector('[aria-pressed="true"]')) : index + direction;
      buttons[Math.max(0, Math.min(next, buttons.length - 1))]?.focus();
    }
  });

  selectStudy(studies.find((study) => study.id === requested) || studies[0]);
}

function showStudyError(error) {
  document.getElementById("load-error").hidden = false;
  console.error(error);
}
