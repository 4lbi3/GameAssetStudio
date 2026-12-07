"use strict";

const byId = id => document.getElementById(id);
const cards = new Map();
const pending = new Set();
const messages = new Map();
const labels = {
  available: "Available", missing: "Not installed", partial: "Incomplete",
  unverified: "Files found · verification needed", queued: "Queued",
  downloading: "Downloading", error: "Download interrupted"
};
const gameUseNotes = {
  compatible: "This component permits commercial production. No model-imposed restriction on selling the resulting game assets was found.",
  conditional: "Commercial production requires meeting the publisher’s conditions. Check eligibility before using this component.",
  restricted: "The published terms restrict using this component for commercial production.",
  unreviewed: "Commercial production and use of assets in a sold game still need review for this component."
};
const number = new Intl.NumberFormat("en-US", {maximumFractionDigits: 2});
function size(bytes) {
  if (bytes < 1024) return number.format(bytes) + " B";
  if (bytes < 1024 ** 2) return number.format(bytes / 1024) + " KiB";
  if (bytes < 1024 ** 3) return number.format(bytes / 1024 ** 2) + " MiB";
  return number.format(bytes / 1024 ** 3) + " GiB";
}

// Snapshots have revision-dependent sizes. Request only their file lists here.
const inspected = new Set();
const checking = new Set();
async function inspectVisibleAudio() {
  const next = models.find(m => m.group === "Audio" && m.expected == null &&
    !cards.get(m.id).hidden && !inspected.has(m.id) && !checking.has(m.id));
  if (!next || checking.size >= 2) return;
  inspected.add(next.id);
  checking.add(next.id);
  inspectVisibleAudio();
  try {
    const response = await fetch("/api/model-library/" + next.id + "/size", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"
    });
    if (response.ok) {
      next.expected = (await response.json()).bytes;
    }
  } catch {
    // The local inventory stays usable offline. The size button allows a retry.
  } finally {
    checking.delete(next.id);
    render();
  }
}

let models = [];
let jobs = {};
let timer;

async function action(key, kind) {
  if (pending.has(key)) return;
  pending.add(key);
  messages.delete(key);
  render();
  try {
    const response = await fetch("/api/model-library/" + encodeURIComponent(key) + "/" + kind, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.error || "Request failed. Reload the page and try again.");
    }
  } catch (error) {
    messages.set(key, error.message);
  } finally {
    pending.delete(key);
    await refresh();
  }
}

function render() {
  let visible = 0;
  const query = byId("search").value.trim().toLocaleLowerCase();
  for (const model of models) {
    const key = model.id;
    let card = cards.get(key);
    if (!card) {
      card = byId("row").content.firstElementChild.cloneNode(true);
      card.querySelector("h2").textContent = model.name;
      card.querySelector(".usage").textContent = model.usage;
      card.querySelector(".download").onclick = () => action(key, "download");
      card.querySelector(".check").onclick = () => action(key, "size");
      byId("rows").appendChild(card);
      cards.set(key, card);
    }
    card.querySelector(".source").href = model.source;
    card.querySelector("code").textContent = model.path;
    card.querySelector(".game-use").textContent = gameUseNotes[model.game_asset_use] || gameUseNotes.unreviewed;
    const terms = model.reviewed_license ? model.reviewed_license + " license checked for this revision." : model.license;
    card.querySelector(".license").textContent = terms || "";
    card.querySelector(".license").hidden = !terms;
    const licenseLink = card.querySelector(".terms");
    licenseLink.hidden = !model.terms;
    if (model.terms) licenseLink.href = model.terms;
    card.hidden = Boolean((byId("group").value && model.group !== byId("group").value) ||
      (byId("license").value && byId("license").value !== (model.game_asset_use || "unreviewed")) ||
      !(model.name + " " + model.usage).toLocaleLowerCase().includes(query));
    if (!card.hidden) visible++;
    const job = jobs[key];
    const active = job && ["queued", "downloading"].includes(job.phase);
    const status = (active || (job?.phase === "error" && model.status !== "available")) ? job.phase : model.status;
    card.dataset.status = status;
    card.querySelector(".status").textContent = labels[status];
    const total = job?.total ?? model.expected;
    card.querySelector(".size").textContent = total != null ? size(total) + " total" : model.estimate ? "About " + size(model.estimate) + " (estimate)" : "Size unknown";
    card.querySelector(".local").textContent = active ? size(job.bytes) + " downloaded" : size(model.local) + " on disk";
    const progress = card.querySelector("progress");
    progress.hidden = !active;
    progress.setAttribute("aria-label", "Download " + model.name);
    if (total && active) {
      progress.max = total;
      progress.value = job.bytes;
    } else {
      progress.removeAttribute("value");
    }
    card.querySelector(".error").textContent = messages.get(key) || (status === "error" && job.error) || "";
    const check = card.querySelector(".check");
    check.hidden = model.expected != null || active;
    check.disabled = pending.has(key) || checking.has(key);
    check.textContent = checking.has(key) ? "Checking…" : "Check size";
    const download = card.querySelector(".download");
    download.hidden = model.status === "available" || active;
    download.disabled = pending.has(key);
    download.textContent = status === "error" || status === "partial" ? "Retry" : "Download";
  }
  byId("summary").textContent = visible + " models · " + size(models.reduce((acc, m) => acc + m.local, 0)) + " on disk";
  inspectVisibleAudio();
  byId("notice").textContent = visible ? "" : "No models match your search.";
}

let sequence = 0;
async function refresh() {
  const request = ++sequence;
  clearTimeout(timer);
  try {
    const response = await fetch("/api/model-library", {cache: "no-store"});
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (request !== sequence) return;
    const profileNote = byId("profile-note");
    profileNote.hidden = data.profile !== "laptop-6gb";
    profileNote.textContent = "Klein 4 stills need the denoiser, text encoder and both TAEF2 files. Real-ESRGAN can upscale an imported sprite on its own.";
    models = data.models;
    jobs = data.jobs;
    render();
  } catch {
    if (request === sequence) byId("notice").textContent = "Catalog unavailable. Retrying…";
  } finally {
    if (request === sequence) timer = setTimeout(refresh, Object.values(jobs).some(j => ["downloading","queued"].includes(j.phase)) ? 750 : 5000);
  }
}
byId("group").onchange = render;
byId("license").onchange = render;
byId("search").oninput = render;
refresh();
