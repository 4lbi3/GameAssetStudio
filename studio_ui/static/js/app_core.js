const state = {
  activeView: "create",
  activeCategory: "characters",
  charSubMode: "hero",
  libraryScope: "project",
  tier: "pbr20",
  filter: "all",
  activeProjectId: "",
  projects: [],
  projectAssetsData: null,
  selectedJobId: null,
  jobs: [],
  assets: [],
  summary: null,
  manifestMeta: {},
  selectedKeys: new Set(),
  profiles: [],
  characters: [],
  uiPresets: [],
  uiKits: [],
  selectedUiPreset: "custom",
  selectedUiKitId: "",
  uikBtnState: "normal",
  uikCompFilter: "all",
  uikPreviewTabIdx: 0,
  uikPreviewSlotIdx: 0,
  uikPreviewLayout: "",
  uikCompareVersion: "",
  uikDraftIcons: [],
  uikDraftUiCopy: null,
  uikSubMode: "kit",
  uiLayouts: [],
  selectedUiLayoutId: "",
  uilSelectedElId: "",
  uilViewW: 1280,
  uilViewH: 720,
  uilShowAnchors: true,
  uilTexCache: {},
  uilDrag: null,
  wbMat: {
    targetKey: "",
    meta: null,
    channel: "lit",
    imgs: {},
    litCache: null,
    light: { x: 0.28, y: 0.26, z: 0.34, color: "#ffd494", intensity: 2.2, rim: true, orbit: false },
    orbitHandle: null,
    orbitAngle: 0,
  },
  worldKits: [],
  selectedWorldKitId: "",
  wkDraftProps: [
    { id: "prop_stone_lantern", name: "Stone Lantern", shape: "lantern", prompt: "carved mossy stone garden lantern with faint warm crystal core, game prop" },
    { id: "prop_oak_barrel", name: "Oak Barrel", shape: "crate", prompt: "weathered oak wood barrel with iron bands and moss patches, game prop" }
  ],
  wkGrid: [
    [0,0,0,0,0,0,0,0,0,0],
    [0,1,1,1,1,0,0,1,1,0],
    [0,1,1,1,1,1,1,1,1,0],
    [0,1,1,1,1,1,1,1,0,0],
    [0,0,1,1,1,1,0,0,0,0],
    [0,0,0,1,1,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0]
  ],
  wkPainting: false,
  wkPaintVal: 1,
  vfxKits: [],
  selectedVfxKitId: "",
  vfxPlaying: true,
  vfxFrameIdx: 0,
  vfxBg: "dark",
  vfxAnimHandle: null,
  vfxLastTickMs: 0,
  audioKits: [],
  selectedAudioKitId: "",
  audioSubMode: "sfx",
  voiceIdentities: [],
  directionalKits: [],
  selectedDirKitId: "",
  dirActiveFacing: "s",
  dirActiveAction: "walk",
  dirPlaying: true,
  dirFrameIdx: 0,
  dirLastTickMs: 0,
  dirAnimHandle: null,
  dirSheetCache: {},
  animationRigs: [],
  modularCharacters: [],
  selectedModCharId: "",
  modActiveAction: "idle",
  modActiveDir: "e",
  scenes: [],
  selectedSceneId: "",
  scTool: "1",
  scPainting: false,
  editingProfileMeta: { quant: "nvfp4", steps: 20, cfg: 3.5, easyCache: 0.15, noLightning: true, mode: "concept", builtin: false, file: "" },
  job: { running: false, stage: "idle", kind: "stills" },
  comfy: { ws_connected: false, active_node_label: "Idle", step_value: 0, step_max: 0, step_it_s: null, queue_remaining: 0 },
  _jobProgress: { jobId: null, maxPct: 0, stageStartedMs: 0, lastStage: "", lastRunning: false, lastNotifiedJobId: null, lastCompletedJobId: null, lastCompletedKind: null, ticker: null, syncAtMs: 0, baseElapsedS: 0 },
  queue: { paused: false, active_job_id: null, queued_count: 0, items: [] },
  comfyQueueRemaining: 0,
  compareKeyA: "",
  compareKeyB: "",
  inspectProjectId: "",
  _logLines: [],
  _logsDirty: false,
};

const STILLS_STAGES = [
  ["encode", "1. Encode"],
  ["sample", "2. Sample"],
  ["cutout", "3. Cutout"],
  ["reroll", "4. Auto-Check"],
  ["complete", "5. Ready"],
];
const ANIM_STAGES = [
  ["encode", "1. Prep"],
  ["wan_high", "2. Generate"],
  ["wan_low", "3. Refine"],
  ["pack", "4. Cutout & Pack"],
  ["complete", "5. Ready"],
];

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function confirmDestructive(message) {
  try {
    return window.confirm(String(message || "Are you sure you want to delete this item?"));
  } catch (_) {
    return true;
  }
}

function hasUnsavedStudioDrafts() {
  try {
    if (typeof wbState !== "undefined" && wbState && wbState.pxDraftDirty) return true;
    if (typeof window._isModProDraftDirty === "function" && window._isModProDraftDirty()) return true;
    if (typeof window._hasSceneOrLayoutDraft === "function" && window._hasSceneOrLayoutDraft()) return true;
  } catch (_) {}
  return false;
}

window.addEventListener("beforeunload", (ev) => {
  if (hasUnsavedStudioDrafts()) {
    ev.preventDefault();
    ev.returnValue = "";
  }
});

window.addEventListener("unhandledrejection", (ev) => {
  const msg = ev && ev.reason ? (ev.reason.message || String(ev.reason)) : "Unexpected async error";
  try { showToast(`Request failed: ${msg.slice(0, 140)}`, "err"); } catch (_) {}
});

function assetKey(a) {
  const jid = a.job_id || state.selectedJobId || "";
  return `${jid}::${a.id}`;
}

function showToast(msg, kind = "ok") {
  const bar = document.getElementById("toastBar");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.innerHTML = `<span>${esc(msg)}</span><button type="button" class="btn btn-sm" style="padding:2px 7px">×</button>`;
  el.querySelector("button").onclick = () => el.remove();
  bar.appendChild(el);
  setTimeout(() => { if (el.parentNode) el.remove(); }, 4500);
}

function getActiveProject() {
  if (!state.activeProjectId || state.activeProjectId === "__none__") return null;
  return state.projects.find(p => p.id === state.activeProjectId) || null;
}

function setUiMode(mode) {
  const isSimple = mode !== "advanced";
  document.body.classList.toggle("ui-simple", isSimple);
  document.getElementById("modeSimpleBtn").classList.toggle("active", isSimple);
  document.getElementById("modeAdvBtn").classList.toggle("active", !isSimple);
  try { localStorage.setItem("gas_ui_mode", isSimple ? "simple" : "advanced"); } catch (_) {}
}

function _scheduleLibraryRefresh(includeAssets = false) {
  if (state.activeView === "library") {
    state._libraryDirty = false;
    if (includeAssets) renderAssets();
    if (typeof renderUnifiedLibrary === "function") renderUnifiedLibrary();
  } else {
    state._libraryDirty = true;
  }
}

function setActiveView(view) {
  if (document.activeElement && document.activeElement.closest(".sidebar, .hub-cat-grid")) {
    document.activeElement.blur();
  }
  state.activeView = view;
  if (view !== "scenes" && typeof window._stopSceneBgmAudio === "function") {
    window._stopSceneBgmAudio();
  }
  const map = {
    create: ["navCreateBtn", "viewCreate"],
    library: ["navLibraryBtn", "viewLibrary"],
    compare: ["navCompareBtn", "viewCompare"],
    workbench: ["navWorkbenchBtn", "viewWorkbench"],
    scenes: ["navScenesBtn", "viewScenes"],
    projects: ["navProjectsBtn", "viewProjects"],
  };
  Object.entries(map).forEach(([k, [btnId, secId]]) => {
    document.getElementById(btnId).classList.toggle("active", k === view);
    document.getElementById(secId).classList.toggle("active", k === view);
  });
  if (view === "library" && state._libraryDirty) {
    state._libraryDirty = false;
    renderAssets();
    if (typeof renderUnifiedLibrary === "function") renderUnifiedLibrary();
  }
  if (view === "create") {
    if (state.activeCategory === "vfx" && state.vfxPlaying && typeof ensureVfxLoop === "function") ensureVfxLoop();
    if (state.activeCategory === "characters" && state.charSubMode === "dir" && state.dirPlaying && typeof ensureDirPlayerLoop === "function") ensureDirPlayerLoop();
  }
  if (view === "compare") {
    ensureCompareDefaults();
    renderCompareView();
  }
  if (view === "workbench") {
    initWorkbenchSelectors();
    if (typeof startWbOrbitLoop === "function" && state.wbMat && state.wbMat.light && state.wbMat.light.orbit) startWbOrbitLoop();
  }
  if (view === "scenes") {
    renderScenesView();
  }
  if (view === "projects") {
    renderProjectsView();
  }
}

function setActiveCategory(cat) {
  state.activeCategory = cat;
  document.getElementById("catCharactersBtn").classList.toggle("active", cat === "characters");
  document.getElementById("catItemsBtn").classList.toggle("active", cat === "items");
  document.getElementById("catAnimationsBtn").classList.toggle("active", cat === "animations");
  document.getElementById("catUiKitsBtn").classList.toggle("active", cat === "ui_kits");
  document.getElementById("catTilesetsBtn").classList.toggle("active", cat === "tilesets");
  document.getElementById("catEnvironmentsBtn").classList.toggle("active", cat === "environments");
  document.getElementById("catVfxBtn").classList.toggle("active", cat === "vfx");
  const catAudioBtn = document.getElementById("catAudioBtn");
  if (catAudioBtn) catAudioBtn.classList.toggle("active", cat === "audio");

  const isAnim = cat === "animations";
  const isUik = cat === "ui_kits";
  const isWorld = cat === "tilesets" || cat === "environments";
  const isVfx = cat === "vfx";
  const isAudio = cat === "audio";
  document.getElementById("composerStillsSection").style.display = (isAnim || isUik || isWorld || isVfx || isAudio) ? "none" : "";
  document.getElementById("composerAnimSection").style.display = isAnim ? "" : "none";
  document.getElementById("composerUiKitSection").style.display = isUik ? "" : "none";
  document.getElementById("composerWorldSection").style.display = isWorld ? "" : "none";
  document.getElementById("composerVfxSection").style.display = isVfx ? "" : "none";
  const compAudio = document.getElementById("composerAudioSection");
  if (compAudio) compAudio.style.display = isAudio ? "" : "none";

  document.getElementById("uikEditorCard").classList.toggle("open", isUik && state.uikSubMode === "kit");
  document.getElementById("uiLayoutBuilderCard").classList.toggle("open", isUik && state.uikSubMode === "builder");
  document.getElementById("worldEditorCard").classList.toggle("open", isWorld);
  document.getElementById("vfxEditorCard").classList.toggle("open", isVfx);
  const audioEd = document.getElementById("audioEditorCard");
  if (audioEd) audioEd.classList.toggle("open", isAudio);
  document.getElementById("dirCharEditorCard").classList.toggle("open", cat === "characters" && state.charSubMode === "dir");
  document.getElementById("modCharEditorCard").classList.toggle("open", cat === "characters" && state.charSubMode === "mod");

  if (isUik) {
    setUikSubMode(state.uikSubMode || "kit");
  } else if (isWorld) {
    if (cat === "environments" && document.getElementById("wkPerspSel").value === "top_down" && !document.getElementById("wkBackdropPrompt").value.trim()) {
      document.getElementById("wkBackdropPrompt").value = "misty ancient ruined pillars in an emerald twilight forest silhouette, horizontal parallax background";
    }
    renderWorldPropsEditor();
    renderWorldKitSelector();
    renderWorldKitEditor();
  } else if (isVfx) {
    renderVfxKitSelector();
    renderVfxKitEditor();
  } else if (isAudio) {
    if (typeof refreshAudioServiceStatus === "function") refreshAudioServiceStatus();
    if (typeof setAudioSubMode === "function") setAudioSubMode(state.audioSubMode || "sfx");
    if (typeof renderVoiceIdentitySelector === "function") renderVoiceIdentitySelector();
    if (typeof renderAudioKitSelector === "function") renderAudioKitSelector();
    if (typeof renderAudioKitEditor === "function") renderAudioKitEditor();
  } else if (!isAnim) {
    document.getElementById("charSubModeBar").style.display = cat === "characters" ? "flex" : "none";
    if (cat === "items") {
      setCharSubMode("hero");
      const psel = document.getElementById("profileSel");
      if (psel && /(fighter|monster|hero|character)/i.test(psel.value || "")) {
        const iconOpt = [...psel.options].find(o => o.value === "pixel_ui_icon.json" || o.value.includes("ui_icon"));
        if (iconOpt) {
          psel.value = iconOpt.value;
          psel.dispatchEvent(new Event("change"));
        }
      }
      document.getElementById("promptsLabel").textContent = "Describe each item / icon (format: name: description, one per line)";
      document.getElementById("promptsInput").placeholder = "crimson_potion: Faceted ruby alchemical health flask with brass stopper and wax seal, crisp game icon";
    } else {
      document.getElementById("promptsLabel").textContent = "Describe each character/creature (format: name: description, one per line)";
      document.getElementById("promptsInput").placeholder = "ember_fox: Agile volcanic fox with charred obsidian fur and glowing amber tail flame, combat stance facing right";
    }
  } else {
    updateAnimEndKeyframeRow();
  }
}

function setCharSubMode(sub) {
  state.charSubMode = sub;
  const isHero = sub === "hero";
  const isKit = sub === "kit";
  const isDir = sub === "dir";
  const isMod = sub === "mod";
  document.getElementById("charSubHeroBtn").classList.toggle("active", isHero);
  document.getElementById("charSubKitBtn").classList.toggle("active", isKit);
  document.getElementById("charSubDirBtn").classList.toggle("active", isDir);
  document.getElementById("charSubModBtn").classList.toggle("active", isMod);
  document.getElementById("stillsFormPanel").style.display = isHero ? "" : "none";
  document.getElementById("kitFormPanel").style.display = isKit ? "" : "none";
  document.getElementById("dirCharFormPanel").style.display = isDir ? "" : "none";
  document.getElementById("modCharFormPanel").style.display = isMod ? "" : "none";
  document.getElementById("dirCharEditorCard").classList.toggle("open", state.activeCategory === "characters" && isDir);
  document.getElementById("modCharEditorCard").classList.toggle("open", state.activeCategory === "characters" && isMod);
  if (typeof updateStudioStageMode === "function") updateStudioStageMode();
  if (isDir) {
    renderDirCharSelector();
    renderDirCharEditor();
  }
  if (isMod) {
    renderModCharRigOptions();
    renderModCharSelector();
    renderModCharEditor();
  }
}

function updateProjectSwitcherAndBanner() {
  const sel = document.getElementById("activeProjectSel");
  const opts = state.projects.map(p => `<option value="${esc(p.id)}">${esc(p.name)} (${p.job_count || 0} jobs)</option>`);
  opts.push(`<option value="__none__">All Studio Jobs (No Project)</option>`);
  sel.innerHTML = opts.join("");

  const stored = (() => { try { return localStorage.getItem("gas_active_project_id"); } catch (_) { return ""; } })();
  if (!state.activeProjectId) {
    if (stored && (stored === "__none__" || state.projects.some(p => p.id === stored))) {
      state.activeProjectId = stored;
    } else if (state.projects.length > 0) {
      state.activeProjectId = state.projects[0].id;
    } else {
      state.activeProjectId = "__none__";
    }
  } else if (state.activeProjectId !== "__none__" && !state.projects.some(p => p.id === state.activeProjectId)) {
    state.activeProjectId = state.projects.length ? state.projects[0].id : "__none__";
  }
  sel.value = state.activeProjectId;

  const proj = getActiveProject();
  const profSel = document.getElementById("profileSel");
  if (proj) {
    document.getElementById("bannerProjName").textContent = proj.name;
    document.getElementById("bannerProjEngine").textContent = String(proj.target_engine || "godot4").toUpperCase();
    document.getElementById("bannerProjRes").textContent = `${proj.default_resolution || 512}px`;
    document.getElementById("bannerProjPersp").textContent = proj.perspective || "2d_side";
    document.getElementById("bannerProjDesc").textContent = proj.description || `Profile: ${proj.default_profile || "default"} · ${proj.job_count || 0} linked jobs`;
    document.getElementById("bannerProjSwatches").innerHTML = (proj.palette || []).slice(0, 8)
      .map(c => `<span class="swatch" style="background:${esc(c)}" title="${esc(c)}"></span>`).join("");
    if (proj.default_profile && state.profiles.some(p => p.file === proj.default_profile)) {
      profSel.value = proj.default_profile;
    }
    if (!state.inspectProjectId || !state.projects.some(p => p.id === state.inspectProjectId)) {
      state.inspectProjectId = proj.id;
    }
    const expEng = document.getElementById("uikExportEngine");
    if (expEng && ["godot4", "unity", "generic"].includes(proj.target_engine)) {
      expEng.value = proj.target_engine;
    }
    const wkEng = document.getElementById("wkExportEngine");
    if (wkEng && ["godot4", "unity", "ldtk", "tiled", "generic"].includes(proj.target_engine)) {
      wkEng.value = proj.target_engine;
    }
    const vfxEng = document.getElementById("vfxExportEngine");
    if (vfxEng && ["godot4", "unity", "generic"].includes(proj.target_engine)) {
      vfxEng.value = proj.target_engine;
    }
    const projKit = state.uiKits.find(k => k.project_id === proj.id || (proj.linked_ui_kits || []).includes(k.id));
    if (projKit && (!state.selectedUiKitId || !state.uiKits.some(k => k.id === state.selectedUiKitId && k.project_id === proj.id))) {
      state.selectedUiKitId = projKit.id;
    }
    const projWk = state.worldKits.find(k => k.project_id === proj.id || (proj.linked_world_kits || []).includes(k.id));
    if (projWk && (!state.selectedWorldKitId || !state.worldKits.some(k => k.id === state.selectedWorldKitId && k.project_id === proj.id))) {
      state.selectedWorldKitId = projWk.id;
    }
    const projVfx = state.vfxKits.find(k => k.project_id === proj.id || (proj.linked_vfx_kits || []).includes(k.id));
    if (projVfx && (!state.selectedVfxKitId || !state.vfxKits.some(k => k.id === state.selectedVfxKitId && k.project_id === proj.id))) {
      state.selectedVfxKitId = projVfx.id;
    }
    const sg = proj.style_guide || {};
    const styleBanner = document.getElementById("activeProjectStyleBanner");
    if (styleBanner) {
      const hasStyle = sg.enabled !== false && (
        sg.art_direction || (sg.shading_style && sg.shading_style !== "auto") ||
        (sg.line_style && sg.line_style !== "none") || (sg.outline_px || 0) > 0 ||
        (proj.palette || []).length > 0 || (proj.references || []).length > 0
      );
      if (hasStyle) {
        const parts = [];
        if (sg.art_direction) parts.push(sg.art_direction.slice(0, 64));
        else if (sg.shading_style && sg.shading_style !== "auto") parts.push(sg.shading_style.replace(/_/g, " "));
        if ((proj.palette || []).length) parts.push(`${proj.palette.length} colors`);
        if ((proj.references || []).length && sg.use_style_references !== false) parts.push(`${proj.references.length} ref(s)`);
        if ((sg.outline_px || 0) > 0) parts.push(`${sg.outline_px}px ${sg.outline_mode || "outer"} outline`);
        styleBanner.textContent = `Style Bible Active: ${parts.join(" · ")}`;
        styleBanner.style.display = "";
      } else {
        styleBanner.style.display = "none";
      }
    }
  } else {
    document.getElementById("bannerProjName").textContent = "All Studio Jobs (No Workspace Active)";
    document.getElementById("bannerProjEngine").textContent = "UNSCOPED";
    document.getElementById("bannerProjRes").textContent = "512px";
    document.getElementById("bannerProjPersp").textContent = "2d_side";
    document.getElementById("bannerProjDesc").textContent = "Select or create a workspace project to organize styles, palettes, references, and outputs.";
    document.getElementById("bannerProjSwatches").innerHTML = "";
    const styleBanner = document.getElementById("activeProjectStyleBanner");
    if (styleBanner) styleBanner.style.display = "none";
  }
}

function updateQueueBadge() {
  const paused = !!(state.queue && state.queue.paused);
  const qCount = state.queue ? (state.queue.queued_count || 0) : 0;
  const cRem = state.comfyQueueRemaining || 0;
  document.getElementById("queueBadge").textContent = paused ? `Paused · FIFO: ${qCount}` : `FIFO: ${qCount} · Comfy: ${cRem}`;
  const pBtn = document.getElementById("queuePauseBtn");
  pBtn.textContent = paused ? "Resume" : "Pause";
  pBtn.classList.toggle("active", paused);
}

function renderQueue(q) {
  state.queue = q || { paused: false, active_job_id: null, queued_count: 0, items: [] };
  updateQueueBadge();
  const strip = document.getElementById("queueStrip");
  const queuedItems = (state.queue.items || []).filter(it => it.status === "queued");
  if (!state.queue.paused && queuedItems.length === 0) {
    strip.classList.remove("open");
    strip.innerHTML = "";
    return;
  }
  strip.classList.add("open");
  const label = state.queue.paused ? "<strong>Queue Paused</strong>" : `<strong>Queued (${queuedItems.length}):</strong>`;
  const chips = queuedItems.map(it =>
    `<span class="qchip">${esc(it.job_id)} (${it.items_total}) <button type="button" class="q-del" data-job="${esc(it.job_id)}" title="Remove from queue">×</button></span>`
  ).join("");
  strip.innerHTML = `${label}${chips || '<span style="color:var(--muted)">No pending jobs waiting</span>'}`;
}

function formatDurationShort(seconds, keepDecimal = false) {
  const s = Math.max(0, Number(seconds || 0));
  if (s < 60) {
    return keepDecimal ? `${s.toFixed(1)}s` : `${Math.max(1, Math.round(s))}s`;
  }
  const mins = Math.floor(s / 60);
  const rem = Math.round(s % 60);
  if (rem === 60) return `${mins + 1}m 0s`;
  return `${mins}m ${rem < 10 ? "0" : ""}${rem}s`;
}

function computeJobProgressAndEta(job, comfy) {
  const j = job || {};
  const c = comfy || state.comfy || {};
  const tracker = state._jobProgress || (state._jobProgress = {});
  const stage = String(j.stage || "idle").toLowerCase();
  const isAnim = j.kind === "animations";
  const running = Boolean(j.running);
  const nowMs = Date.now();
  const liveElapsed = running && tracker.syncAtMs
    ? Math.max(Number(j.elapsed_s || 0), (tracker.baseElapsedS || 0) + (nowMs - tracker.syncAtMs) / 1000)
    : Number(j.elapsed_s || 0);

  if (!running) {
    if (stage === "complete") {
      return {
        pct: 100,
        elapsedS: liveElapsed,
        etaText: `Done in ${formatDurationShort(liveElapsed, true)}`,
        stepText: `${j.items_done || j.items_total || 1}/${j.items_total || 1} ready`,
        tone: "done",
        shortTopbar: `Done (${formatDurationShort(liveElapsed, true)})`,
      };
    }
    if (stage === "failed") {
      return {
        pct: Math.max(10, tracker.maxPct || 0),
        elapsedS: liveElapsed,
        etaText: `Failed (${formatDurationShort(liveElapsed, true)})`,
        stepText: j.error ? String(j.error).slice(0, 48) : "Check Activity logs",
        tone: "err",
        shortTopbar: "Failed",
      };
    }
    if (stage === "cancelled") {
      return { pct: 0, elapsedS: liveElapsed, etaText: "Stopped", stepText: "Cancelled", tone: "idle", shortTopbar: "Idle" };
    }
    return { pct: 0, elapsedS: 0, etaText: "Ready", stepText: "Idle", tone: "idle", shortTopbar: "Idle" };
  }

  const itemsTotal = Math.max(1, Number(j.items_total || 1));
  const itemsDone = Math.max(0, Math.min(itemsTotal, Number(j.items_done || 0)));
  const stageElapsedS = tracker.stageStartedMs ? Math.max(0, (nowMs - tracker.stageStartedMs) / 1000) : 0;
  const hasSteps = Number(c.step_max || 0) > 0;
  const stepVal = Number(c.step_value || 0);
  const stepMax = Number(c.step_max || 0);
  const stepItS = Number(c.step_it_s || 0);
  const stepFrac = hasSteps ? Math.max(0, Math.min(1, stepVal / stepMax)) : 0;

  let itemFrac = 0.05;
  let stageRemS = 0;
  let postStageS = 0;
  const baseItemTotalS = isAnim ? 66 : 24;

  if (isAnim) {
    if (stage === "encode") {
      itemFrac = 0.06 + 0.12 * (1 - Math.exp(-stageElapsedS / 6));
      stageRemS = Math.max(1.5, 7 - stageElapsedS);
      postStageS = 54;
    } else if (stage === "wan_high") {
      itemFrac = hasSteps ? (0.18 + 0.62 * stepFrac) : (0.18 + 0.56 * (1 - Math.exp(-stageElapsedS / 26)));
      stageRemS = (hasSteps && stepItS > 0 && stepVal > 0)
        ? Math.max(0, (stepMax - stepVal) / stepItS)
        : Math.max(3, 42 - stageElapsedS);
      postStageS = 10;
    } else if (stage === "wan_low") {
      itemFrac = hasSteps ? (0.64 + 0.20 * stepFrac) : (0.64 + 0.18 * (1 - Math.exp(-stageElapsedS / 12)));
      stageRemS = (hasSteps && stepItS > 0 && stepVal > 0)
        ? Math.max(0, (stepMax - stepVal) / stepItS)
        : Math.max(2, 14 - stageElapsedS);
      postStageS = 10;
    } else if (stage === "pack" || stage === "cutout") {
      itemFrac = 0.85 + 0.12 * (1 - Math.exp(-stageElapsedS / 6));
      stageRemS = Math.max(1.5, 9 - stageElapsedS);
      postStageS = 0;
    } else {
      itemFrac = 0.04 + 0.04 * (1 - Math.exp(-stageElapsedS / 5));
      stageRemS = Math.max(3, baseItemTotalS - liveElapsed);
      postStageS = 0;
    }
  } else {
    if (stage === "encode") {
      itemFrac = 0.07 + 0.13 * (1 - Math.exp(-stageElapsedS / 4));
      stageRemS = Math.max(1, 4 - stageElapsedS);
      postStageS = 19;
    } else if (stage === "sample") {
      itemFrac = hasSteps ? (0.20 + 0.62 * stepFrac) : (0.20 + 0.56 * (1 - Math.exp(-stageElapsedS / 12)));
      stageRemS = (hasSteps && stepItS > 0 && stepVal > 0)
        ? Math.max(0, (stepMax - stepVal) / stepItS)
        : Math.max(2, 16 - stageElapsedS);
      postStageS = 4;
    } else if (stage === "cutout" || stage === "pack") {
      itemFrac = 0.83 + 0.13 * (1 - Math.exp(-stageElapsedS / 3.5));
      stageRemS = Math.max(1, 4 - stageElapsedS);
      postStageS = 0;
    } else if (stage === "reroll") {
      itemFrac = 0.88 + 0.09 * (1 - Math.exp(-stageElapsedS / 5));
      stageRemS = Math.max(2, 8 - stageElapsedS);
      postStageS = 0;
    } else {
      itemFrac = 0.04 + 0.04 * (1 - Math.exp(-stageElapsedS / 4));
      stageRemS = Math.max(2, baseItemTotalS - liveElapsed);
      postStageS = 0;
    }
  }

  const rawPct = ((itemsDone + (itemsDone < itemsTotal ? itemFrac : 0)) / itemsTotal) * 100;
  const pct = Math.max(tracker.maxPct || 3, Math.min(98, Math.round(rawPct)));
  tracker.maxPct = pct;

  const remainingFutureItems = Math.max(0, itemsTotal - itemsDone - 1);
  let etaSec = stageRemS + postStageS;
  if (itemsDone >= 1 && liveElapsed > 2) {
    const measuredPerItem = liveElapsed / itemsDone;
    const itemCurRem = Math.max(1, (1 - itemFrac) * measuredPerItem);
    etaSec = (hasSteps && stepItS > 0 && stepVal > 0 ? stageRemS + postStageS : itemCurRem) + remainingFutureItems * measuredPerItem;
  } else {
    etaSec += remainingFutureItems * baseItemTotalS;
  }

  const etaLabel = pct >= 96 && etaSec <= 2.5 ? "Finalizing..." : `~${formatDurationShort(etaSec)} left`;

  const stageStepLabels = {
    starting: "Initializing GPU worker...",
    queued: "Queued for GPU...",
    encode: "Encoding prompt & references...",
    sample: "Running GPU diffusion...",
    wan_high: "Generating video motion...",
    wan_low: "Refining motion pass...",
    cutout: "BiRefNet GPU cutout...",
    pack: "BiRefNet cutout & sheet pack...",
    reroll: "Auto-QA check & reroll...",
  };
  const stepLabel = hasSteps
    ? `Step ${stepVal}/${stepMax}${stepItS ? ` · ${stepItS} it/s` : ""}`
    : (stageStepLabels[stage] || "Working on GPU...");

  return {
    pct,
    elapsedS: liveElapsed,
    etaText: etaLabel,
    stepText: stepLabel,
    tone: "active",
    shortTopbar: `${pct}% · ${etaLabel}`,
  };
}

function syncJobProgressTicker(running) {
  const tracker = state._jobProgress || (state._jobProgress = {});
  if (running && !tracker.ticker) {
    tracker.ticker = setInterval(() => {
      if (!state.job || !state.job.running) {
        syncJobProgressTicker(false);
        return;
      }
      renderStages(state.job);
      if (typeof updateActivityDrawerState === "function") updateActivityDrawerState();
    }, 1000);
  } else if (!running && tracker.ticker) {
    clearInterval(tracker.ticker);
    tracker.ticker = null;
  }
}

function renderStages(job) {
  const j = job || { running: false, stage: "idle", kind: "stills" };
  const tracker = state._jobProgress || (state._jobProgress = {});
  const curJobId = j.job_id || null;
  const curStage = String(j.stage || "idle").toLowerCase();
  const wasRunning = Boolean(tracker.lastRunning);

  if (curJobId !== tracker.jobId) {
    tracker.jobId = curJobId;
    tracker.maxPct = 0;
    tracker.lastStage = "";
    tracker.stageStartedMs = Date.now();
  }
  if (curStage !== tracker.lastStage) {
    tracker.lastStage = curStage;
    tracker.stageStartedMs = Date.now();
  }
  if (j.running) {
    tracker.syncAtMs = Date.now();
    tracker.baseElapsedS = Number(j.elapsed_s || 0);
  }

  // Fire crisp completion / failure notification toast once per finished job
  if (wasRunning && !j.running && curJobId && tracker.lastNotifiedJobId !== curJobId) {
    tracker.lastNotifiedJobId = curJobId;
    if (curStage === "complete") {
      tracker.lastCompletedJobId = curJobId;
      tracker.lastCompletedKind = j.kind || "stills";
      const countTxt = `${j.items_done || j.items_total || 1}/${j.items_total || 1}`;
      showToast(`Generation complete in ${formatDurationShort(j.elapsed_s || 0, true)} (${countTxt} ready)`, "ok");
    } else if (curStage === "failed") {
      showToast(`Job failed after ${formatDurationShort(j.elapsed_s || 0, true)} — open Activity logs`, "err");
    }
  }
  tracker.lastRunning = Boolean(j.running);
  syncJobProgressTicker(Boolean(j.running));

  const list = j.kind === "animations" ? ANIM_STAGES : STILLS_STAGES;
  const order = list.map(s => s[0]);
  const curIdx = order.indexOf(j.stage);
  const stagesEl = document.getElementById("stagesRow");
  if (stagesEl) {
    stagesEl.innerHTML = list.map(([key, label], idx) => {
      let cls = "stage-step";
      if (j.stage === "complete" || (curIdx > idx)) cls += " done";
      else if (curIdx === idx && j.running) cls += " active";
      return `<div class="${cls}"><span>${label}</span><span>${curIdx === idx && j.running ? "●" : (cls.includes("done") ? "✓" : "")}</span></div>`;
    }).join("");
  }

  const prog = computeJobProgressAndEta(j, state.comfy);
  state._lastProgressSummary = prog;

  const badgeEl = document.getElementById("jobBadge");
  if (badgeEl) badgeEl.textContent = String(j.stage || "idle").toUpperCase();

  const elapsedEl = document.getElementById("elapsedText");
  if (elapsedEl) {
    elapsedEl.textContent = `Items ${j.items_done || 0}/${j.items_total || 0} · Elapsed ${formatDurationShort(prog.elapsedS, !j.running)}` + (j.reroll_count ? ` · ${j.reroll_count} rerolled` : "");
  }

  const etaEl = document.getElementById("etaText");
  if (etaEl) {
    etaEl.textContent = prog.etaText;
    etaEl.className = "eta-readout" + (prog.tone === "done" ? " is-done" : (prog.tone === "err" ? " is-err" : ""));
  }

  const fillEl = document.getElementById("stepFill");
  if (fillEl) {
    fillEl.style.width = `${prog.pct}%`;
    fillEl.className = "meter-fill" + (prog.tone === "active" ? " is-active" : (prog.tone === "done" ? " is-done" : (prog.tone === "err" ? " is-err" : "")));
  }

  const stepEl = document.getElementById("stepText");
  if (stepEl) stepEl.textContent = prog.stepText;

  const pctEl = document.getElementById("overallPctText");
  if (pctEl) pctEl.textContent = `${prog.pct}%`;

  const detailEl = document.getElementById("detailText");
  if (detailEl && j.stage_detail) detailEl.textContent = j.stage_detail;

  const doneBar = document.getElementById("jobCompleteActions");
  const doneSum = document.getElementById("jobCompleteSummary");
  if (doneBar && doneSum) {
    if (!j.running && curStage === "complete" && curJobId) {
      doneSum.textContent = `Finished in ${formatDurationShort(prog.elapsedS, true)} (${j.items_done || j.items_total || 1} ready)`;
      doneBar.style.display = "flex";
    } else {
      doneBar.style.display = "none";
    }
  }
}

function renderTelemetry(t) {
  if (!t) return;
  document.getElementById("dotComfy").className = "dot" + (t.comfy_online ? " ok" : " err");
  document.getElementById("txtComfy").textContent = t.comfy_online ? "Local GPU Ready" : "Engine Offline";
  const hasCuda = Array.isArray(t.birefnet_providers) && t.birefnet_providers.includes("CUDAExecutionProvider");
  document.getElementById("dotBiref").className = "dot" + (hasCuda ? " ok" : "");
  document.getElementById("txtBiref").textContent = hasCuda ? "BiRefNet CUDA" : "BiRefNet CPU";
  if (t.available) {
    document.getElementById("gpuName").textContent = t.gpu_name || "RTX GPU";
    const pct = t.vram_total_mb ? Math.min(100, Math.round((t.vram_used_mb / t.vram_total_mb) * 100)) : 0;
    document.getElementById("vramFill").style.width = pct + "%";
    document.getElementById("vramText").textContent = `${t.vram_used_mb} / ${t.vram_total_mb} MiB (${pct}%)`;
    document.getElementById("gpuStats").textContent = `Util ${t.gpu_util_pct}% · ${t.temp_c}°C · ${t.power_w}W`;
  }
}

function renderComfy(c) {
  if (!c) return;
  state.comfy = c;
  document.getElementById("dotWs").className = "dot" + (c.ws_connected ? " ok" : "");
  document.getElementById("txtWs").textContent = c.ws_connected ? `Node: ${c.active_node_label || "Idle"}` : "WS Reconnecting";
  state.comfyQueueRemaining = c.queue_remaining || 0;
  updateQueueBadge();
  renderStages(state.job);
  if (typeof updateActivityDrawerState === "function") updateActivityDrawerState();
}

function _isActivityLogVisible() {
  const card = document.getElementById("studioStatusCard");
  if (!card) return true;
  if (card.classList.contains("drawer-floating")) return card.classList.contains("drawer-open");
  return state.activeView === "create" && state.createMode !== "studio";
}

function flushLogsToDom() {
  const box = document.getElementById("logBox");
  if (!box) return;
  box.textContent = (state._logLines || []).join("\n");
  box.scrollTop = box.scrollHeight;
  state._logsDirty = false;
}

function appendLog(line) {
  if (!Array.isArray(state._logLines)) state._logLines = [];
  state._logLines.push(String(line ?? ""));
  if (state._logLines.length > 250) state._logLines.shift();
  if (!_isActivityLogVisible()) {
    state._logsDirty = true;
    return;
  }
  flushLogsToDom();
}

function renderProfilesList(profiles, preferFile = null) {
  state.profiles = profiles || [];
  const opts = state.profiles.map(p => `<option value="${esc(p.file)}">${esc(p.name)}${p.builtin ? "" : " (custom)"}</option>`).join("");
  ["profileSel", "profEditSel", "npProfile", "epProfile"].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    const prev = el.value;
    el.innerHTML = (id === "npProfile" || id === "epProfile" ? `<option value="">(None / Default)</option>${opts}` : opts);
    if (preferFile && state.profiles.some(p => p.file === preferFile)) el.value = preferFile;
    else if (prev && [...el.options].some(o => o.value === prev)) el.value = prev;
    else if (id === "profileSel" && state.laptopProfile && state.profiles.some(p => p.file === "laptop_klein.json")) el.value = "laptop_klein.json";
    else if (id === "profileSel" && state.profiles.some(p => p.file === "hd2d_monster_sprite.json")) el.value = "hd2d_monster_sprite.json";
  });
  const activeProj = getActiveProject();
  if (activeProj && activeProj.default_profile && state.profiles.some(p => p.file === activeProj.default_profile)) {
    document.getElementById("profileSel").value = activeProj.default_profile;
  }
}

async function renderCharactersDropdowns() {
  try {
    const r = await fetch("/api/characters");
    if (!r.ok) return;
    const d = await r.json();
    state.characters = d.characters || [];
    const opts = `<option value="">None (use sprite appearance)</option>` + state.characters.map(c =>
      `<option value="${esc(c.character_id)}">${esc(c.display_name || c.character_id)}</option>`
    ).join("");
    ["kitCharSel", "animCharSel", "dirCharIdentitySel", "avCharSel"].forEach(id => {
      const sel = document.getElementById(id);
      if (!sel) return;
      const cur = sel.value;
      sel.innerHTML = opts;
      if (cur && state.characters.some(c => c.character_id === cur)) sel.value = cur;
    });
  } catch (_) {}
}

async function loadProfileIntoEditor(filename) {
  if (!filename) return;
  const statusEl = document.getElementById("profStatus");
  const r = await fetch(`/api/profiles/${encodeURIComponent(filename)}`);
  if (!r.ok) { statusEl.style.color = "var(--red)"; statusEl.textContent = await r.text(); return; }
  const d = await r.json();
  document.getElementById("profName").value = d.profileName || "";
  document.getElementById("profDesc").value = d.description || "";
  document.getElementById("profWidth").value = d.width ?? 768;
  document.getElementById("profHeight").value = d.height ?? 768;
  document.getElementById("profExportSize").value = d.exportSize ?? 384;
  document.getElementById("profPadMargin").value = d.padMargin ?? 16;
  document.getElementById("profPixelGrid").value = d.pixelArtGrid ?? 0;
  document.getElementById("profCutout").value = d.cutout || "birefnet";
  document.getElementById("profPrefix").value = d.stylePrefix || "";
  document.getElementById("profNeg").value = d.negativePrompt || "";
  state.editingProfileMeta = {
    quant: d.quant || "nvfp4",
    steps: d.steps ?? 20,
    cfg: d.cfg ?? 3.5,
    easyCache: d.easyCache ?? 0.15,
    noLightning: d.noLightning ?? true,
    mode: d.mode || "concept",
    assetCategory: d.assetCategory || d.category || "",
    cameraLock: d.cameraLock || "",
    negativeLock: d.negativeLock || "",
    anchor: d.anchor || "",
    pixelColors: d.pixelColors != null ? d.pixelColors : null,
    builtin: !!d.builtin,
    file: d.file || filename,
  };
  document.getElementById("profDelBtn").disabled = !!d.builtin;
  statusEl.style.color = "var(--muted)";
  statusEl.textContent = d.builtin ? `Loaded built-in (${d.file})` : `Loaded custom (${d.file})`;
}

function populateJobsSelect(jobs) {
  state.jobs = jobs || [];
  const sel = document.getElementById("jobSelect");
  const prev = state.selectedJobId || sel.value;
  const proj = getActiveProject();
  const showAll = !!document.getElementById("libAllProjectsCb")?.checked;
  let visibleJobs = state.jobs;
  if (!showAll && proj) {
    const linkedSet = new Set(Array.isArray(proj.linked_jobs) ? proj.linked_jobs : []);
    visibleJobs = state.jobs.filter(j => linkedSet.has(j.job_id));
  }
  sel.innerHTML = visibleJobs.length
    ? visibleJobs.map(j => `<option value="${esc(j.job_id)}">${esc(j.job_id)} (${j.fusions_count ? `${j.fusions_count}k` : `${j.stills_count}s`} / ${j.anims_count}a)</option>`).join("")
    : `<option value="">${!showAll && proj ? "No linked jobs in project" : "No studio jobs yet"}</option>`;
  if (prev && visibleJobs.some(j => j.job_id === prev)) sel.value = prev;
  else if (visibleJobs.length) {
    state.selectedJobId = visibleJobs[0].job_id;
    sel.value = state.selectedJobId;
  } else {
    state.selectedJobId = "";
    sel.value = "";
  }

  const epAttach = document.getElementById("epAttachJobSel");
  if (epAttach) {
    epAttach.innerHTML = state.jobs.length
      ? state.jobs.map(j => `<option value="${esc(j.job_id)}">${esc(j.job_id)}</option>`).join("")
      : `<option value="">No jobs</option>`;
  }
}

function populateCreateSourcePickers() {
  const stills = state.assets.filter(a => a.kind === "still" && a.status === "ready");
  const optHtml = stills.length
    ? stills.map(a => {
        const jid = a.job_id || state.selectedJobId || "";
        return `<option value="${esc(jid)}||${esc(a.file)}" data-url="${esc(a.preview_url)}">${esc(a.name)} [${esc(jid.slice(0, 18))}]</option>`;
      }).join("")
    : `<option value="">No ready sprites loaded yet</option>`;

  ["kitSpriteSel", "animSpriteSel", "idHeroSrcSel", "dirSpriteSel"].forEach(id => {
    const sel = document.getElementById(id);
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = optHtml;
    if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
  });

  const modHeroSel = document.getElementById("modHeroSpriteSel");
  if (modHeroSel) {
    const prev = modHeroSel.value;
    const spriteOpts = stills.length
      ? stills.map(a => {
          const jid = a.job_id || state.selectedJobId || "";
          return `<option value="${esc(jid)}||${esc(a.file)}" data-url="${esc(a.preview_url)}">${esc(a.name)} [${esc(jid.slice(0, 18))}]</option>`;
        }).join("")
      : "";
    modHeroSel.innerHTML = `${spriteOpts}<option value="">(None — Starter Placeholder Geometry)</option>`;
    if (prev && [...modHeroSel.options].some(o => o.value === prev)) modHeroSel.value = prev;
    else if (stills.length) modHeroSel.selectedIndex = 0;
  }

  const endSel = document.getElementById("animEndSel");
  if (endSel) {
    const prev = endSel.value;
    const poseOpts = stills.map(a => {
      const jid = a.job_id || state.selectedJobId || "";
      const tag = a.name.includes("attack") ? " ★ attack pose" : "";
      return `<option value="${esc(jid)}||${esc(a.file)}" data-url="${esc(a.preview_url)}">${esc(a.name)}${tag} [${esc(jid.slice(0, 15))}]</option>`;
    }).join("");
    endSel.innerHTML = `<option value="">Single-frame motion (no end keyframe)</option>${poseOpts}`;
    if (prev && [...endSel.options].some(o => o.value === prev)) endSel.value = prev;
  }

  updateSourceThumb("kitSpriteSel", "kitSrcPreview", "Hero");
  updateSourceThumb("dirSpriteSel", "dirSrcPreview", "Hero");
  updateSourceThumb("modHeroSpriteSel", "modSrcPreview", "Hero");
  updateSourceThumb("animSpriteSel", "animSrcPreview", "Start");
  updateSourceThumb("animEndSel", "animEndPreview", "End");
}

function updateSourceThumb(selectId, boxId, placeholder) {
  const sel = document.getElementById(selectId);
  const box = document.getElementById(boxId);
  if (!sel || !box) return;
  const opt = sel.options[sel.selectedIndex];
  const url = opt && opt.dataset ? opt.dataset.url : "";
  box.innerHTML = url ? `<img src="${esc(url)}" alt="preview">` : `<span class="field-hint">${esc(placeholder)}</span>`;
}

const _ANIM_END_KEYFRAME_PRESETS = new Set(["attack", "death", "hurt", "transition_one_way"]);

function updateAnimEndKeyframeRow() {
  const preset = document.getElementById("animPresetSel").value;
  const singleStart = document.getElementById("animVideoBackendSel")?.value === "wan2.2-5b";
  document.getElementById("animEndKeyframeRow").style.display = !singleStart && _ANIM_END_KEYFRAME_PRESETS.has(preset) ? "" : "none";
  document.getElementById("animQualityRow").style.display = singleStart ? "none" : "";
  const customPose = document.getElementById("animUseMannequinChk");
  if (customPose) customPose.disabled = singleStart;
}

function getVisibleAssets() {
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  return state.assets.filter(a => {
    if (q) {
      const hay = `${a.name} ${a.file || ""} ${a.job_id || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    if (state.filter === "approved" && a.review_state !== "approved") return false;
    if (state.filter === "pending" && a.review_state !== "pending") return false;
    if (state.filter === "rejected" && a.review_state !== "rejected") return false;
    if (state.filter === "still" && a.kind !== "still") return false;
    if (state.filter === "animation" && a.kind !== "animation") return false;
    if (state.filter === "clipped" && !a.edge_clipped) return false;
    if (state.filter === "flagged" && !state.selectedKeys.has(assetKey(a))) return false;
    return true;
  });
}

function updateActionButtons() {
  const selAssets = state.assets.filter(a => state.selectedKeys.has(assetKey(a)));
  const selStills = selAssets.filter(a => a.kind === "still");
  const selReady = selAssets.filter(a => a.status === "ready");
  const allReady = state.assets.filter(a => a.status === "ready");
  const approvedOnly = document.getElementById("exportApprovedOnly").checked;
  const approvedSel = selReady.filter(a => a.review_state === "approved");
  const approvedAll = allReady.filter(a => a.review_state === "approved");

  document.getElementById("approveSelBtn").disabled = selAssets.length === 0;
  document.getElementById("rejectSelBtn").disabled = selAssets.length === 0;
  document.getElementById("rerollSelBtn").disabled = selStills.length === 0;
  document.getElementById("promotePbrBtn").disabled = selStills.length === 0;

  if (approvedOnly) {
    const cnt = selReady.length > 0 ? approvedSel.length : approvedAll.length;
    document.getElementById("exportPackBtn").disabled = cnt === 0;
    document.getElementById("exportPackBtn").textContent = `Export Approved Pack (${cnt})`;
  } else {
    document.getElementById("exportPackBtn").disabled = allReady.length === 0;
    document.getElementById("exportPackBtn").textContent = selReady.length > 0
      ? `Export Selected (${selReady.length})`
      : `Export All Ready (${allReady.length})`;
  }
  document.getElementById("selStatusText").textContent = `${selAssets.length} selected`;
}

function renderCreatePreviewStrip() {
  if (typeof window.renderVariationStage === "function") window.renderVariationStage();
  const strip = document.getElementById("createPreviewStrip");
  if (!strip) return;
  const recent = state.assets.filter(a => a.status === "ready").slice(0, 6);
  if (!recent.length) {
    strip.innerHTML = `<div class="field-hint" style="grid-column:1/-1">No assets loaded in this workspace yet. Generate sprites above or link existing jobs in Projects.</div>`;
    return;
  }
  strip.innerHTML = recent.map(a => {
    const rev = a.review_state || "pending";
    const cls = rev === "approved" ? "teal" : (rev === "rejected" ? "red" : "");
    const ak = assetKey(a);
    return `
      <div style="background:var(--bg-elev);border:1px solid var(--line);border-radius:9px;padding:7px;display:flex;flex-direction:column;gap:5px;min-width:0">
        <div class="ref-img-box" style="cursor:pointer" data-open-lb="${esc(ak)}"><img src="${esc(a.preview_url)}" alt="${esc(a.name)}"></div>
        <div style="font-weight:600;font-size:11.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(a.name)}</div>
        <div style="display:flex;gap:4px;flex-wrap:wrap">
          <span class="pill ${cls}">${esc(rev)}</span>
          ${a.qa_score != null ? `<span class="pill">QA ${a.qa_score}</span>` : ""}
        </div>
        <div style="display:flex;gap:4px;flex-wrap:wrap;margin-top:auto">
          ${a.kind === "still" ? `<button type="button" class="btn btn-sm strip-dir-btn" data-key="${esc(ak)}" style="padding:2px 6px;font-size:10px">4/8-Dir</button>` : ""}
          <button type="button" class="btn btn-sm strip-light-btn" data-light-type="${a.kind === "animation" ? "job_animation" : "job_still"}" data-light-source="${esc(a.job_id || state.selectedJobId || "")}" data-light-item="${esc(a.id)}" style="padding:2px 6px;font-size:10px">2D Light</button>
        </div>
      </div>
    `;
  }).join("");
}

function renderAssets() {
  const grid = document.getElementById("assetGrid");
  let selCnt = 0, appCnt = 0, rejCnt = 0;
  state.assets.forEach(a => {
    if (state.selectedKeys.has(assetKey(a))) selCnt++;
    if (a.review_state === "approved") appCnt++;
    else if (a.review_state === "rejected") rejCnt++;
  });
  document.getElementById("flagCnt").textContent = String(selCnt);
  document.getElementById("appCnt").textContent = String(appCnt);
  document.getElementById("rejCnt").textContent = String(rejCnt);

  const visible = getVisibleAssets();
  const visAllSel = visible.length > 0 && visible.every(a => state.selectedKeys.has(assetKey(a)));
  document.getElementById("toggleAllBtn").textContent = visAllSel ? "Clear Selection" : "Select All";

  if (!visible.length) {
    grid.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--muted);padding:32px">No assets match the current workspace or filter criteria.</div>`;
  } else {
    const activeProj = getActiveProject();
    grid.innerHTML = visible.map(a => {
      const k = assetKey(a);
      const isSel = state.selectedKeys.has(k);
      const badges = [];

      // Human approval badge (explicitly separated from AI recommendation)
      if (a.review_state === "approved") {
        const who = a.approval_source === "human" ? "Human" : (a.approval_source === "agent" ? "Agent" : "");
        badges.push(`<span class="pill teal">APPROVED${who ? ` · ${who}` : ""}</span>`);
      } else if (a.review_state === "rejected") {
        badges.push(`<span class="pill red">REJECTED</span>`);
      } else {
        badges.push(`<span class="pill">Pending Review</span>`);
      }

      // Separate AI recommendation badge (never conflated with approval)
      if (a.agent_recommendation && a.agent_recommendation.state) {
        const rec = a.agent_recommendation.state;
        const rc = rec === "approve" ? "amber" : (rec === "reject" ? "red" : "amber");
        badges.push(`<span class="pill ${rc}" title="${esc(a.agent_recommendation.note || "Agent QA recommendation")}">Agent: ${esc(rec)}</span>`);
      }

      if (a.qa_score != null) {
        const qCls = a.qa_score >= 85 ? "teal" : (a.qa_score >= 65 ? "amber" : "red");
        badges.push(`<span class="pill ${qCls}" title="${esc((a.qa_flags || []).join(", ") || "No flags")}">QA ${a.qa_score} (${esc(a.qa_grade || "?")})</span>`);
      }
      if (a.edge_clipped) badges.push(`<span class="pill red">Clipped</span>`);
      if (a.kind === "animation") badges.push(`<span class="pill accent">Anim</span>`);

      const pinBtn = activeProj && a.file
        ? `<button type="button" class="btn btn-sm pin-ref-btn" data-key="${esc(k)}">Pin Ref</button>`
        : "";
      const animBtn = a.kind === "still"
        ? `<button type="button" class="btn btn-sm use-anim-btn" data-key="${esc(k)}">Animate</button>`
        : "";
      const dirBtn = a.kind === "still"
        ? `<button type="button" class="btn btn-sm use-dir-btn" data-key="${esc(k)}">4/8-Dir</button>`
        : "";
      const refBtn = `<button type="button" class="btn btn-sm" data-wb-type="${a.kind === "animation" ? "job_animation" : "job_still"}" data-wb-source="${esc(a.job_id || state.selectedJobId || "")}" data-wb-item="${esc(a.id)}">Refine</button>`;
      const lightBtn = `<button type="button" class="btn btn-sm handoff-light-btn" data-light-type="${a.kind === "animation" ? "job_animation" : "job_still"}" data-light-source="${esc(a.job_id || state.selectedJobId || "")}" data-light-item="${esc(a.id)}">2D Light</button>`;

      return `
        <article class="asset-card ${isSel ? "selected" : ""}">
          <div class="asset-thumb" data-key="${esc(k)}">
            <label class="cb-float" onclick="event.stopPropagation()">
              <input type="checkbox" class="flag-cb" data-key="${esc(k)}" ${isSel ? "checked" : ""}> Select
            </label>
            <img src="${esc(a.preview_url)}" alt="${esc(a.name)}" loading="lazy">
          </div>
          <div class="asset-body">
            <div class="asset-title-row">
              <strong class="asset-name" title="${esc(a.name)}">${esc(a.name)}</strong>
              <button type="button" class="btn btn-sm cmp-a-btn" data-key="${esc(k)}" title="Compare Slot A/B">Compare</button>
            </div>
            <div class="badges-row">${badges.join("")}</div>
            <div class="asset-meta">${esc(a.job_id || "")}${a.width ? ` · ${a.width}×${a.height}` : ""}${a.frames ? ` · ${a.frames}f` : ""}</div>
            <div class="asset-actions">
              <button type="button" class="btn btn-teal btn-sm single-approve-btn" data-key="${esc(k)}">Approve</button>
              <button type="button" class="btn btn-danger btn-sm single-reject-btn" data-key="${esc(k)}">Reject</button>
              ${refBtn}
              ${lightBtn}
              ${dirBtn}
              ${animBtn}
              ${pinBtn}
            </div>
          </div>
        </article>
      `;
    }).join("");
  }

  const proj = getActiveProject();
  if (state.libraryScope === "project" && proj) {
    document.getElementById("jobSummaryText").textContent =
      `Project "${proj.name}" · Showing ${visible.length} of ${state.assets.length} linked assets across ${proj.linked_jobs.length} job(s).`;
  } else {
    document.getElementById("jobSummaryText").textContent =
      `Job ${state.selectedJobId || "none"} · Showing ${visible.length} of ${state.assets.length} asset(s).`;
  }

  populateCreateSourcePickers();
  renderCreatePreviewStrip();
  updateActionButtons();
}

async function refreshActiveAssets() {
  const proj = getActiveProject();
  document.getElementById("scopeProjectBtn").classList.toggle("active", state.libraryScope === "project");
  document.getElementById("scopeJobBtn").classList.toggle("active", state.libraryScope === "job");

  if (state.libraryScope === "project" && proj) {
    const r = await fetch(`/api/projects/${encodeURIComponent(proj.id)}/assets`);
    if (r.ok) {
      const d = await r.json();
      state.projectAssetsData = d;
      state.assets = (d.assets || []).map(a => ({ ...a, job_id: a.job_id }));
      state.summary = null;
      state.manifestMeta = {};
      if (!state.selectedJobId && proj.linked_jobs && proj.linked_jobs.length) {
        state.selectedJobId = proj.linked_jobs[0];
        document.getElementById("jobSelect").value = state.selectedJobId;
      }
      renderAssets();
      return;
    }
  }
  await loadJobAssets(state.selectedJobId);
}

async function loadJobAssets(jobId) {
  if (!jobId) {
    state.assets = [];
    state.summary = null;
    state.manifestMeta = {};
    renderAssets();
    return;
  }
  state.selectedJobId = jobId;
  const sel = document.getElementById("jobSelect");
  if (sel && [...sel.options].some(o => o.value === jobId)) sel.value = jobId;
  const r = await fetch(`/api/job_assets/${encodeURIComponent(jobId)}`);
  if (r.ok) {
    const d = await r.json();
    state.assets = (d.assets || []).map(a => ({ ...a, job_id: jobId }));
    state.summary = d.summary || null;
    state.manifestMeta = d.manifest_meta || {};
    renderAssets();
  }
}

function ensureCompareDefaults() {
  const keys = state.assets.map(assetKey);
  if (!keys.length) return;
  if (!state.compareKeyA || !keys.includes(state.compareKeyA)) state.compareKeyA = keys[0];
  if (!state.compareKeyB || !keys.includes(state.compareKeyB)) state.compareKeyB = keys[Math.min(1, keys.length - 1)];
}

function renderCompareSlot(selectId, bodyId, chosenKey, onPick) {
  const sel = document.getElementById(selectId);
  const body = document.getElementById(bodyId);
  sel.innerHTML = state.assets.length
    ? state.assets.map(a => {
        const k = assetKey(a);
        return `<option value="${esc(k)}">${esc(a.name)} [${esc(a.job_id || "")}]</option>`;
      }).join("")
    : `<option value="">No assets loaded</option>`;
  if (chosenKey && [...sel.options].some(o => o.value === chosenKey)) sel.value = chosenKey;
  sel.onchange = (e) => onPick(e.target.value);

  const asset = state.assets.find(a => assetKey(a) === sel.value);
  if (!asset) {
    body.innerHTML = `<div class="field-hint" style="margin-top:12px">Select a project or job in Library to compare assets.</div>`;
    return;
  }
  const qm = asset.qa_metrics || {};
  const rec = asset.agent_recommendation && asset.agent_recommendation.state
    ? `${asset.agent_recommendation.state}${asset.agent_recommendation.note ? " — " + asset.agent_recommendation.note : ""}`
    : "None";
  body.innerHTML = `
    <div class="compare-stage"><img src="${esc(asset.preview_url)}" alt="${esc(asset.name)}"></div>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap">
      <strong>${esc(asset.name)}</strong>
      <div style="display:flex;gap:6px">
        <button type="button" class="btn btn-teal btn-sm" data-cmp-approve="${esc(assetKey(asset))}">Approve</button>
        <button type="button" class="btn btn-danger btn-sm" data-cmp-reject="${esc(assetKey(asset))}">Reject</button>
      </div>
    </div>
    <div class="kv-list">
      <span class="kv-k">Job</span><span>${esc(asset.job_id || "")}</span>
      <span class="kv-k">Human Review</span><span><strong>${esc(asset.review_state || "pending")}</strong>${asset.approval_source ? ` (${esc(asset.approval_source)})` : ""}</span>
      <span class="kv-k">Agent Advisory</span><span>${esc(rec)}</span>
      <span class="kv-k">QA Score</span><span>${asset.qa_score != null ? `${asset.qa_score}/100 (Grade ${esc(asset.qa_grade)})` : "Not checked yet"}</span>
      <span class="kv-k">QA Flags</span><span>${esc((asset.qa_flags || []).join(", ") || "None")}</span>
      ${qm.palette_similarity != null ? `<span class="kv-k">Palette Match</span><span>${qm.palette_similarity}</span>` : ""}
      ${qm.accent_retention != null ? `<span class="kv-k">Accent Retention</span><span>${qm.accent_retention}</span>` : ""}
      ${qm.canvas_mask_iou != null ? `<span class="kv-k">Pose IOU</span><span>${qm.canvas_mask_iou}</span>` : ""}
      ${qm.loop_seam_diff != null ? `<span class="kv-k">Loop Seam Diff</span><span>${qm.loop_seam_diff}</span>` : ""}
      <span class="kv-k adv-only">Technical</span><span class="adv-only">seed ${asset.seed ?? "?"} · ${esc(asset.quant || "")} · ${asset.width || "?"}×${asset.height || "?"}</span>
    </div>
  `;
}

function renderCompareView() {
  renderCompareSlot("compareSelA", "compareBodyA", state.compareKeyA, k => { state.compareKeyA = k; renderCompareView(); });
  renderCompareSlot("compareSelB", "compareBodyB", state.compareKeyB, k => { state.compareKeyB = k; renderCompareView(); });
}

function renderProjectsView() {
  const container = document.getElementById("projectsListContainer");
  if (!state.projects.length) {
    container.innerHTML = `<div class="field-hint">No projects created yet. Click <strong>+ New Project</strong> to create your first game workspace.</div>`;
  } else {
    container.innerHTML = state.projects.map(p => {
      const isInsp = p.id === state.inspectProjectId;
      const isAct = p.id === state.activeProjectId;
      const sw = (p.palette || []).slice(0, 6).map(c => `<span class="swatch" style="background:${esc(c)}"></span>`).join("");
      return `
        <div class="proj-card ${isInsp ? "active" : ""}" data-pid="${esc(p.id)}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
            <strong>${esc(p.name)}</strong>
            <div style="display:flex;gap:5px;align-items:center">
              ${isAct ? `<span class="pill teal">Active</span>` : ""}
              <span class="pill accent">${esc(String(p.target_engine || "godot4").toUpperCase())}</span>
            </div>
          </div>
          <div class="field-hint">${esc(p.description || "No description")}</div>
          <div class="proj-meta-row">
            <span class="pill">${esc(p.perspective || "2d_side")}</span>
            <span class="pill">${p.default_resolution || 512}px</span>
            <span class="pill">${p.job_count || 0} jobs · ${p.reference_count || 0} refs · ${p.character_count || 0} chars</span>
            <span class="swatches">${sw}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  const proj = state.projects.find(p => p.id === state.inspectProjectId) || getActiveProject() || state.projects[0] || null;
  const emptyEl = document.getElementById("projectDetailEmpty");
  const bodyEl = document.getElementById("projectDetailBody");
  if (!proj) {
    emptyEl.style.display = "";
    bodyEl.style.display = "none";
    return;
  }
  state.inspectProjectId = proj.id;
  emptyEl.style.display = "none";
  bodyEl.style.display = "";

  document.getElementById("epName").value = proj.name || "";
  document.getElementById("epDesc").value = proj.description || "";
  document.getElementById("epProfile").value = proj.default_profile || "";
  document.getElementById("epEngine").value = proj.target_engine || "godot4";
  document.getElementById("epPersp").value = proj.perspective || "2d_side";
  document.getElementById("epRes").value = proj.default_resolution || 512;
  document.getElementById("epPalette").value = (proj.palette || []).join(", ");
  document.getElementById("epNotes").value = proj.notes || "";

  const sg = proj.style_guide || {};
  document.getElementById("epStyleEnabled").checked = sg.enabled !== false;
  document.getElementById("epStyleArtDir").value = sg.art_direction || "";
  document.getElementById("epStyleLighting").value = sg.lighting || "";
  document.getElementById("epStyleProportions").value = sg.proportions || "";
  document.getElementById("epStyleMaterials").value = sg.materials || "";
  document.getElementById("epStyleCameraNotes").value = sg.camera_notes || "";
  document.getElementById("epStyleShading").value = sg.shading_style || "auto";
  document.getElementById("epStyleLineStyle").value = sg.line_style || "none";
  document.getElementById("epStyleStrength").value = sg.style_strength || "balanced";
  document.getElementById("epStyleOutlinePx").value = String(sg.outline_px ?? 0);
  document.getElementById("epStyleOutlineMode").value = sg.outline_mode || "outer";
  document.getElementById("epStyleOutlineColor").value = sg.outline_color || "#141820";
  const plVal = Number(sg.palette_lock_strength ?? 0);
  document.getElementById("epStylePaletteLock").value = String(plVal);
  document.getElementById("epStylePaletteLockVal").textContent = `${Math.round(plVal * 100)}%`;
  document.getElementById("epStyleLoraStrength").value = String(sg.lora_strength ?? 0.75);
  document.getElementById("epStyleNegatives").value = sg.negative_guardrails || "";
  document.getElementById("epStyleUseRefs").checked = sg.use_style_references !== false;
  refreshAvailableLoras(sg.lora_name || "");

  const refs = proj.references || [];
  document.getElementById("epRefCnt").textContent = String(refs.length);
  document.getElementById("epRefsGrid").innerHTML = refs.length
    ? refs.map(r => {
        let imgUrl = "";
        if (r.custom_file) {
          imgUrl = `/api/projects/${encodeURIComponent(proj.id)}/style_refs/${encodeURIComponent(r.custom_file)}`;
        } else if (r.job_id && r.filename) {
          imgUrl = `/assets/${encodeURIComponent(r.job_id)}/${encodeURIComponent(r.filename)}`;
        }
        return `
          <div class="ref-card">
            <div class="ref-img-box">${imgUrl ? `<img src="${esc(imgUrl)}" alt="${esc(r.label)}">` : `<span>${esc(r.role || "Ref")}</span>`}</div>
            <strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(r.label || r.filename || r.custom_file || r.character_id)}</strong>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
              <span class="pill" style="font-size:10px">${esc(r.role || "style")}</span>
              <button type="button" class="btn btn-sm rm-ref-btn" data-pid="${esc(proj.id)}" data-jid="${esc(r.job_id || "")}" data-fn="${esc(r.filename || "")}" data-cid="${esc(r.character_id || "")}" data-cf="${esc(r.custom_file || "")}" data-wk="${esc(r.world_kit_id || "")}" data-comp="${esc(r.component_id || "")}" data-dk="${esc(r.directional_kit_id || "")}" data-dir="${esc(r.direction || "")}" data-uk="${esc(r.ui_kit_id || "")}" data-vk="${esc(r.vfx_kit_id || "")}">Unpin</button>
            </div>
          </div>
        `;
      }).join("")
    : `<div class="field-hint">No style references pinned yet. Upload a Style Ref PNG above or click <strong>Pin Ref</strong> on any card in Library.</div>`;

  const jobs = proj.linked_jobs || [];
  document.getElementById("epJobsCnt").textContent = String(jobs.length);
  document.getElementById("epLinkedJobsList").innerHTML = jobs.length
    ? jobs.map(jid => `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:7px 10px;background:var(--bg-elev);border:1px solid var(--line);border-radius:8px">
          <span style="font-family:var(--font-mono);font-size:12px">${esc(jid)}</span>
          <div style="display:flex;gap:6px">
            <button type="button" class="btn btn-sm open-job-lib-btn" data-jid="${esc(jid)}">Inspect Job</button>
            <button type="button" class="btn btn-sm unlink-job-btn" data-pid="${esc(proj.id)}" data-jid="${esc(jid)}">Unlink</button>
          </div>
        </div>
      `).join("")
    : `<div class="field-hint">No jobs linked yet. Generate from Create or link an existing job above.</div>`;

  const chars = proj.linked_characters || [];
  document.getElementById("epCharsRow").innerHTML = chars.length
    ? `<strong>Linked Characters (${chars.length}):</strong> <div class="proj-meta-row">${chars.map(c => `<button type="button" class="pill teal ep-char-pill" data-epchar="${esc(c)}" title="Jump to character in Pose Kit" style="cursor:pointer;border:none">${esc(c)}</button>`).join("")}</div>`
    : `<div class="field-hint">No character identities linked yet.</div>`;

  if (typeof loadProjectSnapshots === "function" && proj.id !== window._lastSnapProjectId) {
    window._lastSnapProjectId = proj.id;
    loadProjectSnapshots(proj.id);
  }
}

async function applyReviewToKeys(keys, nextState) {
  if (!keys.length) return;
  const byJob = new Map();
  keys.forEach(k => {
    const idx = k.indexOf("::");
    if (idx < 0) return;
    const jid = k.slice(0, idx);
    const aid = k.slice(idx + 2);
    if (!byJob.has(jid)) byJob.set(jid, []);
    byJob.get(jid).push(aid);
  });
  for (const [jid, assetIds] of byJob.entries()) {
    const r = await fetch(`/api/jobs/${encodeURIComponent(jid)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ assetIds, state: nextState, updatedBy: "user" }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
  }
  showToast(`Marked ${keys.length} asset(s) as ${nextState}`, "ok");
  await refreshActiveAssets();
  if (state.activeView === "compare") renderCompareView();
}

function openLightboxByKey(key) {
  const asset = state.assets.find(a => assetKey(a) === key);
  if (!asset) return;
  document.getElementById("lbTitle").textContent = `${asset.name} (${asset.job_id || ""})`;
  document.getElementById("lbImg").src = asset.preview_url;
  const links = [];
  if (asset.sheet_url) links.push(`<a class="btn btn-sm" href="${esc(asset.sheet_url)}" target="_blank">Sheet PNG</a>`);
  if (asset.board_url) links.push(`<a class="btn btn-sm" href="${esc(asset.board_url)}" target="_blank">Frames Board</a>`);
  if (asset.synced_audio_url) {
    links.push(`<a class="btn btn-sm" href="${esc(asset.synced_audio_url)}" target="_blank">Synced Audio WAV</a>`);
    links.push(`<audio controls preload="metadata" src="${esc(asset.synced_audio_url)}" style="height:28px;vertical-align:middle"></audio>`);
  }
  document.getElementById("lbLinks").innerHTML = links.join("");
  const meta = [`Review: ${asset.review_state || "pending"}`];
  if (asset.qa_score != null) meta.push(`QA ${asset.qa_score}/100 (${asset.qa_grade})`);
  if (asset.qa_advisory) meta.push(asset.qa_advisory);
  if (asset.agent_recommendation && asset.agent_recommendation.state) {
    meta.push(`Agent recommendation: ${asset.agent_recommendation.state}${asset.agent_recommendation.note ? " — " + asset.agent_recommendation.note : ""}`);
  }
  if (asset.prompt) meta.push(asset.prompt);
  document.getElementById("lbMeta").textContent = meta.join(" · ");
  document.getElementById("lightbox").classList.add("open");
}

const _wsConn = { socket: null, connected: false, everConnected: false, attempts: 0, timer: null };

function _setWsOfflineUi(offline, retryMs = 0) {
  const banner = document.getElementById("wsOfflineBanner");
  if (banner) {
    banner.style.display = offline ? "block" : "none";
    if (offline) {
      const sec = retryMs > 0 ? ` in ${Math.max(1, Math.round(retryMs / 1000))}s` : "";
      banner.textContent = `Studio server disconnected — reconnecting${sec}...`;
    }
  }
  if (offline) {
    const dot = document.getElementById("dotComfy");
    const txt = document.getElementById("txtComfy");
    if (dot) dot.className = "dot err";
    if (txt) txt.textContent = "Studio Offline";
  }
}

function connectWs() {
  if (_wsConn.timer) {
    clearTimeout(_wsConn.timer);
    _wsConn.timer = null;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  _wsConn.socket = ws;
  ws.onopen = () => {
    const reconnected = _wsConn.everConnected;
    _wsConn.connected = true;
    _wsConn.everConnected = true;
    _wsConn.attempts = 0;
    _setWsOfflineUi(false);
    if (reconnected) {
      showToast("Reconnected to GameAssetStudio server", "ok");
    }
  };
  ws.onmessage = async (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (_) {
      return;
    }
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "snapshot") {
      const s = msg.data || {};
      if (s.capabilities?.laptop_profile && !state.laptopProfile) {
        state.laptopProfile = true;
        _setStillsTier("fast", 1);
        for (const id of ["tierPbr", "tierLight"]) {
          const button = document.getElementById(id);
          if (button) button.disabled = true;
        }
        const videoBackend = document.getElementById("animVideoBackendSel");
        if (videoBackend) {
          for (const option of videoBackend.options) option.disabled = option.value !== "wan2.2-5b";
          videoBackend.value = "wan2.2-5b";
          updateAnimEndKeyframeRow();
        }
        for (const id of ["audioEngineSel", "audioVoEngineSel", "avEngineSel", "audioMusicEngineSel"]) {
          const select = document.getElementById(id);
          if (!select) continue;
          for (const option of select.options) {
            option.disabled = !option.value.startsWith("procedural_");
            if (!option.disabled) select.value = option.value;
          }
        }
        if (typeof refreshAudioServiceStatus === "function") void refreshAudioServiceStatus();
      }
      const modDirty = typeof window._isModProDraftDirty === "function" && window._isModProDraftDirty();
      const scDirty = typeof window._isSceneDraftDirty === "function" && window._isSceneDraftDirty();
      const uilDirty = typeof window._isUiLayoutDraftDirty === "function" && window._isUiLayoutDraftDirty();
      state.projects = s.projects || [];
      state.uiPresets = s.ui_presets || [];
      state.uiKits = s.ui_kits || [];
      if (!uilDirty) state.uiLayouts = s.ui_layouts || [];
      state.worldKits = s.world_kits || [];
      state.vfxKits = s.vfx_kits || [];
      state.audioKits = s.audio_kits || [];
      state.voiceIdentities = s.voice_identities || [];
      state.directionalKits = s.directional_kits || [];
      state.animationRigs = s.animation_rigs || [];
      if (!modDirty) state.modularCharacters = s.modular_characters || [];
      if (!scDirty) state.scenes = s.scenes || [];
      if (modDirty || scDirty || uilDirty) {
        showToast("Preserved local unsaved editor draft across reconnect", "warn");
      }
      renderProfilesList(s.profiles || []);
      renderTelemetry(s.telemetry);
      renderComfy(s.comfy);
      state.job = s.job;
      renderQueue(s.queue);
      renderStages(state.job);
      state._logLines = (s.logs || []).slice(-250);
      if (_isActivityLogVisible()) {
        flushLogsToDom();
      } else {
        state._logsDirty = true;
      }
      populateJobsSelect(s.jobs || []);
      if (state.job && state.job.job_id) state.selectedJobId = state.job.job_id;
      updateProjectSwitcherAndBanner();
      renderUiPresetsGrid();
      renderCustomIconsEditor();
      renderUiKitSelector();
      renderUiLayoutSelectors();
      renderWorldPropsEditor();
      renderWorldKitSelector();
      renderVfxKitSelector();
      if (typeof renderVoiceIdentitySelector === "function") renderVoiceIdentitySelector();
      if (typeof renderAudioKitSelector === "function") renderAudioKitSelector();
      renderDirCharSelector();
      renderModCharRigOptions();
      renderModCharSelector();
      if (state.activeCategory === "ui_kits") {
        if (state.uikSubMode === "builder") {
          if (!uilDirty) renderUiLayoutBuilder();
        } else {
          renderUiKitEditor();
        }
      }
      if (state.activeCategory === "tilesets" || state.activeCategory === "environments") renderWorldKitEditor();
      if (state.activeCategory === "vfx") renderVfxKitEditor();
      if (state.activeCategory === "audio" && typeof renderAudioKitEditor === "function") renderAudioKitEditor();
      if (state.activeCategory === "characters" && state.charSubMode === "dir") renderDirCharEditor();
      if (state.activeCategory === "characters" && state.charSubMode === "mod" && !modDirty) renderModCharEditor();
      loadProfileIntoEditor(document.getElementById("profEditSel").value);
      await Promise.all([renderCharactersDropdowns(), refreshActiveAssets()]);
      _scheduleLibraryRefresh(false);
      if (typeof updateActivityDrawerState === "function") updateActivityDrawerState();
      if (state.activeView === "scenes" && !scDirty) renderScenesView();
      if (state.activeView === "projects") renderProjectsView();
    } else if (msg.type === "telemetry") {
      renderTelemetry(msg.data);
    } else if (msg.type === "comfy") {
      renderComfy(msg.data);
    } else if (msg.type === "job") {
      state.job = msg.data;
      renderStages(state.job);
      if (typeof updateActivityDrawerState === "function") updateActivityDrawerState();
    } else if (msg.type === "queue") {
      renderQueue(msg.data);
    } else if (msg.type === "log") {
      appendLog(msg.data.line);
    } else if (msg.type === "assets") {
      const activeProj = getActiveProject();
      const jid = msg.data.job_id;
      if (state.libraryScope === "project" && activeProj) {
        const knownJobs = Array.isArray(activeProj.linked_jobs) ? activeProj.linked_jobs : [];
        if (jid && (knownJobs.includes(jid) || state.assets.some(a => a.job_id === jid))) {
          const incoming = (msg.data.assets || []).map(a => ({ ...a, job_id: jid }));
          state.assets = [...state.assets.filter(a => a.job_id !== jid), ...incoming];
          state.assets.sort((a, b) => (Number(b.mtime || 0) - Number(a.mtime || 0)));
          renderAssets();
        } else {
          await refreshActiveAssets();
        }
      } else if (jid === state.selectedJobId) {
        state.assets = (msg.data.assets || []).map(a => ({ ...a, job_id: jid }));
        state.summary = msg.data.summary || null;
        state.manifestMeta = msg.data.manifest_meta || {};
        renderAssets();
      }
    } else if (msg.type === "jobs_list") {
      populateJobsSelect(msg.data || []);
    } else if (msg.type === "profiles_list") {
      renderProfilesList(msg.data || []);
    } else if (msg.type === "projects_list") {
      state.projects = msg.data || [];
      updateProjectSwitcherAndBanner();
      if (state.activeView === "projects") renderProjectsView();
      if (state.libraryScope === "project") await refreshActiveAssets();
      if (state.activeCategory === "ui_kits") {
        renderUiKitSelector();
        renderUiKitEditor();
      }
      if (state.activeCategory === "tilesets" || state.activeCategory === "environments") {
        renderWorldKitSelector();
        renderWorldKitEditor();
      }
      if (state.activeCategory === "vfx") {
        renderVfxKitSelector();
        renderVfxKitEditor();
      }
    } else if (msg.type === "ui_kits_list") {
      state.uiKits = msg.data || [];
      renderUiKitSelector();
      renderUiLayoutSelectors();
      if (state.activeCategory === "ui_kits") {
        if (state.uikSubMode === "builder") renderUiLayoutBuilder();
        else renderUiKitEditor();
      }
      _scheduleLibraryRefresh(false);
    } else if (msg.type === "ui_layouts_list") {
      state.uiLayouts = msg.data || [];
      renderUiLayoutSelectors();
      if (state.activeCategory === "ui_kits" && state.uikSubMode === "builder") renderUiLayoutBuilder();
      _scheduleLibraryRefresh(false);
    } else if (msg.type === "ui_presets_list") {
      state.uiPresets = msg.data || [];
      renderUiPresetsGrid();
    } else if (msg.type === "world_kits_list") {
      state.worldKits = msg.data || [];
      renderWorldKitSelector();
      if (state.activeCategory === "tilesets" || state.activeCategory === "environments") renderWorldKitEditor();
      if (state.activeView === "scenes") renderScenesView();
      _scheduleLibraryRefresh(false);
    } else if (msg.type === "vfx_kits_list") {
      state.vfxKits = msg.data || [];
      renderVfxKitSelector();
      if (state.activeCategory === "vfx") renderVfxKitEditor();
      if (state.activeView === "scenes") renderScenesView();
      _scheduleLibraryRefresh(false);
    } else if (msg.type === "audio_kits_list") {
      state.audioKits = msg.data || [];
      if (typeof renderAudioKitSelector === "function") renderAudioKitSelector();
      if (state.activeCategory === "audio" && typeof renderAudioKitEditor === "function") renderAudioKitEditor();
      if (typeof renderWbTimelineControls === "function") renderWbTimelineControls();
      if (state.activeView === "scenes") renderScenesView();
    } else if (msg.type === "voice_identities_list") {
      state.voiceIdentities = msg.data || [];
      if (typeof renderVoiceIdentitySelector === "function") renderVoiceIdentitySelector();
      if (state.activeCategory === "audio" && typeof renderAudioKitEditor === "function") renderAudioKitEditor();
    } else if (msg.type === "directional_kits_list") {
      state.directionalKits = msg.data || [];
      renderDirCharSelector();
      if (state.activeCategory === "characters" && state.charSubMode === "dir") renderDirCharEditor();
      if (state.activeView === "scenes") renderScenesView();
      _scheduleLibraryRefresh(false);
    } else if (msg.type === "animation_rigs_list") {
      state.animationRigs = msg.data || [];
      renderModCharRigOptions();
    } else if (msg.type === "modular_characters_list") {
      state.modularCharacters = msg.data || [];
      renderModCharSelector();
      if (state.activeCategory === "characters" && state.charSubMode === "mod") renderModCharEditor();
      _scheduleLibraryRefresh(false);
    } else if (msg.type === "scenes_list") {
      state.scenes = msg.data || [];
      if (state.activeView === "scenes") renderScenesView();
    }
  };
  ws.onerror = () => {
    try { ws.close(); } catch (_) {}
  };
  ws.onclose = () => {
    _wsConn.connected = false;
    _wsConn.attempts += 1;
    const delayMs = Math.min(15000, Math.round(1500 * Math.pow(1.7, Math.min(_wsConn.attempts - 1, 5))));
    _setWsOfflineUi(true, delayMs);
    _wsConn.timer = setTimeout(connectWs, delayMs);
  };
}

// Navigation & Switcher events
document.querySelectorAll("[data-view]").forEach(btn => {
  btn.onclick = () => setActiveView(btn.dataset.view);
});
document.getElementById("bannerManageProjBtn").onclick = () => setActiveView("projects");
document.getElementById("bannerOpenLibBtn").onclick = () => setActiveView("library");
document.getElementById("latestViewAllBtn").onclick = () => setActiveView("library");

document.getElementById("activeProjectSel").onchange = async (e) => {
  state.activeProjectId = e.target.value;
  try { localStorage.setItem("gas_active_project_id", state.activeProjectId); } catch (_) {}
  state.selectedKeys.clear();
  if (state.activeProjectId !== "__none__") state.libraryScope = "project";
  else state.libraryScope = "job";
  updateProjectSwitcherAndBanner();
  populateJobsSelect(state.jobs);
  await refreshActiveAssets();
  state.selectedUiKitId = "";
  state.uikPreviewLayout = "";
  state.selectedWorldKitId = "";
  state.selectedVfxKitId = "";
  renderUiKitSelector();
  renderWorldKitSelector();
  renderVfxKitSelector();
  if (state.activeCategory === "ui_kits") renderUiKitEditor();
  if (state.activeCategory === "tilesets" || state.activeCategory === "environments") renderWorldKitEditor();
  if (state.activeCategory === "vfx") renderVfxKitEditor();
  if (state.activeView === "projects") renderProjectsView();
};

document.getElementById("quickNewProjBtn").onclick = () => {
  setActiveView("projects");
  document.getElementById("newProjectFormBox").style.display = "";
  document.getElementById("npName").focus();
};

// Mode toggle
document.getElementById("modeSimpleBtn").onclick = () => setUiMode("simple");
document.getElementById("modeAdvBtn").onclick = () => setUiMode("advanced");
setUiMode((() => { try { return localStorage.getItem("gas_ui_mode") || "simple"; } catch (_) { return "simple"; } })());

// Category & submode switching
document.getElementById("catCharactersBtn").onclick = () => setActiveCategory("characters");
document.getElementById("catItemsBtn").onclick = () => setActiveCategory("items");
document.getElementById("catAnimationsBtn").onclick = () => setActiveCategory("animations");
document.getElementById("catUiKitsBtn").onclick = () => setActiveCategory("ui_kits");
document.getElementById("catTilesetsBtn").onclick = () => setActiveCategory("tilesets");
document.getElementById("catEnvironmentsBtn").onclick = () => setActiveCategory("environments");
document.getElementById("catVfxBtn").onclick = () => setActiveCategory("vfx");
const _catAudioEl = document.getElementById("catAudioBtn");
if (_catAudioEl) _catAudioEl.onclick = () => setActiveCategory("audio");
document.getElementById("charSubHeroBtn").onclick = () => setCharSubMode("hero");
document.getElementById("charSubKitBtn").onclick = () => setCharSubMode("kit");
document.getElementById("charSubDirBtn").onclick = () => setCharSubMode("dir");
document.getElementById("charSubModBtn").onclick = () => setCharSubMode("mod");

document.getElementById("kitSpriteSel").onchange = () => updateSourceThumb("kitSpriteSel", "kitSrcPreview", "Hero");
document.getElementById("dirSpriteSel").onchange = () => updateSourceThumb("dirSpriteSel", "dirSrcPreview", "Hero");
if (document.getElementById("modHeroSpriteSel")) document.getElementById("modHeroSpriteSel").onchange = () => updateSourceThumb("modHeroSpriteSel", "modSrcPreview", "Hero");
document.getElementById("animSpriteSel").onchange = () => updateSourceThumb("animSpriteSel", "animSrcPreview", "Start");
document.getElementById("animEndSel").onchange = () => updateSourceThumb("animEndSel", "animEndPreview", "End");
document.getElementById("animPresetSel").onchange = updateAnimEndKeyframeRow;

let _cachedVideoWorkflows = null;
async function refreshVideoWorkflowsUi(probe = false) {
  const backendSel = document.getElementById("animVideoBackendSel");
  const rowEl = document.getElementById("animWorkflowAudioRow");
  const cwfControls = document.getElementById("animCustomWorkflowControls");
  const wfSel = document.getElementById("animWorkflowIdSel");
  const badgeEl = document.getElementById("animBackendReadyBadge");
  if (!backendSel || !rowEl) return;
  const vb = backendSel.value;
  rowEl.style.display = (vb === "wan2.2" || vb === "wan2.2-5b") ? "none" : "";
  if (cwfControls) cwfControls.style.display = (vb === "custom_workflow" || vb === "minimax_h3") ? "" : "none";
  if (probe || !_cachedVideoWorkflows) {
    try {
      const r = await fetch(`/api/video_workflows?probe=${probe ? "1" : "0"}`);
      if (r.ok) _cachedVideoWorkflows = await r.json();
    } catch (_) {}
  }
  if (_cachedVideoWorkflows && wfSel) {
    const prev = wfSel.value;
    const list = _cachedVideoWorkflows.custom_workflows || [];
    const firstLabel = vb === "minimax_h3"
      ? "Auto (Built-in MiniMax H3 FL2VA + Audio Graph)"
      : "Select a saved or bundled API workflow...";
    wfSel.innerHTML = `<option value="">${esc(firstLabel)}</option>` + list.map(w => {
      const tag = w.bundled ? " [Bundled]" : " [Custom]";
      const aud = w.binding_report && w.binding_report.outputs_synced_audio ? " · +Audio" : "";
      return `<option value="${esc(w.id)}">${esc(w.name || w.id)}${tag}${aud}</option>`;
    }).join("");
    if (prev && list.some(w => w.id === prev)) wfSel.value = prev;
  }
  if (badgeEl && _cachedVideoWorkflows && _cachedVideoWorkflows.capabilities) {
    const caps = _cachedVideoWorkflows.capabilities;
    if (vb === "minimax_h3") {
      badgeEl.textContent = caps.minimax_h3_ready
        ? "ComfyUI H3 nodes/weights detected"
        : "Use ComfyUI 0.45+ H3 weights or import an Export (API) JSON below";
    } else if (vb === "ltx_video") {
      badgeEl.textContent = caps.ltx_video_ready ? "LTX-Video detected" : "Requires LTX-Video checkpoint in ComfyUI";
    } else {
      badgeEl.textContent = "";
    }
  }
}

const _animVbSelEl = document.getElementById("animVideoBackendSel");
if (_animVbSelEl) {
  _animVbSelEl.onchange = () => {
    updateAnimEndKeyframeRow();
    return refreshVideoWorkflowsUi(true);
  };
}
const _animUploadWfBtn = document.getElementById("animUploadWorkflowBtn");
const _animWfFileInp = document.getElementById("animWorkflowFileInput");
if (_animUploadWfBtn && _animWfFileInp) {
  _animUploadWfBtn.onclick = () => _animWfFileInp.click();
  _animWfFileInp.onchange = async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    ev.target.value = "";
    if (!file) return;
    try {
      const rawText = await file.text();
      const parsed = JSON.parse(rawText);
      const baseName = file.name.replace(/\.json$/i, "");
      const srcFpsInp = document.getElementById("animSourceFpsInput");
      const saveBody = { id: baseName, name: baseName, workflow: parsed };
      if (srcFpsInp && srcFpsInp.value !== "" && Number(srcFpsInp.value) > 0) {
        saveBody.source_fps = Number(srcFpsInp.value);
      }
      const r = await fetch("/api/video_workflows", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(saveBody),
      });
      if (!r.ok) { showToast(await r.text(), "err"); return; }
      const saved = (await r.json()).workflow;
      _cachedVideoWorkflows = null;
      await refreshVideoWorkflowsUi(false);
      const wfSel = document.getElementById("animWorkflowIdSel");
      if (wfSel && saved && saved.id) wfSel.value = saved.id;
      const hint = document.getElementById("animWorkflowBindHint");
      if (hint && saved && saved.binding_report) {
        const br = saved.binding_report;
        hint.textContent = `Saved '${saved.id}' (${br.node_count} nodes · start=${br.start_image_node || "token"} · prompt=${br.prompt_node || "token"} · audio=${br.outputs_synced_audio ? "yes" : "no"})`;
      }
      showToast(`Imported workflow '${saved.id}'`, "ok");
    } catch (err) {
      showToast(`Invalid JSON file: ${err.message || err}`, "err");
    }
  };
}

document.getElementById("toggleSaveIdentityBtn").onclick = () => {
  const el = document.getElementById("saveIdentityDrawer");
  el.style.display = el.style.display === "none" ? "" : "none";
};
document.getElementById("closeIdentityDrawerBtn").onclick = () => {
  document.getElementById("saveIdentityDrawer").style.display = "none";
};

document.getElementById("saveIdentitySubmitBtn").onclick = async () => {
  const srcVal = document.getElementById("idHeroSrcSel").value;
  if (!srcVal || !srcVal.includes("||")) { showToast("Select a hero sprite source first", "err"); return; }
  const [heroJobId, heroFile] = srcVal.split("||");
  const cid = document.getElementById("idCharSlug").value.trim();
  if (!cid) { showToast("Enter a Character ID slug", "err"); return; }
  const splitCsv = (s) => s.split(",").map(x => x.trim()).filter(Boolean);
  const proj = getActiveProject();
  const r = await fetch("/api/characters", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      characterId: cid,
      displayName: document.getElementById("idCharName").value.trim() || cid,
      heroJobId,
      heroFile,
      speciesArchetype: document.getElementById("idSpecies").value.trim(),
      anatomyTraits: splitCsv(document.getElementById("idAnatomy").value),
      equipment: splitCsv(document.getElementById("idEquipment").value),
      colorPalette: splitCsv((document.getElementById("idColorPalette") || { value: "" }).value),
      negativeLocks: splitCsv((document.getElementById("idNegativeLocks") || { value: "" }).value),
      projectId: proj ? proj.id : "",
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  showToast(`Saved character identity: ${cid}`, "ok");
  document.getElementById("saveIdentityDrawer").style.display = "none";
  await renderCharactersDropdowns();
};

const delIdBtn = document.getElementById("deleteIdentityBtn");
if (delIdBtn) {
  delIdBtn.onclick = async () => {
    const cid = document.getElementById("idCharSlug").value.trim() || document.getElementById("kitCharSel").value;
    if (!cid) { showToast("Enter or select a Character ID to delete", "err"); return; }
    if (!confirmDestructive(`Delete saved character identity "${cid}"?`)) return;
    const r = await fetch(`/api/characters/${encodeURIComponent(cid)}`, { method: "DELETE" });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    showToast(`Deleted character identity: ${cid}`, "ok");
    document.getElementById("saveIdentityDrawer").style.display = "none";
    await renderCharactersDropdowns();
  };
}

// Stills / Items tier & submit
function _setStillsTier(tier, defaultBatch) {
  state.tier = tier;
  document.getElementById("tierPbr")?.classList.toggle("active", tier === "pbr20");
  document.getElementById("tierLight")?.classList.toggle("active", tier === "lightning8");
  document.getElementById("tierFast")?.classList.toggle("active", tier === "fast");
  const bs = document.getElementById("batchSizeSel");
  if (bs && defaultBatch) bs.value = String(defaultBatch);
}
document.getElementById("tierPbr").onclick = () => _setStillsTier("pbr20", 4);
document.getElementById("tierLight").onclick = () => _setStillsTier("lightning8", 2);
if (document.getElementById("tierFast")) {
  document.getElementById("tierFast").onclick = () => _setStillsTier("fast", state.laptopProfile ? 1 : 8);
}
document.getElementById("sampleBtn").onclick = () => {
  document.getElementById("promptsInput").value = state.activeCategory === "items"
    ? "ruby_flask: Faceted crimson healing potion in crystal bottle with ornate brass stopper, crisp RPG inventory icon\nsapphire_blade: Enchanted cobalt runeblade with silver crossguard, clean studio lighting"
    : "ember_fox: Original volcanic ember fox beast, charred obsidian fur with glowing amber tail flame and rune markings, agile stance facing right\ncrystal_crab: Original glacial crystal bastion crab creature, faceted cyan ice carapace and glowing sapphire pincers in combat stance facing right";
};

document.getElementById("startStillsBtn").onclick = async () => {
  const proj = getActiveProject();
  const payload = {
    jobName: document.getElementById("stillsJobName").value || state.activeCategory,
    promptsText: document.getElementById("promptsInput").value,
    profile: document.getElementById("profileSel").value || "hd2d_monster_sprite.json",
    tier: state.tier,
    batchSize: Number(document.getElementById("batchSizeSel").value),
    autoReroll: Number(document.getElementById("rerollSel").value),
    seed: Number(document.getElementById("seedInput").value),
    projectId: proj ? proj.id : "",
    useProjectStyle: document.getElementById("stillsUseProjStyle") ? document.getElementById("stillsUseProjStyle").checked : true,
    useProjectStyleRefs: document.getElementById("stillsUseProjRefs") ? document.getElementById("stillsUseProjRefs").checked : true,
    excludeMaterials: document.getElementById("stillsExcludeMaterials") ? document.getElementById("stillsExcludeMaterials").checked : false,
    confirmLargeBatch: document.getElementById("stillsConfirmLarge") ? document.getElementById("stillsConfirmLarge").checked : false,
  };
  const r = await fetch("/api/run/stills", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedJobId = res.job_id;
  showToast(`Queued job ${res.job_id}`, "ok");
  await refreshActiveAssets();
};

function _applyPosePreset(targetPoses) {
  const wanted = new Set(targetPoses);
  document.querySelectorAll(".kit-pose-cb").forEach(cb => {
    cb.checked = wanted.has(cb.value);
  });
}
document.getElementById("kitPresetRpgBtn")?.addEventListener("click", () => _applyPosePreset(["front", "back", "attack_pose", "hurt_pose"]));
document.getElementById("kitPresetFighterBtn")?.addEventListener("click", () => _applyPosePreset(["idle_stance", "guard_block", "punch_strike", "kick_strike", "special_windup", "ko_knockdown"]));

document.getElementById("startKitBtn").onclick = async () => {
  const srcVal = document.getElementById("kitSpriteSel").value;
  if (!srcVal || !srcVal.includes("||")) { showToast("Select a source hero sprite first", "err"); return; }
  const [sourceJobId, sourceFile] = srcVal.split("||");
  const poses = [...document.querySelectorAll(".kit-pose-cb:checked")].map(el => el.value);
  if (!poses.length) { showToast("Choose at least one pose", "err"); return; }
  const proj = getActiveProject();
  const payload = {
    sourceJobId,
    sourceFile,
    poses,
    tier: document.getElementById("kitTierSel").value,
    quant: (document.getElementById("kitQuantSel") || { value: "auto" }).value,
    attackArchetype: (document.getElementById("kitAttackStyleSel") || { value: "" }).value,
    characterId: document.getElementById("kitCharSel").value,
    exportSize: Number((document.getElementById("kitExportSizeSel") || { value: 384 }).value),
    pixelArtGrid: Number((document.getElementById("kitPixelGridSel") || { value: 0 }).value),
    pixelColors: Number((document.getElementById("kitPixelColors") || { value: 48 }).value),
    autoReroll: Number((document.getElementById("kitRerollSel") || { value: 1 }).value),
    seed: Number(document.getElementById("kitSeed").value),
    projectId: proj ? proj.id : "",
  };
  if (document.getElementById("kitUseMannequinChk")?.checked) {
    const manCv = document.getElementById("poseMannequinCanvas");
    if (manCv) payload.poseGuideB64 = manCv.toDataURL("image/png");
    const manTxt = (document.getElementById("poseMannequinDesc")?.value || "").trim();
    if (manTxt) payload.poseGuidePrompt = manTxt;
    if (typeof window.getCustomPoseJoints === "function") {
      payload.poseJoints = window.getCustomPoseJoints();
    }
  }
  const r = await fetch("/api/run/character_kit", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedJobId = res.job_id;
  if (Array.isArray(res.warnings) && res.warnings.length) {
    showToast(`Queued pose kit ${res.job_id} (${res.warnings[0]})`, "warn");
  } else {
    showToast(`Queued pose kit ${res.job_id}`, "ok");
  }
  await refreshActiveAssets();
};

document.getElementById("startAnimBtn").onclick = async () => {
  const srcVal = document.getElementById("animSpriteSel").value;
  if (!srcVal || !srcVal.includes("||")) { showToast("Select a start sprite first", "err"); return; }
  const [sourceJobId, sourceFile] = srcVal.split("||");
  const proj = getActiveProject();
  const jobNameEl = document.getElementById("animJobName");
  const canScaleEl = document.getElementById("animCanonicalScale");
  const payload = {
    sourceJobId,
    sourceFile,
    preset: document.getElementById("animPresetSel").value,
    characterId: document.getElementById("animCharSel").value,
    prompt: document.getElementById("animPrompt").value,
    fps: Number((document.getElementById("animFpsSel") || { value: 12 }).value),
    targetFrames: Number((document.getElementById("animFramesSel") || { value: 16 }).value),
    cellSize: Number((document.getElementById("animCellSizeSel") || { value: 256 }).value),
    qualityTier: (document.getElementById("animQualitySel") || { value: "lightning4" }).value,
    loopMode: (document.getElementById("animLoopModeSel") || { value: "auto" }).value,
    cleanStrayIslands: (document.getElementById("animCleanIslandsSel") || { value: "auto" }).value,
    pixelArtGrid: Number((document.getElementById("animPixelGridSel") || { value: 0 }).value),
    pixelColors: Number((document.getElementById("animPixelColors") || { value: 48 }).value),
    jobName: jobNameEl ? jobNameEl.value.trim() : "",
    canonicalScale: canScaleEl ? canScaleEl.checked : undefined,
    seed: Number(document.getElementById("animSeed").value),
    projectId: proj ? proj.id : "",
  };
  const vbEl = document.getElementById("animVideoBackendSel");
  if (vbEl && vbEl.value && vbEl.value !== "wan2.2") {
    payload.videoBackend = vbEl.value;
  }
  if (payload.videoBackend && payload.videoBackend !== "wan2.2-5b") {
    const syncAudEl = document.getElementById("animSyncAudioChk");
    if (syncAudEl) payload.syncAudio = Boolean(syncAudEl.checked);
    const wfSelEl = document.getElementById("animWorkflowIdSel");
    if (wfSelEl && wfSelEl.value) payload.videoWorkflowId = wfSelEl.value;
    const srcFpsEl = document.getElementById("animSourceFpsInput");
    if (srcFpsEl && srcFpsEl.value !== "" && Number(srcFpsEl.value) > 0) {
      payload.sourceFps = Number(srcFpsEl.value);
    }
  }
  if (payload.videoBackend !== "wan2.2-5b" && document.getElementById("animUseMannequinChk")?.checked && typeof window.getCustomPoseJoints === "function") {
    payload.customPoseJoints = window.getCustomPoseJoints();
  }
  if (payload.videoBackend !== "wan2.2-5b" && _ANIM_END_KEYFRAME_PRESETS.has(payload.preset)) {
    const endVal = document.getElementById("animEndSel").value;
    if (endVal && endVal.includes("||")) {
      const [endJobId, endFile] = endVal.split("||");
      payload.endJobId = endJobId;
      payload.endFile = endFile;
    }
  }
  const r = await fetch("/api/run/animate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedJobId = res.job_id;
  showToast(`Queued animation ${res.job_id}`, "ok");
  await refreshActiveAssets();
};

const cancelJob = async () => {
  const payload = {};
  if (state.job && state.job.job_id) payload.jobId = state.job.job_id;
  const activeProj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const pid = (state.job && state.job.project_id) || (activeProj && activeProj.id) || "";
  if (pid) payload.projectId = pid;
  await fetch("/api/cancel", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  showToast("Cancel requested", "ok");
};
document.getElementById("stopBtn1").onclick = cancelJob;
document.getElementById("stopBtn2").onclick = cancelJob;
document.getElementById("stopBtn3").onclick = cancelJob;

// Profile Editor handlers
document.getElementById("profEditSel").onchange = (e) => loadProfileIntoEditor(e.target.value);
document.getElementById("profNewBtn").onclick = () => {
  document.getElementById("profName").value = "custom_style";
  document.getElementById("profDesc").value = "";
  document.getElementById("profWidth").value = 768;
  document.getElementById("profHeight").value = 768;
  document.getElementById("profExportSize").value = 384;
  document.getElementById("profPadMargin").value = 16;
  document.getElementById("profPixelGrid").value = 0;
  document.getElementById("profCutout").value = "birefnet";
  document.getElementById("profPrefix").value = "";
  document.getElementById("profNeg").value = "";
  state.editingProfileMeta = { quant: "nvfp4", steps: 20, cfg: 3.5, easyCache: 0.15, noLightning: true, mode: "concept", assetCategory: "", cameraLock: "", negativeLock: "", anchor: "", pixelColors: null, builtin: false, file: "" };
  document.getElementById("profDelBtn").disabled = true;
  document.getElementById("profStatus").textContent = "New profile template — click Save Profile";
};
async function submitProfile(asCopy) {
  const statusEl = document.getElementById("profStatus");
  let name = document.getElementById("profName").value.trim();
  if (!name) { statusEl.style.color = "var(--red)"; statusEl.textContent = "Profile Name required"; return; }
  if (asCopy && !name.endsWith("_custom")) name = `${name}_custom`;
  const payload = {
    profileName: name,
    description: document.getElementById("profDesc").value.trim(),
    mode: state.editingProfileMeta.mode || "concept",
    quant: state.editingProfileMeta.quant || "nvfp4",
    noLightning: state.editingProfileMeta.noLightning ?? true,
    steps: Number(state.editingProfileMeta.steps ?? 20),
    cfg: Number(state.editingProfileMeta.cfg ?? 3.5),
    easyCache: Number(state.editingProfileMeta.easyCache ?? 0.15),
    width: Number(document.getElementById("profWidth").value),
    height: Number(document.getElementById("profHeight").value),
    exportSize: Number(document.getElementById("profExportSize").value),
    padMargin: Number(document.getElementById("profPadMargin").value),
    pixelArtGrid: Number(document.getElementById("profPixelGrid").value),
    cutout: document.getElementById("profCutout").value,
    stylePrefix: document.getElementById("profPrefix").value.trim(),
    negativePrompt: document.getElementById("profNeg").value.trim(),
  };
  if (state.editingProfileMeta.assetCategory) payload.assetCategory = state.editingProfileMeta.assetCategory;
  if (state.editingProfileMeta.cameraLock) payload.cameraLock = state.editingProfileMeta.cameraLock;
  if (state.editingProfileMeta.negativeLock) payload.negativeLock = state.editingProfileMeta.negativeLock;
  if (state.editingProfileMeta.anchor) payload.anchor = state.editingProfileMeta.anchor;
  if (state.editingProfileMeta.pixelColors != null) payload.pixelColors = Number(state.editingProfileMeta.pixelColors);
  const r = await fetch("/api/profiles", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  if (!r.ok) { statusEl.style.color = "var(--red)"; statusEl.textContent = await r.text(); return; }
  const res = await r.json();
  const st = await (await fetch("/api/state")).json();
  renderProfilesList(st.profiles || [], res.file);
  await loadProfileIntoEditor(res.file);
  statusEl.style.color = "var(--teal)";
  statusEl.textContent = `Saved ${res.file}`;
}
document.getElementById("profSaveBtn").onclick = () => submitProfile(false);
document.getElementById("profCopyBtn").onclick = () => submitProfile(true);
document.getElementById("profDelBtn").onclick = async () => {
  const file = document.getElementById("profEditSel").value;
  if (!file) return;
  if (!confirmDestructive(`Delete custom profile "${file}"?`)) return;
  const r = await fetch(`/api/profiles/${encodeURIComponent(file)}`, { method: "DELETE" });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const st = await (await fetch("/api/state")).json();
  renderProfilesList(st.profiles || [], "hd2d_monster_sprite.json");
  await loadProfileIntoEditor(document.getElementById("profEditSel").value);
};

// Queue buttons
document.getElementById("queuePauseBtn").onclick = async () => {
  const paused = !!(state.queue && state.queue.paused);
  const r = await fetch(paused ? "/api/queue/resume" : "/api/queue/pause", { method: "POST" });
  if (r.ok) renderQueue(await r.json());
};
document.getElementById("queueStrip").addEventListener("click", async (e) => {
  const btn = e.target.closest(".q-del");
  if (!btn) return;
  if (!confirmDestructive(`Remove queued job "${btn.dataset.job}"?`)) return;
  const activeProj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const pidQ = activeProj && activeProj.id ? `?project_id=${encodeURIComponent(activeProj.id)}` : "";
  const r = await fetch(`/api/queue/${encodeURIComponent(btn.dataset.job)}${pidQ}`, { method: "DELETE" });
  if (r.ok) {
    const res = await r.json();
    if (res.queue) renderQueue(res.queue);
  }
});

// Library controls & delegation
document.getElementById("scopeProjectBtn").onclick = async () => {
  if (!getActiveProject()) { showToast("Select a workspace project first to browse all project assets", "err"); return; }
  state.libraryScope = "project";
  state.selectedKeys.clear();
  await refreshActiveAssets();
};
document.getElementById("scopeJobBtn").onclick = async () => {
  state.libraryScope = "job";
  state.selectedKeys.clear();
  await refreshActiveAssets();
};
document.getElementById("jobSelect").onchange = async (e) => {
  state.selectedJobId = e.target.value;
  state.libraryScope = "job";
  state.selectedKeys.clear();
  await refreshActiveAssets();
};
document.querySelectorAll("[data-filter]").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("[data-filter]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.filter = btn.dataset.filter;
    renderAssets();
  };
});
let _searchDebounceTimer = null;
document.getElementById("searchInput").oninput = () => {
  if (_searchDebounceTimer) clearTimeout(_searchDebounceTimer);
  _searchDebounceTimer = setTimeout(() => { _searchDebounceTimer = null; renderAssets(); }, 120);
};
document.getElementById("exportApprovedOnly").onchange = updateActionButtons;

document.getElementById("toggleAllBtn").onclick = () => {
  const vis = getVisibleAssets();
  const allSel = vis.length > 0 && vis.every(a => state.selectedKeys.has(assetKey(a)));
  vis.forEach(a => { if (allSel) state.selectedKeys.delete(assetKey(a)); else state.selectedKeys.add(assetKey(a)); });
  renderAssets();
};
document.getElementById("approveSelBtn").onclick = () => applyReviewToKeys([...state.selectedKeys], "approved");
document.getElementById("rejectSelBtn").onclick = () => applyReviewToKeys([...state.selectedKeys], "rejected");

document.getElementById("runQaBtn").onclick = async () => {
  const jobIds = [...new Set(state.assets.map(a => a.job_id).filter(Boolean))];
  if (!jobIds.length && state.selectedJobId) jobIds.push(state.selectedJobId);
  if (!jobIds.length) return;
  const btn = document.getElementById("runQaBtn");
  btn.disabled = true;
  btn.textContent = "Checking...";
  try {
    for (const jid of jobIds.slice(0, 10)) {
      await fetch(`/api/jobs/${encodeURIComponent(jid)}/qa?force=1`);
    }
    showToast(`Ran QA checks across ${Math.min(jobIds.length, 10)} job(s)`, "ok");
    await refreshActiveAssets();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Quality Check";
  }
};

async function triggerRerun(mode) {
  const selAssets = state.assets.filter(a => a.kind === "still" && state.selectedKeys.has(assetKey(a)));
  if (!selAssets.length) { showToast("Select one or more still cards first", "err"); return; }
  const firstJob = selAssets[0].job_id || state.selectedJobId;
  const names = selAssets.filter(a => (a.job_id || state.selectedJobId) === firstJob).map(a => a.name);
  const proj = getActiveProject();
  const r = await fetch("/api/run/rerun", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sourceJobId: firstJob, names, mode, projectId: proj ? proj.id : "" }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedJobId = res.job_id;
  showToast(`Queued ${mode} job ${res.job_id}`, "ok");
  await refreshActiveAssets();
}
document.getElementById("rerollSelBtn").onclick = () => triggerRerun("reroll");
document.getElementById("promotePbrBtn").onclick = () => triggerRerun("promote_pbr");
document.getElementById("copyFlaggedBtn").onclick = async () => {
  const names = state.assets.filter(a => state.selectedKeys.has(assetKey(a))).map(a => a.name);
  await navigator.clipboard.writeText(JSON.stringify(names));
  showToast(`Copied ${names.length} asset name(s) to clipboard`, "ok");
};

document.getElementById("exportPackBtn").onclick = async () => {
  const selReady = state.assets.filter(a => a.status === "ready" && state.selectedKeys.has(assetKey(a)));
  const pool = selReady.length ? selReady : state.assets.filter(a => a.status === "ready");
  const approvedOnly = document.getElementById("exportApprovedOnly").checked;
  const filtered = approvedOnly ? pool.filter(a => a.review_state === "approved") : pool;
  if (!filtered.length) { showToast("No matching ready assets to export", "err"); return; }

  const byJob = new Map();
  filtered.forEach(a => {
    const jid = a.job_id || state.selectedJobId;
    if (!jid) return;
    if (!byJob.has(jid)) byJob.set(jid, []);
    byJob.get(jid).push(a.id);
  });

  let res;
  const proj = getActiveProject();
  if (byJob.size === 1) {
    const [jobId, assetIds] = [...byJob.entries()][0];
    const r = await fetch("/api/export_pack", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jobId, assetIds: selReady.length ? assetIds : null, approvedOnly }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    res = await r.json();
  } else {
    const sources = [...byJob.entries()].map(([jobId, assetIds]) => ({ jobId, assetIds }));
    const r = await fetch("/api/export_character_pack", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        characterName: proj ? proj.name : "project_pack",
        sources,
        approvedOnly,
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    res = await r.json();
  }
  openKitExportBanner(`Exported ${res.sprites_exported || 0} sprites, ${res.animations_exported || 0} animations → ${res.pack_dir}`, res);
};
document.getElementById("exportBannerClose").onclick = () => document.getElementById("exportBanner").classList.remove("open");
document.getElementById("exportValidateBtn").onclick = async () => {
  const pid = window._lastExportPackId || "";
  if (!pid) { showToast("Export a ZIP pack first to validate its engine schema", "err"); return; }
  const badge = document.getElementById("exportValidateBadge");
  badge.style.display = "inline-flex";
  badge.className = "pill";
  badge.textContent = "Validating...";
  const r = await fetch("/api/packs/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ packId: pid }),
  });
  if (!r.ok) {
    badge.className = "pill warn";
    badge.textContent = "Validation error";
    showToast(await r.text(), "err");
    return;
  }
  const d = await r.json();
  const engLabel = (d.detected_engines || []).join(", ") || "generic";
  if (d.valid) {
    badge.className = "pill teal";
    badge.textContent = `VALID · ${d.checks_passed} checks (${engLabel})`;
    showToast(`Export schema valid (${d.checks_passed} checks across ${engLabel})`, "ok");
  } else {
    badge.className = "pill warn";
    badge.textContent = `INVALID · ${(d.errors || []).length} err`;
    showToast(`Export validation found ${(d.errors || []).length} error(s): ${(d.errors || [])[0] || ""}`, "err");
  }
};

document.getElementById("assetGrid").addEventListener("change", (e) => {
  if (e.target.classList.contains("flag-cb")) {
    const k = e.target.dataset.key;
    if (e.target.checked) state.selectedKeys.add(k);
    else state.selectedKeys.delete(k);
    renderAssets();
  }
});

document.getElementById("assetGrid").addEventListener("click", async (e) => {
  const appBtn = e.target.closest(".single-approve-btn");
  if (appBtn) { await applyReviewToKeys([appBtn.dataset.key], "approved"); return; }

  const rejBtn = e.target.closest(".single-reject-btn");
  if (rejBtn) { await applyReviewToKeys([rejBtn.dataset.key], "rejected"); return; }

  const pinBtn = e.target.closest(".pin-ref-btn");
  if (pinBtn) {
    const proj = getActiveProject();
    const asset = state.assets.find(a => assetKey(a) === pinBtn.dataset.key);
    if (!proj || !asset) return;
    const r = await fetch(`/api/projects/${encodeURIComponent(proj.id)}/references`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jobId: asset.job_id, filename: asset.file, label: asset.name }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    showToast(`Pinned "${asset.name}" to ${proj.name} references`, "ok");
    return;
  }

  const animBtn = e.target.closest(".use-anim-btn");
  if (animBtn) {
    const asset = state.assets.find(a => assetKey(a) === animBtn.dataset.key);
    if (asset) {
      setActiveCategory("animations");
      setActiveView("create");
      const val = `${asset.job_id || state.selectedJobId}||${asset.file}`;
      const sel = document.getElementById("animSpriteSel");
      if ([...sel.options].some(o => o.value === val)) sel.value = val;
      updateSourceThumb("animSpriteSel", "animSrcPreview", "Start");
    }
    return;
  }

  const cmpBtn = e.target.closest(".cmp-a-btn");
  if (cmpBtn) {
    if (!state.compareKeyA) state.compareKeyA = cmpBtn.dataset.key;
    else { state.compareKeyB = state.compareKeyA; state.compareKeyA = cmpBtn.dataset.key; }
    setActiveView("compare");
    return;
  }

  const thumb = e.target.closest(".asset-thumb");
  if (thumb) openLightboxByKey(thumb.dataset.key);
});

document.getElementById("createPreviewStrip").addEventListener("click", (e) => {
  const box = e.target.closest("[data-open-lb]");
  if (box) openLightboxByKey(box.dataset.openLb);
});

// Compare view interactions
document.getElementById("compareSwapBtn").onclick = () => {
  const t = state.compareKeyA;
  state.compareKeyA = state.compareKeyB;
  state.compareKeyB = t;
  renderCompareView();
};
document.getElementById("viewCompare").addEventListener("click", async (e) => {
  const aBtn = e.target.closest("[data-cmp-approve]");
  if (aBtn) { await applyReviewToKeys([aBtn.dataset.cmpApprove], "approved"); return; }
  const rBtn = e.target.closest("[data-cmp-reject]");
  if (rBtn) { await applyReviewToKeys([rBtn.dataset.cmpReject], "rejected"); return; }
});

// Lightbox close
document.getElementById("lbClose").onclick = () => document.getElementById("lightbox").classList.remove("open");
document.getElementById("lightbox").onclick = (e) => { if (e.target.id === "lightbox") e.target.classList.remove("open"); };

// Projects View Handlers
document.getElementById("toggleNewProjFormBtn").onclick = () => {
  const box = document.getElementById("newProjectFormBox");
  box.style.display = box.style.display === "none" ? "" : "none";
};
document.getElementById("npCancelBtn").onclick = () => {
  document.getElementById("newProjectFormBox").style.display = "none";
};
document.getElementById("npCreateBtn").onclick = async () => {
  const name = document.getElementById("npName").value.trim();
  if (!name) { showToast("Project Name is required", "err"); return; }
  const payload = {
    name,
    projectId: document.getElementById("npId").value.trim(),
    description: document.getElementById("npDesc").value.trim(),
    defaultProfile: document.getElementById("npProfile").value,
    targetEngine: document.getElementById("npEngine").value,
    perspective: document.getElementById("npPersp").value,
    defaultResolution: Number(document.getElementById("npRes").value || 512),
    palette: document.getElementById("npPalette").value.trim(),
  };
  const r = await fetch("/api/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.activeProjectId = res.project.id;
  state.inspectProjectId = res.project.id;
  try { localStorage.setItem("gas_active_project_id", state.activeProjectId); } catch (_) {}
  document.getElementById("newProjectFormBox").style.display = "none";
  document.getElementById("npName").value = "";
  document.getElementById("npId").value = "";
  document.getElementById("npDesc").value = "";
  showToast(`Created workspace "${res.project.name}"`, "ok");
};

document.getElementById("projectsListContainer").addEventListener("click", (e) => {
  const card = e.target.closest("[data-pid]");
  if (!card) return;
  state.inspectProjectId = card.dataset.pid;
  renderProjectsView();
});

document.getElementById("epSaveBtn").onclick = async () => {
  const pid = state.inspectProjectId;
  if (!pid) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: document.getElementById("epName").value.trim(),
      description: document.getElementById("epDesc").value.trim(),
      defaultProfile: document.getElementById("epProfile").value,
      targetEngine: document.getElementById("epEngine").value,
      perspective: document.getElementById("epPersp").value,
      defaultResolution: Number(document.getElementById("epRes").value || 512),
      palette: document.getElementById("epPalette").value.trim(),
      notes: document.getElementById("epNotes").value.trim(),
      style_guide: readProjectStyleGuideForm(),
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  showToast("Project settings saved", "ok");
};

async function refreshAvailableLoras(selectedName) {
  const sel = document.getElementById("epStyleLoraSel");
  if (!sel) return;
  try {
    if (!state._lorasCache) {
      const r = await fetch("/api/loras");
      if (r.ok) {
        const d = await r.json();
        state._lorasCache = d.loras || [];
      }
    }
  } catch (_) {}
  const list = state._lorasCache || [];
  const showSys = !!document.getElementById("epShowSysLorasChk")?.checked;
  const custom = list.filter(x => !x.builtin);
  const builtin = list.filter(x => x.builtin && (showSys || x.name === selectedName));
  const opts = [`<option value="">None (Prompt + Ref Only)</option>`];
  custom.forEach(x => opts.push(`<option value="${esc(x.name)}">[Custom LoRA] ${esc(x.name)} (${x.size_mb} MB)</option>`));
  builtin.forEach(x => opts.push(`<option value="${esc(x.name)}">[System] ${esc(x.name)} (${x.size_mb} MB)</option>`));
  if (selectedName && !list.some(x => x.name === selectedName)) {
    opts.push(`<option value="${esc(selectedName)}">[Missing] ${esc(selectedName)}</option>`);
  }
  sel.innerHTML = opts.join("");
  sel.value = selectedName || "";
}

document.getElementById("epStylePaletteLock").addEventListener("input", (e) => {
  document.getElementById("epStylePaletteLockVal").textContent = `${Math.round(Number(e.target.value || 0) * 100)}%`;
});

function readProjectStyleGuideForm() {
  return {
    enabled: document.getElementById("epStyleEnabled").checked,
    art_direction: document.getElementById("epStyleArtDir").value.trim(),
    lighting: document.getElementById("epStyleLighting").value.trim(),
    proportions: document.getElementById("epStyleProportions").value.trim(),
    materials: document.getElementById("epStyleMaterials").value.trim(),
    camera_notes: document.getElementById("epStyleCameraNotes").value.trim(),
    shading_style: document.getElementById("epStyleShading").value,
    line_style: document.getElementById("epStyleLineStyle").value,
    style_strength: document.getElementById("epStyleStrength").value,
    outline_px: Number(document.getElementById("epStyleOutlinePx").value || 0),
    outline_mode: document.getElementById("epStyleOutlineMode").value,
    outline_color: document.getElementById("epStyleOutlineColor").value.trim() || "#141820",
    palette_lock_strength: Number(document.getElementById("epStylePaletteLock").value || 0),
    lora_name: document.getElementById("epStyleLoraSel").value || "",
    lora_strength: Number(document.getElementById("epStyleLoraStrength").value ?? 0.75),
    negative_guardrails: document.getElementById("epStyleNegatives").value.trim(),
    use_style_references: document.getElementById("epStyleUseRefs").checked,
  };
}

document.getElementById("exportLoraDatasetBtn").onclick = async () => {
  const pid = state.inspectProjectId;
  const box = document.getElementById("loraDatasetStatusBox");
  if (!pid || !box) return;
  box.style.display = "";
  box.textContent = "Curating multi-bucket LoRA training dataset + masks ZIP...";
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/lora_dataset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resolution: 1024, includeUnapproved: false }),
  });
  if (!r.ok) {
    box.textContent = await r.text();
    return;
  }
  const res = await r.json();
  const caps = res.capabilities || {};
  box.innerHTML = `
    <strong>Exported ${res.sample_count} sample(s)</strong> (trigger: <code>${esc(res.trigger_token)}</code>) ·
    <a href="${esc(res.download_url)}" download="${esc(res.zip_filename)}" style="color:var(--teal);text-decoration:underline">Download ${esc(res.zip_filename)}</a>
    <div style="margin-top:4px">${esc(caps.status_note || "")}</div>
  `;
  showToast(`LoRA dataset exported (${res.sample_count} samples)`, "ok");
};

document.getElementById("saveStyleGuideBtn").onclick = async () => {
  const pid = state.inspectProjectId;
  if (!pid) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/style_guide`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      style_guide: readProjectStyleGuideForm(),
      palette: document.getElementById("epPalette").value.trim(),
      perspective: document.getElementById("epPersp").value,
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const data = await r.json();
  const idx = state.projects.findIndex(p => p.id === pid);
  if (idx >= 0 && data.project) state.projects[idx] = data.project;
  updateProjectSwitcherAndBanner();
  renderProjectsView();
  showToast("Project Style Bible saved", "ok");
};

document.getElementById("uploadStyleRefBtn").onclick = () => {
  if (!state.inspectProjectId) return;
  document.getElementById("uploadStyleRefInput").click();
};

document.getElementById("uploadStyleRefInput").onchange = async (e) => {
  const file = e.target.files && e.target.files[0];
  const pid = state.inspectProjectId;
  if (!file || !pid) return;
  const reader = new FileReader();
  reader.onload = async () => {
    const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/style_references/upload`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pngB64: reader.result,
        filename: file.name,
        label: file.name.replace(/\.[^.]+$/, ""),
        role: "style",
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const data = await r.json();
    const idx = state.projects.findIndex(p => p.id === pid);
    if (idx >= 0 && data.project) state.projects[idx] = data.project;
    updateProjectSwitcherAndBanner();
    renderProjectsView();
    showToast(`Pinned style reference: ${file.name}`, "ok");
  };
  reader.readAsDataURL(file);
  e.target.value = "";
};

document.getElementById("runProjConsistencyBtn").onclick = async () => {
  const pid = state.inspectProjectId;
  const box = document.getElementById("projConsistencyBox");
  if (!pid || !box) return;
  box.textContent = "Auditing linked assets across categories...";
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/consistency_qa`);
  if (!r.ok) { box.textContent = await r.text(); return; }
  const rep = await r.json();
  const sw = (rep.target_palette || []).map(c => `<span class="swatch" style="background:${esc(c)}" title="${esc(c)}"></span>`).join("");
  const rows = (rep.assets || []).slice(0, 14).map(a => `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:5px 8px;border-radius:6px;background:var(--bg);border:1px solid var(--line);font-size:12px">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap"><strong>[${esc(a.category)}]</strong> ${esc(a.label)}</span>
      <span style="white-space:nowrap">Score ${a.score} · ΔRGB ${a.palette_distance}${a.flags && a.flags.length ? ` · <span style="color:#f59e0b">${esc(a.flags.join(", "))}</span>` : ""}</span>
    </div>
  `).join("");
  box.innerHTML = `
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
      <span class="pill accent">Consistency Score: ${rep.consistency_score}/100 (Grade ${esc(rep.grade)})</span>
      <span class="pill">${rep.asset_count} asset(s) · ${(rep.categories_covered || []).length} category(s)</span>
      <span class="pill ${rep.flagged_count ? "warn" : "teal"}">${rep.flagged_count} flagged</span>
      ${rep.outline_spread != null ? `<span class="pill">Outline spread ${rep.outline_spread}</span>` : ""}
      ${rep.height_spread != null ? `<span class="pill">Scale spread ${rep.height_spread}</span>` : ""}
      <span class="swatches">${sw}</span>
    </div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px">${(rep.recommendations || []).map(x => esc(x)).join(" ")}</div>
    <div style="display:flex;flex-direction:column;gap:4px">${rows || "<span>No linked image files scanned yet.</span>"}</div>
  `;
};

document.getElementById("epOpenCreateBtn").onclick = async () => {
  if (!state.inspectProjectId) return;
  state.activeProjectId = state.inspectProjectId;
  try { localStorage.setItem("gas_active_project_id", state.activeProjectId); } catch (_) {}
  updateProjectSwitcherAndBanner();
  populateJobsSelect(state.jobs);
  await refreshActiveAssets();
  setActiveView("create");
};

document.getElementById("epOpenLibraryBtn").onclick = async () => {
  if (!state.inspectProjectId) return;
  state.activeProjectId = state.inspectProjectId;
  state.libraryScope = "project";
  try { localStorage.setItem("gas_active_project_id", state.activeProjectId); } catch (_) {}
  updateProjectSwitcherAndBanner();
  populateJobsSelect(state.jobs);
  await refreshActiveAssets();
  setActiveView("library");
};

document.getElementById("epDeleteBtn").onclick = async () => {
  const pid = state.inspectProjectId;
  if (!pid) return;
  if (!confirmDestructive(`Delete project workspace "${pid}"? (Generated job files will be preserved.)`)) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}`, { method: "DELETE" });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  showToast(`Deleted project metadata "${pid}" (jobs preserved)`, "ok");
  if (state.activeProjectId === pid) state.activeProjectId = "";
  state.inspectProjectId = "";
};

document.getElementById("epAttachJobBtn").onclick = async () => {
  const pid = state.inspectProjectId;
  const jid = document.getElementById("epAttachJobSel").value;
  if (!pid || !jid) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jobId: jid, action: "attach" }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  showToast(`Linked job ${jid}`, "ok");
};

document.getElementById("projectDetailBody").addEventListener("click", async (e) => {
  const rmRef = e.target.closest(".rm-ref-btn");
  if (rmRef) {
    const r = await fetch(`/api/projects/${encodeURIComponent(rmRef.dataset.pid)}/references`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "remove",
        jobId: rmRef.dataset.jid,
        filename: rmRef.dataset.fn,
        characterId: rmRef.dataset.cid,
        customFile: rmRef.dataset.cf,
        worldKitId: rmRef.dataset.wk,
        componentId: rmRef.dataset.comp,
        directionalKitId: rmRef.dataset.dk,
        direction: rmRef.dataset.dir,
        uiKitId: rmRef.dataset.uk,
        vfxKitId: rmRef.dataset.vk,
      }),
    });
    if (r.ok) showToast("Unpinned reference", "ok");
    return;
  }
  const openBtn = e.target.closest(".open-job-lib-btn");
  if (openBtn) {
    state.selectedJobId = openBtn.dataset.jid;
    state.libraryScope = "job";
    setActiveView("library");
    await refreshActiveAssets();
    return;
  }
  const unlinkBtn = e.target.closest(".unlink-job-btn");
  if (unlinkBtn) {
    const r = await fetch(`/api/projects/${encodeURIComponent(unlinkBtn.dataset.pid)}/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jobId: unlinkBtn.dataset.jid, action: "detach" }),
    });
    if (r.ok) showToast(`Unlinked job ${unlinkBtn.dataset.jid}`, "ok");
    return;
  }
  const restSnap = e.target.closest(".proj-snap-restore-btn");
  if (restSnap) {
    const pid = restSnap.dataset.pid;
    const sid = restSnap.dataset.sid;
    const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/snapshots/${encodeURIComponent(sid)}/restore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ createPreRestoreBackup: true }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    showToast(`Restored ${d.files_restored} files (SHA-256 verified ${d.verified_checksums})`, "ok");
    const pr = await fetch("/api/projects");
    if (pr.ok) {
      const pd = await pr.json();
      state.projects = pd.projects || [];
      updateProjectSwitcherAndBanner();
      renderProjectsView();
    }
    loadProjectSnapshots(pid);
    return;
  }
  const delSnap = e.target.closest(".proj-snap-del-btn");
  if (delSnap) {
    const pid = delSnap.dataset.pid;
    const sid = delSnap.dataset.sid;
    if (!confirmDestructive(`Permanently delete snapshot "${sid}"?`)) return;
    const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/snapshots/${encodeURIComponent(sid)}`, {
      method: "DELETE",
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    showToast(`Deleted snapshot ${sid}`, "ok");
    loadProjectSnapshots(pid);
  }
});

window._lastSnapProjectId = "";
async function loadProjectSnapshots(pid) {
  const box = document.getElementById("projSnapshotsList");
  if (!box || !pid) return;
  box.textContent = "Loading project snapshots...";
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/snapshots`);
  if (!r.ok) { box.textContent = "Unable to load snapshots."; return; }
  const d = await r.json();
  const snaps = d.snapshots || [];
  if (!snaps.length) {
    box.innerHTML = `<div class="field-hint">No snapshots yet. Click <strong>+ Create Snapshot</strong> to record a SHA-256 verified ZIP recovery point.</div>`;
    return;
  }
  box.innerHTML = `<div style="display:flex;flex-direction:column;gap:6px">` + snaps.map(s => `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding:7px 10px;background:var(--bg-elev);border:1px solid var(--line);border-radius:8px;font-size:12px">
      <div style="min-width:0">
        <strong>${esc(s.label || s.snapshot_id)}</strong>
        <span style="color:var(--muted);margin-left:6px;font-family:var(--font-mono)">${esc(s.snapshot_id)}</span>
        <div style="color:var(--muted);font-size:11px">${s.file_count || 0} files · ${Math.max(1, Math.round((s.zip_size_bytes || 0) / 1024))} KB · SHA-256 verified · ${esc(s.created_at || "")}</div>
      </div>
      <div style="display:flex;gap:6px;align-items:center">
        <button type="button" class="btn btn-teal btn-sm proj-snap-restore-btn" data-pid="${esc(pid)}" data-sid="${esc(s.snapshot_id)}">Restore</button>
        <button type="button" class="btn btn-danger btn-sm proj-snap-del-btn" data-pid="${esc(pid)}" data-sid="${esc(s.snapshot_id)}">Delete</button>
      </div>
    </div>
  `).join("") + `</div>`;
}
document.getElementById("projCreateSnapBtn").onclick = async () => {
  const pid = state.inspectProjectId;
  if (!pid) { showToast("Select a project first", "err"); return; }
  const lblEl = document.getElementById("projSnapLabelInput");
  const incChk = document.getElementById("projSnapIncludeAssetsChk");
  const label = lblEl ? lblEl.value.trim() : "";
  const includeAssets = incChk ? !!incChk.checked : true;
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/snapshots`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label, includeAssets }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  if (lblEl) lblEl.value = "";
  showToast(`Created SHA-256 snapshot (${d.snapshot.file_count} files)`, "ok");
  loadProjectSnapshots(pid);
};
document.getElementById("projRefreshSnapBtn").onclick = () => {
  if (state.inspectProjectId) loadProjectSnapshots(state.inspectProjectId);
};

// UI Kits Preset Picker, Visual Editor & Export
function getSelectedUiKit() {
  return state.uiKits.find(k => k.id === state.selectedUiKitId) || null;
}

function applyPaletteInputsFromDesign(ds) {
  if (!ds || !ds.palette) return;
  const p = ds.palette;
  const setCol = (id, val) => {
    const el = document.getElementById(id);
    if (el && val && /^#[0-9A-Fa-f]{6}/.test(val)) el.value = val.slice(0, 7);
  };
  setCol("uikColBg", p.panel_bg);
  setCol("uikColMetal", p.border_metal);
  setCol("uikColAccent", p.accent_gold);
  setCol("uikColV1", p.vital_1 || p.health);
  setCol("uikColV2", p.vital_2 || p.stamina);
  setCol("uikColV3", p.vital_3 || p.mana);
  setCol("uikColBgDeep", p.panel_bg_deep);
  setCol("uikColSubBg", p.panel_sub_bg);
  setCol("uikColBorderDark", p.border_dark);
  setCol("uikColAccentBright", p.accent_gold_bright);
  setCol("uikColTextPrimary", p.text_primary);
  setCol("uikColTextMuted", p.text_muted);
  setCol("uikColSlotGlow", p.slot_selected_glow || p.accent_gold_bright);
}

function renderCustomIconsEditor() {
  const listEl = document.getElementById("uikCustomIconsList");
  const cntEl = document.getElementById("uikCustomIconCount");
  if (!listEl || !cntEl) return;
  cntEl.textContent = String(state.uikDraftIcons.length);
  if (!state.uikDraftIcons.length) {
    listEl.innerHTML = `<div class="field-hint" style="margin:2px 0">0 custom icons selected — generates reusable frames, panels, buttons, tabs, bars &amp; optional surface texture.</div>`;
    return;
  }
  listEl.innerHTML = state.uikDraftIcons.map((ic, idx) => `
    <div class="uik-custom-icon-row" data-ic-idx="${idx}">
      <input class="input uik-ic-name" data-ic-idx="${idx}" value="${esc(ic.name || "")}" placeholder="Item name">
      <input class="input uik-ic-cat" data-ic-idx="${idx}" value="${esc(ic.category || "general")}" placeholder="category">
      <input class="input uik-ic-prompt" data-ic-idx="${idx}" value="${esc(ic.prompt || "")}" placeholder="Visual prompt for GPU icon...">
      <button type="button" class="btn btn-danger btn-sm uik-ic-del" data-ic-idx="${idx}">Remove</button>
    </div>
  `).join("");
}

function applyBuilderDraft(cfg, keepName = false) {
  if (!cfg) return;
  const ds = cfg.default_design_system || cfg.design_system || {};
  if (!keepName && cfg.name && cfg.id !== "custom") {
    document.getElementById("uikNameInput").value = cfg.name;
  }
  const geom = ds.geometry_style || cfg.geometry_style || "soft_rounded";
  const layout = cfg.default_layout || "inventory";
  document.getElementById("uikGeomSel").value = geom;
  document.getElementById("uikLayoutSel").value = layout;
  document.getElementById("uikSurfacePromptInput").value = cfg.surface_texture_prompt || "";
  document.getElementById("uikIconStyleInput").value = (ds.icons && ds.icons.style) || "";
  if (cfg.description !== undefined) document.getElementById("uikDescInput").value = cfg.description || "";
  applyPaletteInputsFromDesign(ds);
  const srcIcons = cfg.icons || cfg.default_icons || [];
  state.uikDraftIcons = Array.isArray(srcIcons) ? JSON.parse(JSON.stringify(srcIcons)) : [];
  state.uikDraftUiCopy = cfg.ui_copy ? JSON.parse(JSON.stringify(cfg.ui_copy)) : null;
  renderCustomIconsEditor();
}

function renderUiPresetsGrid() {
  const grid = document.getElementById("uikPresetsGrid");
  if (!grid) return;
  const blankCard = {
    id: "custom",
    name: "Custom (From Scratch)",
    badge: "Blank",
    available: true,
    is_custom: false,
    description: "Zero genre lock-in: pick any frame primitive, palette, material, layout & 0-N custom icons.",
  };
  const allCards = [blankCard, ...(state.uiPresets || [])];
  const activeValid = allCards.some(p => p.id === state.selectedUiPreset && p.available);
  if (!activeValid) state.selectedUiPreset = "custom";

  grid.innerHTML = allCards.map(p => {
    const avail = !!p.available;
    const active = avail && p.id === state.selectedUiPreset;
    return `
      <div class="cat-card ${active ? "active" : ""}" role="button" tabindex="${avail ? "0" : "-1"}" data-uik-preset="${esc(p.id)}" ${avail ? "" : 'aria-disabled="true"'}>
        <div class="cat-top">
          <span class="cat-name">${esc(p.name)}</span>
          <span style="display:inline-flex;align-items:center;gap:4px">
            <span class="cat-badge ${avail ? "live" : "soon"}">${esc(p.badge || (avail ? "Starter" : "Coming Soon"))}</span>
            ${p.is_custom ? `<button type="button" class="uik-del-preset" data-del-preset="${esc(p.id)}" title="Delete custom preset">×</button>` : ""}
          </span>
        </div>
        <span class="cat-desc">${esc(p.description || "")}</span>
      </div>
    `;
  }).join("");
}

function renderUiKitSelector() {
  const sel = document.getElementById("uikSelect");
  if (!sel) return;
  const proj = getActiveProject();
  if (!state.uiKits.length) {
    sel.innerHTML = `<option value="">No UI kits generated yet</option>`;
    state.selectedUiKitId = "";
    return;
  }
  const sorted = [...state.uiKits].sort((a, b) => {
    const aMatch = proj && (a.project_id === proj.id || (proj.linked_ui_kits || []).includes(a.id)) ? 0 : 1;
    const bMatch = proj && (b.project_id === proj.id || (proj.linked_ui_kits || []).includes(b.id)) ? 0 : 1;
    return aMatch - bMatch;
  });
  sel.innerHTML = sorted.map(k => {
    const inProj = proj && (k.project_id === proj.id || (proj.linked_ui_kits || []).includes(k.id));
    return `<option value="${esc(k.id)}">${inProj ? "★ " : ""}${esc(k.name)} (${esc(k.preset)} · v${k.current_version || 1})</option>`;
  }).join("");

  if (state.selectedUiKitId && sorted.some(k => k.id === state.selectedUiKitId)) {
    sel.value = state.selectedUiKitId;
  } else {
    state.selectedUiKitId = sorted[0].id;
    sel.value = state.selectedUiKitId;
    state.uikPreviewLayout = "";
  }
}

function renderUiKitEditor() {
  const card = document.getElementById("uikEditorCard");
  if (!card) return;
  const kit = getSelectedUiKit();
  if (!kit) {
    document.getElementById("uikEditorTitle").textContent = "No UI Kit Selected";
    document.getElementById("uikEditorPresetBadge").textContent = "None";
    document.getElementById("uikEditorStatusBadge").textContent = "empty";
    document.getElementById("uikEditorRevBadge").textContent = "0/0 Approved";
    document.getElementById("uikAssembledStage").innerHTML = `<div class="field-hint">Generate or select a UI kit above to inspect its assembled screens, interactive states, and components.</div>`;
    document.getElementById("uikButtonStatesStrip").innerHTML = "";
    const stressReset = document.getElementById("uikNineSliceStressStrip");
    if (stressReset) stressReset.innerHTML = "";
    document.getElementById("uikVersionCompareBody").innerHTML = `<div class="field-hint">No versions yet.</div>`;
    document.getElementById("uikComponentsGrid").innerHTML = "";
    return;
  }

  const comps = kit.components || [];
  const byId = Object.fromEntries(comps.map(c => [c.id, c]));
  const rc = kit.review_counts || { approved: 0 };
  const ds = kit.design_system || {};
  const geom = ds.geometry_style || "soft_rounded";
  const pal = ds.palette || {};
  const copy = kit.ui_copy || {};
  const isPixel = geom === "pixel_crisp";

  document.getElementById("uikEditorTitle").textContent = `${kit.name} (v${kit.current_version || 1})`;
  document.getElementById("uikEditorPresetBadge").textContent = `${kit.preset} · ${geom}`;
  document.getElementById("uikEditorStatusBadge").textContent = kit.status || "ready";
  document.getElementById("uikEditorStatusBadge").className = `pill ${kit.status === "ready" ? "teal" : "amber"}`;
  document.getElementById("uikEditorRevBadge").textContent = `${rc.approved || 0}/${comps.length} Approved`;
  const timingBit = kit.gpu_timings && kit.gpu_timings.wall_total_s != null ? ` · Last GPU run: ${kit.gpu_timings.wall_total_s}s` : "";
  document.getElementById("uikEditorMeta").textContent = `${kit.description || ""}${kit.project_id ? ` · Project: ${kit.project_id}` : ""}${timingBit}`;
  document.getElementById("uikDesignJsonPre").textContent = JSON.stringify(ds, null, 2);
  applyPaletteInputsFromDesign(ds);
  const _syncHexPicker = (elId, raw, fb) => {
    const el = document.getElementById(elId);
    if (!el || el.dataset.userEdited === "1") return;
    const m = /^#[0-9a-f]{6}$/i.test(String(raw || "").trim()) ? String(raw).trim() : fb;
    el.value = m;
  };
  _syncHexPicker("uikLiveBgCol", pal.bg_panel, "#1B2234");
  _syncHexPicker("uikLiveBorderCol", pal.border_outer || pal.border_inner, "#4E6288");
  _syncHexPicker("uikLiveAccentCol", pal.accent_gold_bright || pal.accent_gold, "#E6A832");

  const activeLayout = state.uikPreviewLayout || kit.default_layout || "inventory";
  document.querySelectorAll("#uikLayoutPreviewBar button").forEach(b => b.classList.toggle("active", b.dataset.layout === activeLayout));

  const stageEl = document.getElementById("uikAssembledStage");
  const compGridEl = document.getElementById("uikComponentsGrid");
  stageEl.classList.toggle("uik-pixelated", isPixel);
  compGridEl.classList.toggle("uik-pixelated", isPixel);

  const urlOf = (id) => (byId[id] && byId[id].preview_url) ? byId[id].preview_url : "";
  const sliceOf = (id, fb = [16, 16, 16, 16]) => {
    const comp = byId[id];
    const m = (comp && Array.isArray(comp.nine_slice_margins) && comp.nine_slice_margins.length === 4)
      ? comp.nine_slice_margins
      : ((ds.nine_slice_margins && ds.nine_slice_margins[id]) || fb);
    // CSS border-image-slice order is TOP RIGHT BOTTOM LEFT; studio margins are [left, top, right, bottom]
    return `${Number(m[1] || 0)} ${Number(m[2] || 0)} ${Number(m[3] || 0)} ${Number(m[0] || 0)} fill`;
  };
  const vitals = Array.isArray(copy.vitals) && copy.vitals.length ? copy.vitals : [
    { label: "Primary", current: 420, max: 500 },
    { label: "Secondary", current: 180, max: 220 },
    { label: "Tertiary", current: 310, max: 360 },
  ];
  const fillMap = ["bar_fill_health", "bar_fill_stamina", "bar_fill_mana"];
  const vitalsHtml = vitals.slice(0, 3).map((v, idx) => {
    const pct = Math.max(4, Math.min(100, Math.round((Number(v.current || 0) / Math.max(1, Number(v.max || 100))) * 100)));
    const fUrl = urlOf(fillMap[idx]);
    return `
      <div style="margin-bottom:6px">
        <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:2px">
          <span style="color:${esc(pal.text_primary || "#eee")}">${esc(v.label)}</span>
          <span style="color:${esc(pal.text_muted || "#9aa5b6")}">${esc(v.current)} / ${esc(v.max)}</span>
        </div>
        <div class="uik-bar-track" style="border-image-source:url('${esc(urlOf("bar_frame"))}');border-image-slice:${sliceOf("bar_frame", [12, 10, 12, 10])}">
          <div class="uik-bar-fill" style="width:${pct}%;background-image:url('${esc(fUrl)}')"></div>
        </div>
      </div>
    `;
  }).join("");

  const allIcons = comps.filter(c => c.kind === "icon");
  const btnStateId = `button_${state.uikBtnState}`;
  const activeBtnImg = urlOf(btnStateId) || urlOf("button_normal");
  const activeBtnSlice = urlOf(btnStateId) ? sliceOf(btnStateId, [18, 12, 18, 12]) : sliceOf("button_normal", [18, 12, 18, 12]);
  const actions = Array.isArray(copy.actions) && copy.actions.length ? copy.actions.slice(0, 5) : ["Select", "Activate", "Inspect", "Remove", "Locked"];
  const hdrTitleColor = esc(pal.accent_gold_bright || "#f0ca7a");

  let stageInner = "";
  if (activeLayout === "hud") {
    const hotbarHtml = Array.from({ length: 6 }, (_, idx) => {
      const item = allIcons[idx] || null;
      const slotId = idx === state.uikPreviewSlotIdx ? "slot_selected" : (item ? "slot_normal" : "slot_empty");
      const slotImg = urlOf(slotId);
      const readyImg = item && item.status === "ready" && item.preview_url;
      return `
        <button type="button" class="uik-slot-btn" data-uik-slot="${idx}" style="border-image-source:url('${esc(slotImg)}');border-image-slice:${sliceOf(slotId, [14, 14, 14, 14])}" title="${esc(item ? item.name : "Empty Hotbar Slot")}">
          ${readyImg ? `<img src="${esc(item.preview_url)}" alt="${esc(item.name)}">` : ""}
          ${item && item.count > 1 ? `<span class="uik-slot-qty">${esc(item.count)}</span>` : ""}
        </button>
      `;
    }).join("");
    stageInner = `
      <div class="uik-stage-window" style="border-image-source:url('${esc(urlOf("panel_window"))}');border-image-slice:${sliceOf("panel_window", [32, 32, 32, 32])};color:${esc(pal.text_primary || "#eee")};min-height:330px;display:flex;flex-direction:column;justify-content:space-between;gap:18px">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap">
          <div class="uik-sub-panel" style="border-image-source:url('${esc(urlOf("panel_sub"))}');border-image-slice:${sliceOf("panel_sub", [22, 22, 22, 22])};min-width:240px;flex:1">
            <div style="font-weight:700;font-size:12.5px;color:${hdrTitleColor};margin-bottom:6px">${esc(copy.vitals_heading || "Status Meters")}</div>
            ${vitalsHtml}
          </div>
          <div class="uik-header-bar" style="border-image-source:url('${esc(urlOf("frame_header"))}');border-image-slice:${sliceOf("frame_header", [24, 12, 24, 12])};min-width:220px;margin-bottom:0">
            <div style="display:flex;align-items:center;gap:8px">
              ${urlOf("selection_indicator") ? `<img src="${esc(urlOf("selection_indicator"))}" alt="" style="width:18px;height:18px">` : ""}
              <div>
                <div style="font-weight:700;font-size:13.5px;color:${hdrTitleColor}">${esc(copy.window_title || kit.name)}</div>
                <div style="font-size:11.5px;color:${esc(pal.text_muted || "#9aa5b6")}">${esc(copy.currency_text || "")}</div>
              </div>
            </div>
          </div>
        </div>
        <div style="text-align:center;font-size:11.5px;color:${esc(pal.text_muted || "#9aa5b6")};padding:8px">In-Game Viewport Playfield Area (HUD Overlay)</div>
        <div>
          <div class="uik-sub-panel" style="border-image-source:url('${esc(urlOf("panel_sub"))}');border-image-slice:${sliceOf("panel_sub", [22, 22, 22, 22])}">
            <div style="display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px">${hotbarHtml}</div>
          </div>
        </div>
      </div>
    `;
  } else if (activeLayout === "dialogue") {
    const firstIcon = allIcons[0] || null;
    const portraitUrl = (firstIcon && firstIcon.status === "ready" && firstIcon.preview_url) ? firstIcon.preview_url : urlOf("selection_indicator");
    const choices = Array.isArray(copy.dialogue_choices) && copy.dialogue_choices.length ? copy.dialogue_choices.slice(0, 4) : ["Continue", "Ask Details", "Inspect", "Locked"];
    stageInner = `
      <div class="uik-stage-window" style="border-image-source:url('${esc(urlOf("panel_window"))}');border-image-slice:${sliceOf("panel_window", [32, 32, 32, 32])};color:${esc(pal.text_primary || "#eee")};min-height:280px;display:flex;flex-direction:column;justify-content:flex-end;gap:10px">
        <div class="uik-header-bar" style="border-image-source:url('${esc(urlOf("frame_header"))}');border-image-slice:${sliceOf("frame_header", [24, 12, 24, 12])};margin-bottom:0">
          <strong style="font-size:14.5px;color:${hdrTitleColor}">${esc(copy.dialogue_speaker || "Speaker")}</strong>
          <span style="font-size:12px;color:${esc(pal.text_muted || "#9aa5b6")}">${esc(copy.currency_text || "")}</span>
        </div>
        ${urlOf("separator_ornate") ? `<img src="${esc(urlOf("separator_ornate"))}" alt="" style="width:100%;height:12px;object-fit:fill;display:block">` : ""}
        <div style="display:grid;grid-template-columns:88px minmax(0,1fr);gap:10px;align-items:stretch">
          <div class="uik-sub-panel" style="border-image-source:url('${esc(urlOf("panel_sub"))}');border-image-slice:${sliceOf("panel_sub", [22, 22, 22, 22])};display:flex;align-items:center;justify-content:center">
            ${portraitUrl ? `<img src="${esc(portraitUrl)}" alt="" style="max-width:58px;max-height:58px;object-fit:contain">` : ""}
          </div>
          <div class="uik-sub-panel" style="border-image-source:url('${esc(urlOf("panel_tooltip"))}');border-image-slice:${sliceOf("panel_tooltip", [22, 22, 22, 22])}">
            <div style="font-size:13px;line-height:1.5;color:${esc(pal.text_primary || "#eee")}">${esc(copy.dialogue_text || "Dialogue text rendered inside your kit's nine-slice tooltip panel.")}</div>
          </div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          ${choices.map((lbl, i) => `<button type="button" class="uik-preview-btn" style="border-image-source:url('${esc(i === 3 && state.uikBtnState === "normal" ? (urlOf("button_disabled") || activeBtnImg) : activeBtnImg)}');border-image-slice:${activeBtnSlice};${i === 3 ? "opacity:0.7" : ""}">${esc(lbl)}</button>`).join("")}
        </div>
      </div>
    `;
  } else if (activeLayout === "main_menu") {
    const menuItems = Array.isArray(copy.menu_items) && copy.menu_items.length ? copy.menu_items.slice(0, 5) : ["New Game", "Continue", "Settings", "Credits", "Locked Mode"];
    stageInner = `
      <div class="uik-stage-window" style="border-image-source:url('${esc(urlOf("panel_window"))}');border-image-slice:${sliceOf("panel_window", [32, 32, 32, 32])};color:${esc(pal.text_primary || "#eee")};max-width:410px;margin:0 auto">
        <div style="text-align:center;margin-bottom:8px">
          ${urlOf("selection_indicator") ? `<img src="${esc(urlOf("selection_indicator"))}" alt="" style="width:24px;height:24px;display:inline-block;margin-bottom:4px">` : ""}
          <div style="font-size:17px;font-weight:700;color:${hdrTitleColor}">${esc(copy.window_title || kit.name)}</div>
          <div style="font-size:12px;color:${esc(pal.text_muted || "#9aa5b6")}">${esc(copy.menu_subtitle || kit.description || "Main Menu")}</div>
        </div>
        ${urlOf("separator_ornate") ? `<img src="${esc(urlOf("separator_ornate"))}" alt="" style="width:100%;height:12px;object-fit:fill;display:block;margin-bottom:10px">` : ""}
        <div style="display:flex;flex-direction:column;gap:8px">
          ${menuItems.map((lbl, i) => `<button type="button" class="uik-preview-btn" style="width:100%;border-image-source:url('${esc(i === 4 && state.uikBtnState === "normal" ? (urlOf("button_disabled") || activeBtnImg) : activeBtnImg)}');border-image-slice:${activeBtnSlice};${i === 4 ? "opacity:0.7" : ""}">${esc(lbl)}</button>`).join("")}
        </div>
      </div>
    `;
  } else {
    const tabs = Array.isArray(copy.tabs) && copy.tabs.length ? copy.tabs : [{ title: "All Items", categories: [] }];
    if (state.uikPreviewTabIdx >= tabs.length) state.uikPreviewTabIdx = 0;
    const activeTab = tabs[state.uikPreviewTabIdx];
    const filteredIcons = allIcons.filter(ic => !activeTab.categories || !activeTab.categories.length || activeTab.categories.includes(ic.category));
    const slotTotal = allIcons.length > 8 ? 16 : 8;
    if (state.uikPreviewSlotIdx >= slotTotal) state.uikPreviewSlotIdx = 0;
    const selItem = filteredIcons[state.uikPreviewSlotIdx] || null;
    const slotsHtml = Array.from({ length: slotTotal }, (_, idx) => {
      const item = filteredIcons[idx] || null;
      const slotId = idx === state.uikPreviewSlotIdx ? "slot_selected" : (item ? "slot_normal" : "slot_empty");
      const slotImg = urlOf(slotId);
      const readyImg = item && item.status === "ready" && item.preview_url;
      return `
        <button type="button" class="uik-slot-btn" data-uik-slot="${idx}" style="border-image-source:url('${esc(slotImg)}');border-image-slice:${sliceOf(slotId, [14, 14, 14, 14])}" title="${esc(item ? item.name : "Empty Slot")}">
          ${readyImg ? `<img src="${esc(item.preview_url)}" alt="${esc(item.name)}">` : (item ? `<span class="field-hint">...</span>` : "")}
          ${item && item.count > 1 ? `<span class="uik-slot-qty">${esc(item.count)}</span>` : ""}
        </button>
      `;
    }).join("");
    const tabsHtml = tabs.map((t, idx) => {
      const tabId = idx === state.uikPreviewTabIdx ? "tab_selected" : "tab_normal";
      const tImg = urlOf(tabId);
      return `<button type="button" data-uik-tab="${idx}" style="border-style:solid;border-width:8px 12px 0 12px;border-image-source:url('${esc(tImg)}');border-image-slice:${sliceOf(tabId, [16, 12, 16, 10])};background:transparent;color:${idx === state.uikPreviewTabIdx ? hdrTitleColor : esc(pal.text_muted || "#9aa5b6")};font-weight:700;font-size:12px;padding:4px 10px 6px;cursor:pointer">${esc(t.title)}</button>`;
    }).join("");

    stageInner = `
      <div class="uik-stage-window" style="border-image-source:url('${esc(urlOf("panel_window"))}');border-image-slice:${sliceOf("panel_window", [32, 32, 32, 32])};color:${esc(pal.text_primary || "#eee")}">
        <div class="uik-header-bar" style="border-image-source:url('${esc(urlOf("frame_header"))}');border-image-slice:${sliceOf("frame_header", [24, 12, 24, 12])}">
          <div style="display:flex;align-items:center;gap:8px">
            ${urlOf("selection_indicator") ? `<img src="${esc(urlOf("selection_indicator"))}" alt="" style="width:20px;height:20px">` : ""}
            <strong style="font-size:15px;letter-spacing:0.04em;color:${hdrTitleColor}">${esc(copy.window_title || kit.name)}</strong>
          </div>
          <strong style="color:${hdrTitleColor}">${esc(copy.currency_text || "")}</strong>
        </div>
        ${urlOf("separator_ornate") ? `<img src="${esc(urlOf("separator_ornate"))}" alt="" style="width:100%;height:12px;object-fit:fill;display:block;margin-bottom:10px">` : ""}
        <div class="uik-body-cols">
          <div style="min-width:0">
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:0">${tabsHtml}</div>
            <div class="uik-sub-panel" style="border-image-source:url('${esc(urlOf("panel_sub"))}');border-image-slice:${sliceOf("panel_sub", [22, 22, 22, 22])}">
              <div class="uik-slot-grid">${slotsHtml}</div>
            </div>
            <div class="field-hint" style="margin-top:6px;color:${esc(pal.text_muted || "#9aa5b6")}">${esc(copy.hint_text || "")}</div>
          </div>
          <div style="display:flex;flex-direction:column;gap:10px;min-width:0">
            <div class="uik-sub-panel" style="border-image-source:url('${esc(urlOf("panel_sub"))}');border-image-slice:${sliceOf("panel_sub", [22, 22, 22, 22])}">
              <div style="font-weight:700;font-size:12.5px;color:${hdrTitleColor};margin-bottom:6px">${esc(copy.vitals_heading || "Status")}</div>
              ${vitalsHtml}
            </div>
            <div class="uik-sub-panel" style="border-image-source:url('${esc(urlOf("panel_tooltip"))}');border-image-slice:${sliceOf("panel_tooltip", [22, 22, 22, 22])}">
              <div style="display:flex;gap:10px;align-items:center;margin-bottom:6px">
                <div class="preview-thumb-box" style="width:48px;height:48px">
                  ${selItem && selItem.preview_url ? `<img src="${esc(selItem.preview_url)}" alt="">` : `<span class="field-hint">Empty</span>`}
                </div>
                <div style="min-width:0">
                  <div style="font-weight:700;color:${hdrTitleColor}">${esc(selItem ? selItem.name : (copy.empty_slot_title || "Empty Slot"))}</div>
                  <div style="font-size:11px;color:${esc(pal.text_muted || "#9aa5b6")}">${esc(selItem ? `${selItem.rarity || ""} · ${selItem.category || ""}` : (copy.empty_slot_subtitle || ""))}</div>
                </div>
              </div>
              <div style="font-size:12px;color:${hdrTitleColor};margin-bottom:4px">${esc(selItem ? selItem.stats : (copy.empty_slot_stats || ""))}</div>
              <div style="font-size:11.5px;color:${esc(pal.text_primary || "#eee")}">${esc(selItem ? selItem.lore : (copy.empty_slot_lore || ""))}</div>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              ${actions.map((lbl, i) => `<button type="button" class="uik-preview-btn" style="border-image-source:url('${esc(i === 4 && state.uikBtnState === "normal" ? (urlOf("button_disabled") || activeBtnImg) : activeBtnImg)}');border-image-slice:${activeBtnSlice};${i === 4 ? "opacity:0.7" : ""}">${esc(lbl)}</button>`).join("")}
            </div>
          </div>
        </div>
      </div>
    `;
  }
  stageEl.innerHTML = stageInner;

  // 5-State Specimen Strip + 3-Aspect 9-Slice Stretch Stress Strip
  document.getElementById("uikButtonStatesStrip").innerHTML = ["normal", "hover", "pressed", "focus", "disabled"].map(st => {
    const cid = `button_${st}`;
    const imgUrl = urlOf(cid);
    return `<button type="button" class="uik-preview-btn" data-uik-bstate-pick="${st}" style="border-image-source:url('${esc(imgUrl)}');border-image-slice:${sliceOf(cid, [18, 12, 18, 12])}">${esc(st.toUpperCase())}</button>`;
  }).join("");

  const stressEl = document.getElementById("uikNineSliceStressStrip");
  if (stressEl) {
    const pwUrl = urlOf("panel_window");
    const pwSlice = sliceOf("panel_window", [32, 32, 32, 32]);
    const bnUrl = urlOf("button_normal");
    const bnSlice = sliceOf("button_normal", [18, 12, 18, 12]);
    stressEl.innerHTML = `
      <div title="Square 64x64 9-slice test" style="width:64px;height:64px;border-style:solid;border-width:14px;border-color:transparent;border-image-source:url('${esc(pwUrl)}');border-image-slice:${pwSlice};display:flex;align-items:center;justify-content:center;font-size:10px;color:${esc(pal.text_muted || "#9aa5b6")}">64×64</div>
      <div title="Ultra-wide 600x48 9-slice ribbon" style="width:240px;height:36px;border-style:solid;border-width:10px 14px;border-color:transparent;border-image-source:url('${esc(bnUrl)}');border-image-slice:${bnSlice};display:flex;align-items:center;justify-content:center;font-size:10px;color:${esc(pal.text_primary || "#eee")}">600×48 Banner</div>
      <div title="Tall narrow 180x400 9-slice column" style="width:76px;height:140px;border-style:solid;border-width:14px;border-color:transparent;border-image-source:url('${esc(pwUrl)}');border-image-slice:${pwSlice};display:flex;align-items:center;justify-content:center;font-size:10px;text-align:center;color:${esc(pal.text_muted || "#9aa5b6")}">180×400</div>
    `;
  }

  // Version Comparison
  const vers = kit.versions || [];
  const vsel = document.getElementById("uikVersionSelect");
  vsel.innerHTML = vers.length
    ? vers.map(v => `<option value="${esc(v.label)}">${esc(v.label)} — ${esc(v.reason || "Snapshot")}</option>`).join("")
    : `<option value="">No archived versions yet</option>`;
  if (state.uikCompareVersion && vers.some(v => v.label === state.uikCompareVersion)) vsel.value = state.uikCompareVersion;
  else if (vers.length) state.uikCompareVersion = vers[vers.length - 1].label;

  const pickedVer = vers.find(v => v.label === vsel.value);
  if (pickedVer) {
    const oldPal = (pickedVer.design_system && pickedVer.design_system.palette) || {};
    const oldSw = Object.values(oldPal).slice(0, 6).map(c => `<span class="swatch" style="background:${esc(c)}"></span>`).join("");
    const curSw = Object.values(pal).slice(0, 6).map(c => `<span class="swatch" style="background:${esc(c)}"></span>`).join("");
    const thumbs = (pickedVer.sample_previews || []).map(rel => `
      <div class="ref-img-box" style="height:58px"><img src="/api/ui_kits/${encodeURIComponent(kit.id)}/assets/${esc(rel)}" alt=""></div>
    `).join("");
    document.getElementById("uikVersionCompareBody").innerHTML = `
      <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:8px;flex-wrap:wrap">
        <span><strong>${esc(pickedVer.label)}:</strong> <span class="swatches">${oldSw}</span></span>
        <span><strong>Current (v${kit.current_version}):</strong> <span class="swatches">${curSw}</span></span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px">${thumbs}</div>
    `;
  } else {
    document.getElementById("uikVersionCompareBody").textContent = "Revise palette, frame shape, or components to record side-by-side version snapshots.";
  }

  // Individual Component Inspector Grid
  const filteredComps = comps.filter(c => {
    if (state.uikCompFilter === "all") return true;
    if (state.uikCompFilter === "tabs_bars") return c.group === "tabs" || c.group === "bars";
    return c.group === state.uikCompFilter;
  });
  compGridEl.innerHTML = filteredComps.map(c => {
    const rev = c.review_state || "pending";
    const who = c.approval_source === "human" ? "Human" : (c.approval_source === "agent" ? "Agent" : "");
    const revPill = rev === "approved"
      ? `<span class="pill teal">APPROVED${who ? ` · ${who}` : ""}</span>`
      : (rev === "rejected" ? `<span class="pill red">REJECTED</span>` : `<span class="pill">Pending</span>`);
    const recPill = (c.agent_recommendation && c.agent_recommendation.state)
      ? `<span class="pill amber" title="${esc(c.agent_recommendation.note || "")}">Agent: ${esc(c.agent_recommendation.state)}</span>`
      : "";
    const qaPill = c.qa_score != null ? `<span class="pill ${c.qa_score >= 85 ? "teal" : "amber"}">QA ${c.qa_score}</span>` : "";
    const marginsTxt = Array.isArray(c.nine_slice_margins) ? c.nine_slice_margins.join(",") : "";
    return `
      <div class="uik-comp-card">
        <div class="uik-comp-img">
          ${c.preview_url && c.status === "ready" ? `<img src="${esc(c.preview_url)}" alt="${esc(c.name)}" loading="lazy">` : `<span class="field-hint">${esc(c.status)}</span>`}
        </div>
        <strong style="font-size:12.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(c.name)}">${esc(c.name)}</strong>
        <div class="badges-row">${revPill}${recPill}${qaPill}</div>
        <div class="field-hint" style="margin:0">${esc(c.width)}×${esc(c.height)} · ${esc(c.group)}<span class="adv-only">${marginsTxt ? ` · 9-slice [${esc(marginsTxt)}]` : ""}</span></div>
        ${c.kind === "icon" ? `<input class="input adv-only uik-prompt-edit" data-cid="${esc(c.id)}" value="${esc(c.prompt || "")}" style="font-size:11px;padding:4px 7px" placeholder="Refine icon prompt...">` : ""}
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:auto">
          <button type="button" class="btn btn-teal btn-sm uik-comp-app" data-cid="${esc(c.id)}">Approve</button>
          <button type="button" class="btn btn-danger btn-sm uik-comp-rej" data-cid="${esc(c.id)}">Reject</button>
          <button type="button" class="btn btn-sm" data-wb-type="ui_component" data-wb-source="${esc(kit.id)}" data-wb-item="${esc(c.id)}">Refine</button>
          <button type="button" class="btn btn-sm uik-comp-regen" data-cid="${esc(c.id)}" data-kind="${esc(c.kind)}">Regenerate</button>
        </div>
      </div>
    `;
  }).join("");
}

function collectUiPaletteFromInputs() {
  const pick = (id, fb = "") => {
    const el = document.getElementById(id);
    return el ? el.value : fb;
  };
  const out = {
    panel_bg: pick("uikColBg", "#181F2A"),
    border_metal: pick("uikColMetal", "#46566E"),
    accent_gold: pick("uikColAccent", "#52A5E0"),
    vital_1: pick("uikColV1", "#D94E5D"),
    vital_2: pick("uikColV2", "#3EB478"),
    vital_3: pick("uikColV3", "#4792EB"),
  };
  const ext = [
    ["panel_bg_deep", "uikColBgDeep"],
    ["panel_sub_bg", "uikColSubBg"],
    ["border_dark", "uikColBorderDark"],
    ["accent_gold_bright", "uikColAccentBright"],
    ["text_primary", "uikColTextPrimary"],
    ["text_muted", "uikColTextMuted"],
    ["slot_selected_glow", "uikColSlotGlow"],
  ];
  ext.forEach(([k, id]) => {
    const v = pick(id);
    if (v) out[k] = v;
  });
  return out;
}

const _uikHarmBtn = document.getElementById("uikAutoHarmonizeBtn");
if (_uikHarmBtn) {
  _uikHarmBtn.onclick = async () => {
    const r = await fetch("/api/ui_kits/harmonize_palette", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ palette: collectUiPaletteFromInputs() }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const res = await r.json();
    if (res.palette) applyPaletteInputsFromDesign({ palette: res.palette });
    showToast("Auto-harmonized 13-token OKLCH palette (WCAG >= 4.5:1)", "ok");
  };
}

document.getElementById("uikPresetsGrid").addEventListener("click", async (e) => {
  const delBtn = e.target.closest("[data-del-preset]");
  if (delBtn) {
    e.stopPropagation();
    const pid = delBtn.dataset.delPreset;
    if (!confirmDestructive(`Delete custom UI preset "${pid}"?`)) return;
    const r = await fetch(`/api/ui_kits/presets/${encodeURIComponent(pid)}`, { method: "DELETE" });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    state.uiPresets = d.presets || [];
    if (state.selectedUiPreset === pid) state.selectedUiPreset = "custom";
    renderUiPresetsGrid();
    showToast(`Deleted custom preset: ${pid}`, "ok");
    return;
  }
  const card = e.target.closest("[data-uik-preset]");
  if (!card || card.getAttribute("aria-disabled") === "true") return;
  state.selectedUiPreset = card.dataset.uikPreset;
  if (state.selectedUiPreset === "custom") {
    applyBuilderDraft({
      id: "custom",
      geometry_style: "soft_rounded",
      default_layout: "inventory",
      surface_texture_prompt: "",
      default_design_system: {
        palette: { panel_bg: "#181F2A", border_metal: "#46566E", accent_gold: "#52A5E0", vital_1: "#D94E5D", vital_2: "#3EB478", vital_3: "#4792EB" },
        icons: { style: "clean 2D game UI item icon" },
      },
      icons: [],
    }, true);
  } else {
    const preset = state.uiPresets.find(p => p.id === state.selectedUiPreset);
    if (preset) applyBuilderDraft(preset, true);
  }
  renderUiPresetsGrid();
});

document.getElementById("uikSuggestBtn").onclick = async () => {
  const brief = document.getElementById("uikBriefInput").value.trim();
  if (!brief) { showToast("Enter a short game style description first", "err"); return; }
  const layout = document.getElementById("uikLayoutSel").value || "inventory";
  const r = await fetch("/api/ui_kits/suggest_style", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ brief, layout }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedUiPreset = "custom";
  applyBuilderDraft(res.suggestion, false);
  renderUiPresetsGrid();
  showToast("Populated editable style, palette, layout & custom icons from brief", "ok");
};

document.getElementById("uikAddIconBtn").onclick = () => {
  const nextN = state.uikDraftIcons.length + 1;
  state.uikDraftIcons.push({
    id: `icon_custom_${nextN}`,
    name: `Custom Item ${nextN}`,
    category: "general",
    rarity: "Common",
    count: 1,
    fallback_shape: "emblem",
    stats: "",
    lore: "",
    prompt: "",
  });
  renderCustomIconsEditor();
};

document.getElementById("uikClearIconsBtn").onclick = () => {
  state.uikDraftIcons = [];
  renderCustomIconsEditor();
};

document.getElementById("uikCustomIconsList").addEventListener("input", (e) => {
  const idx = Number(e.target.dataset.icIdx);
  if (Number.isNaN(idx) || !state.uikDraftIcons[idx]) return;
  if (e.target.classList.contains("uik-ic-name")) {
    state.uikDraftIcons[idx].name = e.target.value;
    const slug = e.target.value.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
    if (slug) state.uikDraftIcons[idx].id = `icon_${slug.slice(0, 32)}`;
  } else if (e.target.classList.contains("uik-ic-cat")) {
    state.uikDraftIcons[idx].category = e.target.value;
  } else if (e.target.classList.contains("uik-ic-prompt")) {
    state.uikDraftIcons[idx].prompt = e.target.value;
  }
});

document.getElementById("uikCustomIconsList").addEventListener("click", (e) => {
  const btn = e.target.closest(".uik-ic-del");
  if (!btn) return;
  const idx = Number(btn.dataset.icIdx);
  if (!Number.isNaN(idx)) {
    state.uikDraftIcons.splice(idx, 1);
    renderCustomIconsEditor();
  }
});

document.getElementById("uikApplyProjPaletteBtn").onclick = () => {
  const proj = getActiveProject();
  if (!proj || !Array.isArray(proj.palette) || !proj.palette.length) {
    showToast("Active project has no saved palette colors yet", "err");
    return;
  }
  const p = proj.palette;
  if (p[0]) document.getElementById("uikColBg").value = p[0];
  if (p[1]) document.getElementById("uikColAccent").value = p[1];
  if (p[2]) document.getElementById("uikColV1").value = p[2];
  if (p[3]) document.getElementById("uikColV2").value = p[3];
  showToast(`Applied ${proj.name} palette colors`, "ok");
};

document.getElementById("uikSavePresetBtn").onclick = async () => {
  const name = document.getElementById("uikNameInput").value.trim() || "Custom Game Style";
  const geom = document.getElementById("uikGeomSel").value || "soft_rounded";
  const iconStyle = document.getElementById("uikIconStyleInput").value.trim();
  const payload = {
    name,
    description: document.getElementById("uikDescInput").value.trim(),
    defaultLayout: document.getElementById("uikLayoutSel").value || "inventory",
    surfaceTexturePrompt: document.getElementById("uikSurfacePromptInput").value.trim(),
    designSystem: {
      geometry_style: geom,
      palette: collectUiPaletteFromInputs(),
      icons: iconStyle ? { style: iconStyle } : undefined,
      textures: { icon_profile: geom === "pixel_crisp" ? "pixel_ui_icon.json" : "custom_ui_icon.json" },
    },
    uiCopy: state.uikDraftUiCopy || undefined,
    icons: state.uikDraftIcons,
  };
  const r = await fetch("/api/ui_kits/presets", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.uiPresets = res.presets || state.uiPresets;
  state.selectedUiPreset = res.preset.id;
  renderUiPresetsGrid();
  showToast(`Saved reusable custom preset: ${res.preset.name}`, "ok");
};

document.getElementById("uikGenerateBtn").onclick = async () => {
  const presetObj = state.uiPresets.find(p => p.id === state.selectedUiPreset);
  const name = document.getElementById("uikNameInput").value.trim() || (presetObj ? `${presetObj.name} UI Kit` : "Custom Game UI Kit");
  const proj = getActiveProject();
  const genIcons = document.getElementById("uikGenIconsSel").value !== "procedural";
  const geom = document.getElementById("uikGeomSel").value || "soft_rounded";
  const layout = document.getElementById("uikLayoutSel").value || "inventory";
  const surfPrompt = document.getElementById("uikSurfacePromptInput").value.trim();
  const iconStyle = document.getElementById("uikIconStyleInput").value.trim();
  const r = await fetch("/api/ui_kits/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      preset: state.selectedUiPreset || "custom",
      description: document.getElementById("uikDescInput").value.trim(),
      projectId: proj ? proj.id : "",
      defaultLayout: layout,
      surfaceTexturePrompt: surfPrompt,
      designSystem: {
        geometry_style: geom,
        palette: collectUiPaletteFromInputs(),
        icons: iconStyle ? { style: iconStyle } : undefined,
      },
      uiCopy: state.uikDraftUiCopy || undefined,
      icons: state.uikDraftIcons,
      generateIcons: genIcons,
      seed: Number(document.getElementById("uikSeedInput").value || 9901),
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedUiKitId = res.ui_kit.id;
  state.uikPreviewLayout = "";
  const lk = await fetch("/api/ui_kits");
  if (lk.ok) state.uiKits = (await lk.json()).ui_kits || [];
  renderUiKitSelector();
  renderUiKitEditor();
  showToast(res.ui_kit.status === "queued" ? `Queued UI kit generation: ${res.ui_kit.id}` : `Created UI kit preview: ${res.ui_kit.id}`, "ok");
};

document.getElementById("uikSelect").onchange = (e) => {
  state.selectedUiKitId = e.target.value;
  state.uikPreviewTabIdx = 0;
  state.uikPreviewSlotIdx = 0;
  state.uikPreviewLayout = "";
  renderUiKitEditor();
};

document.getElementById("uikApplyColorsBtn").onclick = async () => {
  const kit = getSelectedUiKit();
  if (!kit) { showToast("Select or generate a UI kit first", "err"); return; }
  const geom = document.getElementById("uikGeomSel").value || (kit.design_system && kit.design_system.geometry_style) || "soft_rounded";
  const layout = document.getElementById("uikLayoutSel").value || kit.default_layout || "inventory";
  const r = await fetch(`/api/ui_kits/${encodeURIComponent(kit.id)}/revise`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      defaultLayout: layout,
      designSystem: {
        geometry_style: geom,
        palette: collectUiPaletteFromInputs(),
      },
      regenerateGpu: false,
      reason: "Style, shape & palette update",
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.uiKits = state.uiKits.map(k => k.id === kit.id ? res.ui_kit : k);
  state.uikPreviewLayout = "";
  renderUiKitSelector();
  renderUiKitEditor();
  showToast(`Saved style revision (v${res.ui_kit.current_version})`, "ok");
};

document.getElementById("uikLayoutPreviewBar").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-layout]");
  if (!btn) return;
  state.uikPreviewLayout = btn.dataset.layout;
  renderUiKitEditor();
});

document.getElementById("uikBtnStateBar").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-bstate]");
  if (!btn) return;
  state.uikBtnState = btn.dataset.bstate;
  document.querySelectorAll("#uikBtnStateBar button").forEach(b => b.classList.toggle("active", b.dataset.bstate === state.uikBtnState));
  renderUiKitEditor();
});

document.getElementById("uikEditorCard").addEventListener("click", async (e) => {
  const bpick = e.target.closest("[data-uik-bstate-pick]");
  if (bpick) {
    state.uikBtnState = bpick.dataset.uikBstatePick;
    document.querySelectorAll("#uikBtnStateBar button").forEach(b => b.classList.toggle("active", b.dataset.bstate === state.uikBtnState));
    renderUiKitEditor();
    return;
  }
  const tabBtn = e.target.closest("[data-uik-tab]");
  if (tabBtn) {
    state.uikPreviewTabIdx = Number(tabBtn.dataset.uikTab);
    state.uikPreviewSlotIdx = 0;
    renderUiKitEditor();
    return;
  }
  const slotBtn = e.target.closest("[data-uik-slot]");
  if (slotBtn) {
    state.uikPreviewSlotIdx = Number(slotBtn.dataset.uikSlot);
    renderUiKitEditor();
    return;
  }
  const kit = getSelectedUiKit();
  if (!kit) return;

  const appBtn = e.target.closest(".uik-comp-app");
  if (appBtn) {
    const r = await fetch(`/api/ui_kits/${encodeURIComponent(kit.id)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ componentIds: [appBtn.dataset.cid], state: "approved", updatedBy: "user" }),
    });
    if (r.ok) {
      const d = await r.json();
      state.uiKits = state.uiKits.map(k => k.id === kit.id ? d.ui_kit : k);
      renderUiKitEditor();
      showToast(`Approved ${appBtn.dataset.cid}`, "ok");
    }
    return;
  }
  const rejBtn = e.target.closest(".uik-comp-rej");
  if (rejBtn) {
    const r = await fetch(`/api/ui_kits/${encodeURIComponent(kit.id)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ componentIds: [rejBtn.dataset.cid], state: "rejected", updatedBy: "user" }),
    });
    if (r.ok) {
      const d = await r.json();
      state.uiKits = state.uiKits.map(k => k.id === kit.id ? d.ui_kit : k);
      renderUiKitEditor();
      showToast(`Rejected ${rejBtn.dataset.cid}`, "ok");
    }
    return;
  }
  const regenBtn = e.target.closest(".uik-comp-regen");
  if (regenBtn) {
    const cid = regenBtn.dataset.cid;
    const isIcon = regenBtn.dataset.kind === "icon";
    const promptEl = document.querySelector(`.uik-prompt-edit[data-cid="${CSS.escape(cid)}"]`);
    const body = {
      componentIds: [cid],
      regenerateGpu: isIcon,
      seed: Math.floor(1000 + Math.random() * 89000),
      reason: `Regenerate ${cid}`,
    };
    if (isIcon && promptEl && promptEl.value.trim()) {
      body.promptOverrides = { [cid]: promptEl.value.trim() };
    }
    const r = await fetch(`/api/ui_kits/${encodeURIComponent(kit.id)}/revise`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    state.uiKits = state.uiKits.map(k => k.id === kit.id ? d.ui_kit : k);
    renderUiKitSelector();
    renderUiKitEditor();
    showToast(isIcon ? `Queued GPU regeneration for ${cid}` : `Re-rendered ${cid}`, "ok");
  }
});

document.getElementById("uikCompFilterBar").addEventListener("click", (e) => {
  const chip = e.target.closest("[data-uikfilter]");
  if (!chip) return;
  state.uikCompFilter = chip.dataset.uikfilter;
  document.querySelectorAll("#uikCompFilterBar .chip").forEach(b => b.classList.toggle("active", b === chip));
  renderUiKitEditor();
});

document.getElementById("uikVersionSelect").onchange = (e) => {
  state.uikCompareVersion = e.target.value;
  renderUiKitEditor();
};

document.getElementById("uikApproveAllBtn").onclick = async () => {
  const kit = getSelectedUiKit();
  if (!kit) return;
  const readyIds = (kit.components || []).filter(c => c.status === "ready").map(c => c.id);
  if (!readyIds.length) return;
  const r = await fetch(`/api/ui_kits/${encodeURIComponent(kit.id)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ componentIds: readyIds, state: "approved", updatedBy: "user", note: "Approved via Visual UI-Kit Editor" }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.uiKits = state.uiKits.map(k => k.id === kit.id ? d.ui_kit : k);
  renderUiKitEditor();
  showToast(`Approved all ${readyIds.length} ready components`, "ok");
};

document.getElementById("uikExportBtn").onclick = async () => {
  const kit = getSelectedUiKit();
  if (!kit) return;
  const engine = document.getElementById("uikExportEngine").value || "godot4";
  const approvedOnly = document.getElementById("uikExportApprovedOnly").checked;
  const r = await fetch(`/api/ui_kits/${encodeURIComponent(kit.id)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ targetEngine: engine, approvedOnly }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  openKitExportBanner(`Exported ${kit.name} (${engine}: ${res.components_exported} components, ${res.icons_exported} icons) → ${res.pack_dir}`, res);
};

window._lastExportPackId = "";
function openKitExportBanner(text, res) {
  window._lastExportPackId = (res && res.pack_id) ? res.pack_id : "";
  document.getElementById("exportBannerText").textContent = text;
  const badge = document.getElementById("exportValidateBadge");
  if (badge) { badge.style.display = "none"; badge.textContent = ""; }
  const dl = document.getElementById("exportDownloadLink");
  dl.href = res.download_url;
  dl.setAttribute("download", `${res.pack_id}.zip`);
  document.getElementById("exportBanner").classList.add("open");
}

window.openStudioModal = function(id) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.add("open");
  el.setAttribute("aria-hidden", "false");
};

window.closeStudioModal = function(id) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.remove("open");
  el.setAttribute("aria-hidden", "true");
};

window.closeAllStudioModals = function() {
  document.querySelectorAll(".lightbox.open").forEach(el => {
    el.classList.remove("open");
    el.setAttribute("aria-hidden", "true");
  });
};

document.addEventListener("click", (e) => {
  const closeBtn = e.target.closest(".modal-close-btn[data-close-modal]");
  if (closeBtn) {
    closeStudioModal(closeBtn.dataset.closeModal);
    return;
  }
  if (e.target.classList && e.target.classList.contains("lightbox") && e.target.classList.contains("open")) {
    closeStudioModal(e.target.id);
  }
});

// Library scope toggle (#libAllProjectsCb)
document.getElementById("libAllProjectsCb")?.addEventListener("change", () => {
  populateJobsSelect(state.jobs);
  if (state.libraryScope === "job") refreshActiveAssets();
});

// Collapsible left controls rail (#toggleRailBtn)
(() => {
  const viewCreate = document.getElementById("viewCreate");
  const btn = document.getElementById("toggleRailBtn");
  if (!viewCreate || !btn) return;
  const applyRail = (collapsed) => {
    viewCreate.classList.toggle("rail-collapsed", !!collapsed);
    btn.textContent = collapsed ? "Show Controls" : "Hide Controls";
    try { localStorage.setItem("gas_rail_collapsed", collapsed ? "1" : "0"); } catch (_) {}
  };
  let saved = false;
  try { saved = localStorage.getItem("gas_rail_collapsed") === "1"; } catch (_) {}
  applyRail(saved);
  btn.addEventListener("click", () => {
    applyRail(!viewCreate.classList.contains("rail-collapsed"));
  });
})();

// Slice 39 Image Import Modal (#catImportBtn / #libImportBtn)
(() => {
  let _impDataUrl = "";
  let _impFileName = "";
  const fileInp = document.getElementById("impFileInput");
  const openModal = () => openStudioModal("importImageModal");
  document.getElementById("catImportBtn")?.addEventListener("click", openModal);
  document.getElementById("libImportBtn")?.addEventListener("click", openModal);

  fileInp?.addEventListener("change", () => {
    const f = fileInp.files && fileInp.files[0];
    if (!f) return;
    _impFileName = f.name || "import.png";
    const nameInp = document.getElementById("impAssetName");
    if (nameInp && !nameInp.value.trim()) {
      nameInp.value = _impFileName.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
    }
    const reader = new FileReader();
    reader.onload = () => {
      _impDataUrl = String(reader.result || "");
      const img = document.getElementById("impPreviewImg");
      const wrap = document.getElementById("impPreviewWrap");
      if (img && wrap && _impDataUrl) {
        img.src = _impDataUrl;
        wrap.style.display = "";
      }
    };
    reader.readAsDataURL(f);
  });

  document.getElementById("impSubmitBtn")?.addEventListener("click", async () => {
    if (!_impDataUrl) { showToast("Choose an image file first", "err"); return; }
    const rawCrop = (document.getElementById("impCropBox")?.value || "").trim();
    let cropBox = null;
    if (rawCrop) {
      const nums = rawCrop.split(/[\s,]+/).filter(Boolean).map(Number);
      if (nums.length !== 4 || nums.some(n => !Number.isFinite(n) || n < 0)) {
        showToast("Crop box must be 4 non-negative numbers: x1, y1, x2, y2", "err");
        return;
      }
      cropBox = nums;
    }
    const proj = getActiveProject();
    const btn = document.getElementById("impSubmitBtn");
    btn.disabled = true;
    const origText = btn.textContent;
    btn.textContent = "Importing...";
    try {
      const payload = {
        imageB64: _impDataUrl,
        filename: _impFileName || "import.png",
        assetName: (document.getElementById("impAssetName")?.value || "").trim() || "imported_asset",
        jobName: (document.getElementById("impJobName")?.value || "").trim(),
        projectId: proj ? proj.id : "",
        pixelArtGrid: Number(document.getElementById("impPixelGrid")?.value || 0),
        exportSize: Number(document.getElementById("impExportSize")?.value ?? 512),
        pixelColors: Number(document.getElementById("impPixelColors")?.value || 48),
        anchor: document.getElementById("impAnchor")?.value || "bottom-center",
        runCutout: document.getElementById("impRunCutout")?.checked ?? true,
      };
      if (cropBox) payload.cropBox = cropBox;
      const r = await fetch("/api/jobs/import_image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!r.ok) { showToast(await r.text(), "err"); return; }
      const res = await r.json();
      state.selectedJobId = res.job_id;
      closeStudioModal("importImageModal");
      showToast(`Imported asset into job ${res.job_id}`, "ok");
      await refreshActiveAssets();
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  });
})();

// Deep QA button (#libDeepQaBtn)
document.getElementById("libDeepQaBtn")?.addEventListener("click", async () => {
  const sel = state.assets.filter(a => state.selectedKeys.has(assetKey(a)));
  const targetAsset = sel[0] || getVisibleAssets()[0] || state.assets.find(a => a.status === "ready");
  if (!targetAsset) { showToast("Load or select a ready asset for Deep QA", "err"); return; }
  const btn = document.getElementById("libDeepQaBtn");
  btn.disabled = true;
  try {
    const r = await fetch("/api/qa/deep_inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target: {
          target_type: targetAsset.kind === "animation" ? "job_animation" : "job_still",
          source_id: targetAsset.job_id || state.selectedJobId || "",
          item_id: targetAsset.id || targetAsset.name,
        },
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    const gs = d.gameplay_scale_64px || {};
    const col = d.collage_check || {};
    const collageWarn = col.suspected_collage ? " · Collage suspect" : "";
    const sil = gs.silhouette_fill_ratio != null ? ` · 64px fill ${(gs.silhouette_fill_ratio * 100).toFixed(0)}%` : "";
    showToast(`Deep QA ${targetAsset.name}: ${d.qa_score ?? "-"}/100 (${d.qa_grade || "ok"})${sil}${collageWarn}`, col.suspected_collage ? "warn" : "ok");
  } finally {
    btn.disabled = false;
  }
});

// Multi-engine Export Options & History Modal (#libExportOptsBtn)
(() => {
  async function loadPacksHistory() {
    const list = document.getElementById("eoHistoryList");
    if (!list) return;
    list.textContent = "Loading pack history...";
    try {
      const r = await fetch("/api/packs");
      if (!r.ok) { list.textContent = "Unable to load exported packs."; return; }
      const d = await r.json();
      const packs = d.packs || [];
      if (!packs.length) {
        list.innerHTML = `<span class="field-hint">No exported ZIP packs yet.</span>`;
        return;
      }
      list.innerHTML = packs.slice(0, 15).map(p => {
        const fname = p.filename || p.name || p.file || "pack.zip";
        const kb = p.size_kb != null
          ? `${Math.round(Number(p.size_kb))} KB`
          : (p.size_bytes ? `${Math.round(p.size_bytes / 1024)} KB` : "");
        const dlUrl = p.download_url || `/api/packs/${encodeURIComponent(fname)}`;
        return `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--panel-2);font-size:12px">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(fname)}">${esc(fname)} ${kb ? `<span style="color:var(--dim)">(${esc(kb)})</span>` : ""}</span>
          <a class="btn btn-sm" href="${esc(dlUrl)}" download>Download</a>
        </div>`;
      }).join("");
    } catch (_) {
      list.textContent = "Error loading pack history.";
    }
  }

  document.getElementById("libExportOptsBtn")?.addEventListener("click", () => {
    openStudioModal("exportOptionsModal");
    loadPacksHistory();
  });

  document.getElementById("eoRunExportBtn")?.addEventListener("click", async () => {
    const approvedOnly = document.getElementById("eoApprovedOnly")?.checked ?? true;
    const selReady = state.assets.filter(a => a.status === "ready" && state.selectedKeys.has(assetKey(a)));
    const pool = (selReady.length ? selReady : state.assets.filter(a => a.status === "ready"))
      .filter(a => !approvedOnly || a.review_state === "approved");
    const jobId = (selReady[0]?.job_id || pool[0]?.job_id || state.selectedJobId || "").trim();
    if (!jobId) { showToast("Select a job or ready asset to export", "err"); return; }
    const assetIds = selReady.length
      ? selReady.filter(a => (a.job_id || state.selectedJobId) === jobId).map(a => a.id)
      : null;
    const eng = document.getElementById("eoTargetEngine")?.value || "godot";
    const r = await fetch("/api/export_pack", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jobId,
        assetIds,
        approvedOnly,
        targetEngine: eng,
        includeGodot: eng === "godot",
        includeUnity: eng === "unity",
        includeAseprite: document.getElementById("eoIncludeAseprite")?.checked ?? true,
        packName: (document.getElementById("eoPackName")?.value || "").trim(),
        godotResRoot: (document.getElementById("eoGodotRoot")?.value || "").trim(),
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const res = await r.json();
    openKitExportBanner(`Exported (${eng}) ${res.sprites_exported || 0} sprites, ${res.animations_exported || 0} animations → ${res.pack_dir}`, res);
    await loadPacksHistory();
    closeStudioModal("exportOptionsModal");
  });
})();

// Slice 43B: UI Kit Live Token Preview, 9-Slice Guides, Restore Version, Project Swatches/Char Jumps, Shortcuts Modal
(() => {
  const applyLiveTokens = () => {
    const stage = document.getElementById("uikAssembledStage");
    if (!stage) return;
    const bg = document.getElementById("uikLiveBgCol")?.value || "#1B2234";
    const bd = document.getElementById("uikLiveBorderCol")?.value || "#4E6288";
    const ac = document.getElementById("uikLiveAccentCol")?.value || "#E6A832";
    stage.style.setProperty("--uik-live-bg", bg);
    stage.style.setProperty("--uik-live-border", bd);
    stage.style.setProperty("--uik-live-accent", ac);
    stage.querySelectorAll(".uik-stage-window").forEach(el => {
      el.style.backgroundColor = bg;
      el.style.outline = `2px solid ${bd}`;
      el.style.outlineOffset = "-2px";
      el.style.boxShadow = `inset 0 0 24px ${bg}, 0 0 0 1px ${bd}`;
    });
    stage.querySelectorAll(".uik-sub-panel, .uik-header-bar").forEach(el => {
      el.style.backgroundColor = bg;
      el.style.boxShadow = `inset 0 0 0 1px ${bd}`;
    });
    stage.querySelectorAll(".uik-stage-window strong").forEach(el => {
      el.style.color = ac;
    });
  };
  const LIVE_TO_STYLE_MAP = {
    uikLiveBgCol: "uikColBg",
    uikLiveBorderCol: "uikColMetal",
    uikLiveAccentCol: "uikColAccent",
  };
  const STYLE_TO_LIVE_MAP = {
    uikColBg: "uikLiveBgCol",
    uikColMetal: "uikLiveBorderCol",
    uikColAccent: "uikLiveAccentCol",
  };
  Object.entries(LIVE_TO_STYLE_MAP).forEach(([liveId, styleId]) => {
    const el = document.getElementById(liveId);
    if (el) {
      el.addEventListener("input", () => {
        el.dataset.userEdited = "1";
        const targetEl = document.getElementById(styleId);
        if (targetEl && /^#[0-9a-f]{6}$/i.test(el.value || "")) {
          targetEl.value = el.value;
        }
        applyLiveTokens();
      });
    }
  });
  Object.entries(STYLE_TO_LIVE_MAP).forEach(([styleId, liveId]) => {
    const selEl = document.getElementById(styleId);
    if (selEl) {
      selEl.addEventListener("input", () => {
        const liveEl = document.getElementById(liveId);
        if (liveEl && /^#[0-9a-f]{6}$/i.test(selEl.value || "")) {
          liveEl.dataset.userEdited = "1";
          liveEl.value = selEl.value;
          applyLiveTokens();
        }
      });
    }
  });
  document.getElementById("uikShowNineSliceChk")?.addEventListener("change", (e) => {
    const on = !!e.target.checked;
    document.getElementById("uikAssembledStage")?.classList.toggle("uik-nineslice-on", on);
    document.getElementById("uikNineSliceStressStrip")?.classList.toggle("uik-nineslice-on", on);
  });
  document.getElementById("uikLiveResetBtn")?.addEventListener("click", () => {
    ["uikLiveBgCol", "uikLiveBorderCol", "uikLiveAccentCol"].forEach(id => {
      const el = document.getElementById(id);
      if (el) delete el.dataset.userEdited;
    });
    const stage = document.getElementById("uikAssembledStage");
    if (stage) {
      stage.style.removeProperty("--uik-live-bg");
      stage.style.removeProperty("--uik-live-border");
      stage.style.removeProperty("--uik-live-accent");
    }
    if (typeof renderUiKitEditor === "function") renderUiKitEditor();
    showToast("Reset live token preview to kit palette", "ok");
  });
  document.getElementById("uikRestoreVerBtn")?.addEventListener("click", async () => {
    const kit = typeof getSelectedUiKit === "function" ? getSelectedUiKit() : null;
    if (!kit) return;
    const label = document.getElementById("uikVersionSelect")?.value || "";
    const picked = (kit.versions || []).find(v => v.label === label);
    if (!picked || !picked.design_system) {
      showToast("Select an archived version snapshot first", "warn");
      return;
    }
    const r = await fetch(`/api/ui_kits/${encodeURIComponent(kit.id)}/revise`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ designSystem: picked.design_system, reason: `Restored ${picked.label}` }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    state.uiKits = state.uiKits.map(k => k.id === kit.id ? d.ui_kit : k);
    renderUiKitSelector();
    renderUiKitEditor();
    showToast(`Restored UI kit version ${picked.label}`, "ok");
  });

  document.getElementById("epAddSwatchBtn")?.addEventListener("click", () => {
    const col = (document.getElementById("epAddSwatchColor")?.value || "#38BDF8").toUpperCase();
    const inp = document.getElementById("epPalette");
    if (!inp) return;
    const cur = inp.value.split(",").map(s => s.trim().toUpperCase()).filter(Boolean);
    if (!cur.includes(col)) cur.push(col);
    inp.value = cur.join(", ");
    showToast(`Added swatch ${col} to project palette`, "ok");
  });
  document.getElementById("epCharsRow")?.addEventListener("click", (e) => {
    const pill = e.target.closest("[data-epchar]");
    if (!pill) return;
    const cid = pill.dataset.epchar || "";
    if (typeof openStudioPage === "function") openStudioPage("characters", "kit", { scrollTop: true });
    const sel = document.getElementById("kitCharSel");
    if (sel && [...sel.options].some(o => o.value === cid)) {
      sel.value = cid;
      sel.dispatchEvent(new Event("change"));
    }
    showToast(`Opened Pose Kit for character ${cid}`, "ok");
  });
  document.getElementById("epShowSysLorasChk")?.addEventListener("change", () => {
    const sel = document.getElementById("epStyleLoraSel");
    if (typeof refreshAvailableLoras === "function") refreshAvailableLoras(sel ? sel.value : "");
  });

  document.getElementById("topbarShortcutsBtn")?.addEventListener("click", () => {
    if (typeof openStudioModal === "function") openStudioModal("shortcutsModal");
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "?" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const tag = (document.activeElement?.tagName || "").toUpperCase();
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag) || document.activeElement?.isContentEditable) return;
    ev.preventDefault();
    if (typeof openStudioModal === "function") openStudioModal("shortcutsModal");
  });
})();
