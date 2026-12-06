// =========================================================================
// SLICE 41: CANVAS-FIRST STUDIO STAGES, LAYERED PIXEL UNDO & PARALLAX
// =========================================================================
(() => {
  const _varImgCache = new Map();
  let _mannequinHeroImg = null;
  let _mannequinHeroUrl = "";

  // -----------------------------------------------------------------------
  // 1. Stage Router
  // -----------------------------------------------------------------------
  function syncSlice41Stages() {
    const isStudio = state.activeView === "create" && state.createMode === "studio";
    const cat = state.activeCategory;
    const sub = state.charSubMode;

    const showVar = isStudio && ((cat === "characters" && sub === "hero") || cat === "items");
    const showPose = isStudio && cat === "characters" && sub === "kit";
    const showAnim = isStudio && cat === "animations";
    const showEnv = isStudio && cat === "environments";

    document.getElementById("variationStageCard")?.classList.toggle("open", showVar);
    document.getElementById("poseMannequinCard")?.classList.toggle("open", showPose);
    document.getElementById("animStageCard")?.classList.toggle("open", showAnim);
    document.getElementById("envParallaxCard")?.classList.toggle("open", showEnv);

    if (showVar) renderVariationStage();
    if (showPose) { _loadMannequinHeroFromPicker(); drawPoseMannequin(); }
    if (showAnim) _syncAnimStageSources();
    else _stopAnimPlayerLoop();
    if (showEnv) _ensureEnvParallaxLoop();
    else _stopEnvParallaxLoop();
  }
  window.syncSlice41Stages = syncSlice41Stages;

  // -----------------------------------------------------------------------
  // 2. Scenario-Style 4-Up Candidate Variation Grid + Items Multi-Scale Strip
  // -----------------------------------------------------------------------
  let _selectedScaleItemKey = "";

  function _drawItemsScaleStrip() {
    const wrap = document.getElementById("itemsScaleStripWrap");
    const strip = document.getElementById("itemsScaleStrip");
    if (!wrap || !strip) return;
    const isItems = state.activeCategory === "items";
    wrap.style.display = isItems ? "" : "none";
    if (!isItems) return;

    const readyStills = state.assets.filter(a => a.kind === "still" && a.status === "ready");
    let chosen = readyStills.find(a => assetKey(a) === _selectedScaleItemKey) || readyStills[0];
    if (!chosen) {
      strip.innerHTML = `<span class="field-hint">Generate or import an item icon above to inspect 16 / 32 / 64 / 128px legibility.</span>`;
      return;
    }
    const rarity = document.getElementById("itemsRaritySel")?.value || "rare";
    const sizes = [16, 32, 64, 128];
    strip.innerHTML = sizes.map(sz => {
      const box = Math.max(28, sz + 10);
      return `<div class="item-scale-cell">
        <div class="item-slot-frame rarity-${esc(rarity)}" style="width:${box}px;height:${box}px">
          <img src="${esc(chosen.preview_url)}" alt="${esc(chosen.name)} ${sz}px" style="width:${sz}px;height:${sz}px;object-fit:contain;image-rendering:pixelated">
        </div>
        <span>${sz}×${sz} · ${esc(rarity)}</span>
      </div>`;
    }).join("") + `<div style="margin-left:auto;font-size:11.5px;color:var(--muted);max-width:210px">Inspecting <strong>${esc(chosen.name)}</strong> across crisp inventory scales.</div>`;
  }

  function renderVariationStage() {
    const grid = document.getElementById("varGrid4Up");
    const card = document.getElementById("variationStageCard");
    if (!grid || !card) return;
    const isItems = state.activeCategory === "items";
    const titleEl = document.getElementById("varStageTitle");
    if (titleEl) {
      titleEl.textContent = isItems
        ? "Items & Icons 4-Up Stage & Inventory Legibility"
        : "4-Up Candidate Variation Stage";
    }

    const filterMode = document.getElementById("varFilterSel")?.value || "all";
    let pool = state.assets
      .filter(a => a.kind === "still" && a.status === "ready")
      .sort((a, b) => Number(b.mtime || 0) - Number(a.mtime || 0));
    if (filterMode === "pending") pool = pool.filter(a => (a.review_state || "pending") === "pending");
    else if (filterMode === "approved") pool = pool.filter(a => a.review_state === "approved");
    const top4 = pool.slice(0, 4);

    if (!top4.length) {
      grid.innerHTML = `<div class="field-hint" style="grid-column:1/-1;padding:18px;text-align:center">No ready candidate sprites match this filter yet. Generate sprites on the left or switch Project / filter.</div>`;
      _drawItemsScaleStrip();
      return;
    }
    if (!_selectedScaleItemKey || !pool.some(a => assetKey(a) === _selectedScaleItemKey)) {
      _selectedScaleItemKey = assetKey(top4[0]);
    }

    grid.innerHTML = top4.map(a => {
      const k = assetKey(a);
      const rev = a.review_state || "pending";
      const pillCls = rev === "approved" ? "teal" : (rev === "rejected" ? "red" : "amber");
      const jid = a.job_id || state.selectedJobId || "";
      const isSel = k === _selectedScaleItemKey;
      return `<div class="var-card${isSel ? " active" : ""}" data-var-key="${esc(k)}">
        <div class="var-card-img" data-var-preview="${esc(k)}" title="Click to select for preview / 16-128px strip">
          <img src="${esc(a.preview_url)}" alt="${esc(a.name)}" loading="lazy">
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px">
          <strong style="font-size:12.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(a.name)}</strong>
          <span class="pill ${pillCls}">${esc(rev)}</span>
        </div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;font-size:11px;color:var(--dim)">
          ${a.width ? `<span>${a.width}×${a.height}</span>` : ""}
          ${a.qa_score != null ? `<span>· QA ${a.qa_score}</span>` : ""}
        </div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:auto">
          <button type="button" class="btn btn-teal btn-sm var-approve-btn" data-key="${esc(k)}">Approve</button>
          <button type="button" class="btn btn-danger btn-sm var-reject-btn" data-key="${esc(k)}">Reject</button>
          <button type="button" class="btn btn-sm var-pin-btn" data-key="${esc(k)}">Pin Ref</button>
          <button type="button" class="btn btn-sm var-zoom-btn" data-var-zoom="${esc(k)}" title="Inspect full size">Zoom</button>
          <button type="button" class="btn btn-sm var-reroll-btn" data-jid="${esc(jid)}" data-name="${esc(a.name)}">Reroll</button>
          <button type="button" class="btn btn-sm var-refine-btn" data-jid="${esc(jid)}" data-id="${esc(a.id)}">Refine</button>
        </div>
      </div>`;
    }).join("");

    _drawItemsScaleStrip();
  }
  window.renderVariationStage = renderVariationStage;

  document.getElementById("varFilterSel")?.addEventListener("change", renderVariationStage);
  document.getElementById("itemsRaritySel")?.addEventListener("change", _drawItemsScaleStrip);
  document.getElementById("varViewAllBtn")?.addEventListener("click", () => setActiveView("library"));

  document.getElementById("varGrid4Up")?.addEventListener("click", async (e) => {
    const zoomBtn = e.target.closest("[data-var-zoom]");
    if (zoomBtn) {
      _selectedScaleItemKey = zoomBtn.dataset.varZoom;
      if (state.activeCategory === "items") _drawItemsScaleStrip();
      const asset = state.assets.find(a => assetKey(a) === _selectedScaleItemKey);
      if (asset) {
        document.getElementById("lbTitle").textContent = asset.name;
        document.getElementById("lbImg").src = asset.preview_url;
        document.getElementById("lbLinks").innerHTML = "";
        document.getElementById("lbMeta").textContent = `${asset.job_id || ""} · ${asset.width || "?"}×${asset.height || "?"}`;
        openStudioModal("lightbox");
      }
      return;
    }
    const prev = e.target.closest("[data-var-preview]");
    if (prev) {
      _selectedScaleItemKey = prev.dataset.varPreview;
      renderVariationStage();
      return;
    }
    const appBtn = e.target.closest(".var-approve-btn");
    if (appBtn) { await applyReviewToKeys([appBtn.dataset.key], "approved"); renderVariationStage(); return; }
    const rejBtn = e.target.closest(".var-reject-btn");
    if (rejBtn) { await applyReviewToKeys([rejBtn.dataset.key], "rejected"); renderVariationStage(); return; }
    const pinBtn = e.target.closest(".var-pin-btn");
    if (pinBtn) {
      const proj = getActiveProject();
      const asset = state.assets.find(a => assetKey(a) === pinBtn.dataset.key);
      if (!proj || !asset) { showToast("Activate a workspace project first to pin Style Refs", "warn"); return; }
      const r = await fetch(`/api/projects/${encodeURIComponent(proj.id)}/references`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ jobId: asset.job_id, filename: asset.file, label: asset.name }),
      });
      showToast(r.ok ? `Pinned ${asset.name} to ${proj.name} Style Refs` : await r.text(), r.ok ? "ok" : "err");
      return;
    }
    const rerBtn = e.target.closest(".var-reroll-btn");
    if (rerBtn) {
      const proj = getActiveProject();
      const r = await fetch("/api/run/rerun", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sourceJobId: rerBtn.dataset.jid,
          names: [rerBtn.dataset.name],
          mode: "reroll",
          projectId: proj ? proj.id : "",
        }),
      });
      if (!r.ok) { showToast(await r.text(), "err"); return; }
      const res = await r.json();
      state.selectedJobId = res.job_id;
      showToast(`Queued reroll ${res.job_id}`, "ok");
      await refreshActiveAssets();
      return;
    }
    const refBtn = e.target.closest(".var-refine-btn");
    if (refBtn && typeof openWorkbenchTarget === "function") {
      openWorkbenchTarget({ target_type: "job_still", source_id: refBtn.dataset.jid, item_id: refBtn.dataset.id });
    }
  });

  // -----------------------------------------------------------------------
  // 3. Pose Kit Interactive 13-Joint 2D Keypoint Mannequin
  // -----------------------------------------------------------------------
  const POSE_PRESETS = {
    reset: {
      head: [0.50, 0.16], neck: [0.50, 0.27], pelvis: [0.50, 0.54],
      r_shoulder: [0.40, 0.29], r_elbow: [0.27, 0.30], r_hand: [0.16, 0.31],
      l_shoulder: [0.60, 0.29], l_elbow: [0.73, 0.30], l_hand: [0.84, 0.31],
      r_knee: [0.44, 0.72], r_foot: [0.42, 0.89], l_knee: [0.56, 0.72], l_foot: [0.58, 0.89],
    },
    idle_stance: {
      head: [0.51, 0.17], neck: [0.49, 0.28], pelvis: [0.48, 0.54],
      l_shoulder: [0.42, 0.31], l_elbow: [0.52, 0.41], l_hand: [0.64, 0.36],
      r_shoulder: [0.55, 0.30], r_elbow: [0.63, 0.40], r_hand: [0.72, 0.32],
      l_knee: [0.40, 0.71], l_foot: [0.35, 0.89], r_knee: [0.60, 0.71], r_foot: [0.64, 0.89],
    },
    guard_block: {
      head: [0.47, 0.21], neck: [0.46, 0.31], pelvis: [0.46, 0.56],
      l_shoulder: [0.42, 0.33], l_elbow: [0.57, 0.39], l_hand: [0.61, 0.24],
      r_shoulder: [0.52, 0.33], r_elbow: [0.64, 0.39], r_hand: [0.65, 0.23],
      l_knee: [0.39, 0.72], l_foot: [0.35, 0.89], r_knee: [0.57, 0.72], r_foot: [0.61, 0.89],
    },
    punch_strike: {
      head: [0.56, 0.19], neck: [0.54, 0.29], pelvis: [0.46, 0.54],
      l_shoulder: [0.44, 0.31], l_elbow: [0.34, 0.38], l_hand: [0.30, 0.35],
      r_shoulder: [0.59, 0.30], r_elbow: [0.74, 0.31], r_hand: [0.89, 0.31],
      l_knee: [0.36, 0.71], l_foot: [0.27, 0.89], r_knee: [0.63, 0.70], r_foot: [0.70, 0.89],
    },
    uppercut: {
      head: [0.53, 0.18], neck: [0.52, 0.28], pelvis: [0.48, 0.52],
      l_shoulder: [0.43, 0.31], l_elbow: [0.34, 0.38], l_hand: [0.36, 0.29],
      r_shoulder: [0.58, 0.26], r_elbow: [0.69, 0.21], r_hand: [0.66, 0.08],
      l_knee: [0.40, 0.69], l_foot: [0.34, 0.88], r_knee: [0.62, 0.68], r_foot: [0.68, 0.88],
    },
    kick_strike: {
      head: [0.42, 0.20], neck: [0.43, 0.30], pelvis: [0.47, 0.54],
      l_shoulder: [0.36, 0.32], l_elbow: [0.29, 0.42], l_hand: [0.25, 0.34],
      r_shoulder: [0.49, 0.32], r_elbow: [0.58, 0.40], r_hand: [0.66, 0.34],
      l_knee: [0.44, 0.72], l_foot: [0.42, 0.90], r_knee: [0.68, 0.50], r_foot: [0.88, 0.44],
    },
    crouch_kick: {
      head: [0.43, 0.42], neck: [0.45, 0.52], pelvis: [0.47, 0.74],
      l_shoulder: [0.37, 0.54], l_elbow: [0.29, 0.66], l_hand: [0.22, 0.78],
      r_shoulder: [0.52, 0.54], r_elbow: [0.57, 0.44], r_hand: [0.61, 0.35],
      l_knee: [0.41, 0.82], l_foot: [0.37, 0.91], r_knee: [0.68, 0.78], r_foot: [0.90, 0.82],
    },
    special_windup: {
      head: [0.45, 0.22], neck: [0.47, 0.32], pelvis: [0.48, 0.58],
      l_shoulder: [0.40, 0.34], l_elbow: [0.27, 0.26], l_hand: [0.22, 0.16],
      r_shoulder: [0.54, 0.34], r_elbow: [0.67, 0.26], r_hand: [0.74, 0.16],
      l_knee: [0.36, 0.74], l_foot: [0.30, 0.90], r_knee: [0.62, 0.74], r_foot: [0.68, 0.90],
    },
    ko_knockdown: {
      head: [0.16, 0.77], neck: [0.26, 0.79], pelvis: [0.52, 0.82],
      l_shoulder: [0.28, 0.74], l_elbow: [0.21, 0.68], l_hand: [0.14, 0.72],
      r_shoulder: [0.29, 0.83], r_elbow: [0.39, 0.86], r_hand: [0.46, 0.85],
      l_knee: [0.68, 0.76], l_foot: [0.83, 0.85], r_knee: [0.71, 0.85], r_foot: [0.86, 0.87],
    },
  };
  const POSE_EDGES = [
    ["head", "neck", "#A78BFA"], ["neck", "pelvis", "#A78BFA"],
    ["neck", "l_shoulder", "#38BDF8"], ["l_shoulder", "l_elbow", "#38BDF8"], ["l_elbow", "l_hand", "#38BDF8"],
    ["neck", "r_shoulder", "#F59E0B"], ["r_shoulder", "r_elbow", "#F59E0B"], ["r_elbow", "r_hand", "#F59E0B"],
    ["pelvis", "l_knee", "#38BDF8"], ["l_knee", "l_foot", "#38BDF8"],
    ["pelvis", "r_knee", "#F59E0B"], ["r_knee", "r_foot", "#F59E0B"],
  ];
  let _poseJoints = JSON.parse(JSON.stringify(POSE_PRESETS.idle_stance));
  let _dragJointKey = "";

  function _loadMannequinHeroFromPicker() {
    const sel = document.getElementById("kitSpriteSel");
    const opt = sel && sel.options[sel.selectedIndex];
    const url = (opt && opt.dataset && opt.dataset.url) || "";
    if (url === _mannequinHeroUrl) return;
    _mannequinHeroUrl = url;
    if (!url) { _mannequinHeroImg = null; drawPoseMannequin(); return; }
    const im = new Image();
    im.onload = () => { _mannequinHeroImg = im; drawPoseMannequin(); };
    im.src = url;
  }

  function _updatePoseKinematicsText() {
    const out = document.getElementById("poseMannequinDesc");
    if (!out) return;
    const j = _poseJoints;
    const clues = [];
    if (j.pelvis[1] > 0.72) clues.push("grounded knocked-down horizontal silhouette on floor");
    else if (j.pelvis[1] > 0.58) clues.push("low coiled fighting crouch");
    else clues.push("balanced upright combat stance");
    if (j.r_hand[0] - j.r_shoulder[0] > 0.22) clues.push("right arm fully extended forward punch");
    if (j.l_hand[1] < j.neck[1] && j.r_hand[1] < j.neck[1]) clues.push("both fists raised high near face/overhead");
    if (j.r_foot[1] < 0.62 || j.l_foot[1] < 0.62) clues.push("high extended roundhouse/side kick leg");
    out.value = `Side-view 2D fighter pose guide: ${clues.join(", ")}.`;
  }

  function drawPoseMannequin() {
    const cv = document.getElementById("poseMannequinCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0b111d";
    ctx.fillRect(0, 0, W, H);

    // Subtle ground grid
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      ctx.beginPath(); ctx.moveTo((W / 6) * i, 0); ctx.lineTo((W / 6) * i, H); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, (H / 6) * i); ctx.lineTo(W, (H / 6) * i); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
    ctx.beginPath(); ctx.moveTo(16, H * 0.90); ctx.lineTo(W - 16, H * 0.90); ctx.stroke();

    const ghostAlpha = Number(document.getElementById("poseGhostAlpha")?.value ?? 35) / 100;
    if (_mannequinHeroImg && _mannequinHeroImg.complete && ghostAlpha > 0) {
      const pad = 24;
      const sc = Math.min((W - pad * 2) / _mannequinHeroImg.width, (H - pad * 2) / _mannequinHeroImg.height);
      const dw = _mannequinHeroImg.width * sc, dh = _mannequinHeroImg.height * sc;
      ctx.save();
      ctx.globalAlpha = ghostAlpha;
      ctx.drawImage(_mannequinHeroImg, (W - dw) * 0.5, H * 0.90 - dh, dw, dh);
      ctx.restore();
    }

    for (const [a, b, col] of POSE_EDGES) {
      const pa = _poseJoints[a], pb = _poseJoints[b];
      if (!pa || !pb) continue;
      ctx.strokeStyle = col;
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(pa[0] * W, pa[1] * H);
      ctx.lineTo(pb[0] * W, pb[1] * H);
      ctx.stroke();
    }

    for (const [key, pt] of Object.entries(_poseJoints)) {
      const x = pt[0] * W, y = pt[1] * H;
      const isRight = key.startsWith("r_");
      const isLeft = key.startsWith("l_");
      ctx.beginPath();
      ctx.arc(x, y, key === "head" ? 9 : 6, 0, Math.PI * 2);
      ctx.fillStyle = isRight ? "#F59E0B" : (isLeft ? "#38BDF8" : "#C084FC");
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#090D16";
      ctx.stroke();
    }
    _updatePoseKinematicsText();
  }

  (() => {
    const cv = document.getElementById("poseMannequinCanvas");
    if (!cv) return;
    const norm = (ev) => {
      const r = cv.getBoundingClientRect();
      return [
        Math.max(0.03, Math.min(0.97, (ev.clientX - r.left) / Math.max(1, r.width))),
        Math.max(0.03, Math.min(0.97, (ev.clientY - r.top) / Math.max(1, r.height))),
      ];
    };
    const _autoEnableMannequinGuide = () => {
      const chk = document.getElementById("kitUseMannequinChk");
      if (chk && !chk.checked) chk.checked = true;
    };
    cv.addEventListener("pointerdown", (ev) => {
      const [nx, ny] = norm(ev);
      let best = "", bestD = 0.075;
      for (const [k, pt] of Object.entries(_poseJoints)) {
        const d = Math.hypot(pt[0] - nx, pt[1] - ny);
        if (d < bestD) { bestD = d; best = k; }
      }
      if (best) {
        _dragJointKey = best;
        _autoEnableMannequinGuide();
        cv.style.cursor = "grabbing";
        cv.setPointerCapture(ev.pointerId);
      }
    });
    cv.addEventListener("pointermove", (ev) => {
      if (!_dragJointKey) return;
      _poseJoints[_dragJointKey] = norm(ev);
      _autoEnableMannequinGuide();
      drawPoseMannequin();
    });
    const endDrag = (ev) => {
      if (!_dragJointKey) return;
      _dragJointKey = "";
      cv.style.cursor = "grab";
      try { cv.releasePointerCapture(ev.pointerId); } catch {}
    };
    cv.addEventListener("pointerup", endDrag);
    cv.addEventListener("pointercancel", endDrag);
  })();

  document.getElementById("poseGhostAlpha")?.addEventListener("input", (e) => {
    const valEl = document.getElementById("poseGhostVal");
    if (valEl) valEl.textContent = `${e.target.value}%`;
    drawPoseMannequin();
  });
  document.getElementById("kitSpriteSel")?.addEventListener("change", _loadMannequinHeroFromPicker);
  document.getElementById("posePresetBtnBar")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-pose-preset]");
    if (!btn) return;
    const preset = POSE_PRESETS[btn.dataset.posePreset];
    if (!preset) return;
    const chk = document.getElementById("kitUseMannequinChk");
    if (chk && !chk.checked) chk.checked = true;
    _poseJoints = JSON.parse(JSON.stringify(preset));
    drawPoseMannequin();
  });
  document.getElementById("poseCopyGuideBtn")?.addEventListener("click", async () => {
    const txt = document.getElementById("poseMannequinDesc")?.value || "";
    if (!txt) return;
    try { await navigator.clipboard.writeText(txt); showToast("Copied pose guidance prompt", "ok"); }
    catch (_) { showToast(txt, "ok"); }
  });
  document.getElementById("poseDownloadPngBtn")?.addEventListener("click", () => {
    const cv = document.getElementById("poseMannequinCanvas");
    if (!cv) return;
    const a = document.createElement("a");
    a.href = cv.toDataURL("image/png");
    a.download = "pose_mannequin_guide.png";
    a.click();
  });
  window.getCustomPoseJoints = () => JSON.parse(JSON.stringify(_poseJoints));
  window.setCustomPoseJoints = (joints) => {
    if (!joints || typeof joints !== "object") return;
    _poseJoints = { ..._poseJoints, ...JSON.parse(JSON.stringify(joints)) };
    drawPoseMannequin();
  };
  document.getElementById("poseSendToAnimBtn")?.addEventListener("click", () => {
    const animChk = document.getElementById("animUseMannequinChk");
    if (animChk) animChk.checked = true;
    const kitChk = document.getElementById("kitUseMannequinChk");
    if (kitChk && !kitChk.checked) kitChk.checked = true;
    if (typeof setActiveCategory === "function") setActiveCategory("animations");
    else document.getElementById("catAnimationsBtn")?.click();
    showToast("Custom pose skeleton armed for Wan Fun-Control in Animate", "ok");
  });

  // -----------------------------------------------------------------------
  // 4. Animations Live Stage: Player, Onion Skin & Loop Seam
  // -----------------------------------------------------------------------
  const _animStage = { playing: false, raf: 0, lastTs: 0, frame: 0, count: 16, cols: 16, rows: 1, img: null, endImg: null };

  function _loadStageImg(url, cb) {
    if (!url) { cb(null); return; }
    if (_varImgCache.has(url)) { cb(_varImgCache.get(url)); return; }
    const im = new Image();
    im.onload = () => { _varImgCache.set(url, im); cb(im); };
    im.onerror = () => cb(null);
    im.src = url;
  }

  function _syncAnimStageSources() {
    const sel = document.getElementById("animClipSel");
    if (!sel) return;
    const anims = state.assets.filter(a => a.kind === "animation" && a.status === "ready");
    const prev = sel.value;
    const opts = anims.map(a => `<option value="${esc(assetKey(a))}">${esc(a.name)} (${a.frames || "?"}f)</option>`);
    opts.push(`<option value="__keyframe__">Keyframe Preview (Start -> End)</option>`);
    sel.innerHTML = opts.join("");
    if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
    else sel.selectedIndex = 0;
    _loadSelectedAnimStage();
  }

  function _loadSelectedAnimStage() {
    const sel = document.getElementById("animClipSel");
    const val = sel ? sel.value : "__keyframe__";
    if (val && val !== "__keyframe__") {
      const a = state.assets.find(x => assetKey(x) === val);
      const srcUrl = a ? (a.sheet_url || a.preview_url) : "";
      if (a && srcUrl) {
        if (a.fps) {
          const fpsEl = document.getElementById("animFpsRange");
          const valEl = document.getElementById("animFpsVal");
          if (fpsEl) fpsEl.value = String(a.fps);
          if (valEl) valEl.textContent = String(a.fps);
        }
        _loadStageImg(srcUrl, (im) => {
          _animStage.img = im;
          _animStage.endImg = null;
          if (im && im.naturalWidth > 0 && im.naturalHeight > 0) {
            const declared = Number(a.frames || 0);
            const approxStripCols = Math.max(1, Math.round(im.naturalWidth / im.naturalHeight));
            if (a.cols && declared) {
              _animStage.cols = Number(a.cols);
              _animStage.rows = Number(a.rows || Math.max(1, Math.ceil(declared / Number(a.cols))));
              _animStage.count = declared;
            } else if (approxStripCols >= 2 && im.naturalWidth > im.naturalHeight) {
              _animStage.cols = declared || approxStripCols;
              _animStage.rows = Number(a.rows || 1);
              _animStage.count = declared || approxStripCols;
            } else if (declared > 1 && im.naturalWidth >= im.naturalHeight) {
              const gCols = Math.max(1, Math.ceil(Math.sqrt(declared)));
              _animStage.cols = gCols;
              _animStage.rows = Number(a.rows || Math.max(1, Math.ceil(declared / gCols)));
              _animStage.count = declared;
            } else {
              _animStage.cols = 1;
              _animStage.rows = 1;
              _animStage.count = 1;
            }
          }
          _animStage.frame = 0;
          _renderAnimFilmstrip();
          drawAnimStageFrame();
        });
        return;
      }
    }
    const startOpt = document.getElementById("animSpriteSel")?.selectedOptions?.[0];
    const endOpt = document.getElementById("animEndSel")?.selectedOptions?.[0];
    const startUrl = startOpt?.dataset?.url || "";
    const endUrl = endOpt?.dataset?.url || "";
    _animStage.cols = 1;
    _animStage.rows = 1;
    _animStage.count = endUrl ? 2 : 1;
    _animStage.frame = 0;
    _loadStageImg(startUrl, (sIm) => {
      _animStage.img = sIm;
      _loadStageImg(endUrl, (eIm) => {
        _animStage.endImg = eIm;
        _renderAnimFilmstrip();
        drawAnimStageFrame();
      });
    });
  }

  function _drawSingleAnimCell(ctx, idx, x, y, w, h, alpha = 1.0) {
    if (!_animStage.img && !_animStage.endImg) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    if (document.getElementById("animClipSel")?.value === "__keyframe__" || !_animStage.img) {
      const im = idx === 1 && _animStage.endImg ? _animStage.endImg : _animStage.img;
      if (im && im.naturalWidth > 0) {
        const sc = Math.min(w / im.naturalWidth, h / im.naturalHeight);
        const dw = im.naturalWidth * sc, dh = im.naturalHeight * sc;
        ctx.drawImage(im, x + (w - dw) * 0.5, y + (h - dh) * 0.5, dw, dh);
      }
    } else {
      const im = _animStage.img;
      const cols = Math.max(1, _animStage.cols);
      const rows = Math.max(1, _animStage.rows || Math.ceil(_animStage.count / cols));
      const cw = im.naturalWidth / cols, ch = im.naturalHeight / rows;
      const sx = (idx % cols) * cw, sy = Math.floor(idx / cols) * ch;
      const sc = Math.min(w / cw, h / ch);
      const dw = cw * sc, dh = ch * sc;
      ctx.drawImage(im, sx, sy, cw, ch, x + (w - dw) * 0.5, y + (h - dh) * 0.5, dw, dh);
    }
    ctx.restore();
  }

  function drawAnimStageFrame() {
    const cv = document.getElementById("animStageCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const bg = document.getElementById("animBgSel")?.value || "checker";
    ctx.clearRect(0, 0, W, H);
    if (bg === "dark") { ctx.fillStyle = "#090D16"; ctx.fillRect(0, 0, W, H); }
    else if (bg === "light") { ctx.fillStyle = "#E2E8F0"; ctx.fillRect(0, 0, W, H); }

    const count = Math.max(1, _animStage.count);
    const f = Math.max(0, Math.min(count - 1, _animStage.frame));
    const seam = !!document.getElementById("animSeamChk")?.checked && count >= 2;
    const onion = !!document.getElementById("animOnionChk")?.checked && count >= 2;
    const zoom = Number(document.getElementById("animZoomSel")?.value || 1);
    ctx.imageSmoothingEnabled = false;

    if (!_animStage.img) {
      ctx.fillStyle = "#8A9CB8";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Select a hero sprite or generated animation clip above", W * 0.5, H * 0.5);
    } else if (seam) {
      const halfW = W * 0.5 - 6;
      const padH = H * zoom;
      _drawSingleAnimCell(ctx, count - 1, 0, (H - padH) * 0.5, halfW, padH, 1.0);
      _drawSingleAnimCell(ctx, 0, W * 0.5 + 6, (H - padH) * 0.5, halfW, padH, 1.0);
      ctx.strokeStyle = "#38BDF8";
      ctx.beginPath(); ctx.moveTo(W * 0.5, 0); ctx.lineTo(W * 0.5, H); ctx.stroke();
      ctx.fillStyle = "#E2E8F0"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "left";
      ctx.fillText(`End F${count}`, 8, 16);
      ctx.fillText("Start F1", W * 0.5 + 10, 16);
    } else {
      const dw = (W - 24) * zoom, dh = (H - 24) * zoom;
      const dx = (W - dw) * 0.5, dy = (H - dh) * 0.5;
      if (onion) {
        const prevIdx = (f - 1 + count) % count;
        _drawSingleAnimCell(ctx, prevIdx, dx, dy, dw, dh, 0.28);
      }
      _drawSingleAnimCell(ctx, f, dx, dy, dw, dh, 1.0);
    }

    const scrub = document.getElementById("animFrameScrub");
    const badge = document.getElementById("animFrameBadge");
    if (scrub) { scrub.max = String(Math.max(0, count - 1)); scrub.value = String(f); }
    if (badge) badge.textContent = `F ${f + 1}/${count}`;
    document.querySelectorAll("#animFilmstrip .anim-frame-cell").forEach((el, i) => {
      el.classList.toggle("active", i === f);
    });
  }

  function _renderAnimFilmstrip() {
    const strip = document.getElementById("animFilmstrip");
    if (!strip) return;
    const n = Math.max(1, Math.min(24, _animStage.count));
    strip.innerHTML = Array.from({ length: n }, (_, i) =>
      `<button type="button" class="anim-frame-cell${i === _animStage.frame ? " active" : ""}" data-af="${i}"><span>#${i + 1}</span></button>`
    ).join("");
  }

  function _stopAnimPlayerLoop() {
    _animStage.playing = false;
    if (_animStage.raf) cancelAnimationFrame(_animStage.raf);
    _animStage.raf = 0;
    const btn = document.getElementById("animPlayBtn");
    if (btn) btn.textContent = "Play";
  }

  function _tickAnimPlayer(ts) {
    if (!_animStage.playing || state.activeView !== "create" || state.createMode !== "studio" || state.activeCategory !== "animations") {
      _stopAnimPlayerLoop();
      return;
    }
    const fps = Number(document.getElementById("animFpsRange")?.value || 12);
    if (ts - _animStage.lastTs >= 1000 / Math.max(1, fps)) {
      _animStage.lastTs = ts;
      _animStage.frame = (_animStage.frame + 1) % Math.max(1, _animStage.count);
      drawAnimStageFrame();
    }
    _animStage.raf = requestAnimationFrame(_tickAnimPlayer);
  }

  document.getElementById("animPlayBtn")?.addEventListener("click", () => {
    if (_animStage.playing) { _stopAnimPlayerLoop(); return; }
    _animStage.playing = true;
    _animStage.lastTs = performance.now();
    document.getElementById("animPlayBtn").textContent = "Pause";
    _animStage.raf = requestAnimationFrame(_tickAnimPlayer);
  });
  document.getElementById("animClipSel")?.addEventListener("change", _loadSelectedAnimStage);
  document.getElementById("animSpriteSel")?.addEventListener("change", () => { if (state.activeCategory === "animations") _loadSelectedAnimStage(); });
  document.getElementById("animEndSel")?.addEventListener("change", () => { if (state.activeCategory === "animations") _loadSelectedAnimStage(); });
  document.getElementById("animFrameScrub")?.addEventListener("input", (e) => {
    _stopAnimPlayerLoop();
    _animStage.frame = Number(e.target.value || 0);
    drawAnimStageFrame();
  });
  document.getElementById("animFpsRange")?.addEventListener("input", (e) => {
    const val = document.getElementById("animFpsVal");
    if (val) val.textContent = e.target.value;
  });
  ["animOnionChk", "animSeamChk", "animZoomSel", "animBgSel"].forEach(id => {
    document.getElementById(id)?.addEventListener("change", drawAnimStageFrame);
  });
  document.getElementById("animFilmstrip")?.addEventListener("click", (e) => {
    const cell = e.target.closest("[data-af]");
    if (!cell) return;
    _stopAnimPlayerLoop();
    _animStage.frame = Number(cell.dataset.af || 0);
    drawAnimStageFrame();
  });

  // -----------------------------------------------------------------------
  // 5. Workbench Client Per-Stroke Undo/Redo + Multi-Layer Stack + Mat Expand
  // -----------------------------------------------------------------------
  const _wbLayerState = {
    layers: [],
    activeIdx: 0,
    undoStack: [],
    redoStack: [],
  };

  function _cloneCanvasWithData(src) {
    const c = document.createElement("canvas");
    c.width = src.width; c.height = src.height;
    c.getContext("2d").drawImage(src, 0, 0);
    return c;
  }

  function _syncUndoBadges() {
    const uBtn = document.getElementById("wbPxUndoBtn");
    const rBtn = document.getElementById("wbPxRedoBtn");
    const lBtn = document.getElementById("wbLayersToggleBtn");
    if (uBtn) {
      uBtn.textContent = `Undo (${_wbLayerState.undoStack.length})`;
      uBtn.disabled = _wbLayerState.undoStack.length === 0;
    }
    if (rBtn) {
      rBtn.textContent = `Redo (${_wbLayerState.redoStack.length})`;
      rBtn.disabled = _wbLayerState.redoStack.length === 0;
    }
    if (lBtn) {
      lBtn.textContent = `Layers (${Math.max(1, _wbLayerState.layers.length)})`;
    }
  }

  function _renderLayersPanel() {
    const list = document.getElementById("wbLayersList");
    if (!list) return;
    if (!_wbLayerState.layers.length) {
      list.innerHTML = `<div class="field-hint" style="margin-top:4px">Load a sprite to edit pixel layers.</div>`;
      _syncUndoBadges();
      return;
    }
    list.innerHTML = _wbLayerState.layers.map((l, idx) => `
      <div class="wb-layer-row${idx === _wbLayerState.activeIdx ? " active" : ""}" data-layer-idx="${idx}">
        <input type="checkbox" class="wb-layer-vis" data-idx="${idx}" ${l.visible ? "checked" : ""} title="Toggle layer visibility">
        <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(l.name)}</span>
        <input type="range" class="wb-layer-op" data-idx="${idx}" min="10" max="100" value="${Math.round(l.opacity * 100)}" style="width:68px" title="Layer opacity">
        ${_wbLayerState.layers.length > 1 ? `<button type="button" class="btn btn-sm wb-layer-del" data-idx="${idx}" style="padding:1px 6px">×</button>` : ""}
      </div>
    `).reverse().join("");
    _syncUndoBadges();
  }

  function _snapshotState() {
    return {
      activeIdx: _wbLayerState.activeIdx,
      layers: _wbLayerState.layers.map(l => ({
        id: l.id,
        name: l.name,
        visible: l.visible,
        opacity: l.opacity,
        img: l.canvas.getContext("2d").getImageData(0, 0, l.canvas.width, l.canvas.height),
      })),
      eraseStrokes: JSON.parse(JSON.stringify((wbState.ops && wbState.ops.erase_strokes) || [])),
      maskStrokes: JSON.parse(JSON.stringify(wbState.maskStrokes || [])),
    };
  }

  function _restoreSnapshot(snap) {
    if (!snap) return;
    const hadErase = Array.isArray(wbState.ops?.erase_strokes) ? wbState.ops.erase_strokes.length : 0;
    if (wbState.ops && Array.isArray(snap.eraseStrokes)) {
      wbState.ops.erase_strokes = JSON.parse(JSON.stringify(snap.eraseStrokes));
    }
    if (Array.isArray(snap.maskStrokes)) {
      wbState.maskStrokes = JSON.parse(JSON.stringify(snap.maskStrokes));
    }
    if (snap.layers && snap.layers.length && wbState.pxCanvas) {
      _wbLayerState.layers = snap.layers.map(sl => {
        const c = document.createElement("canvas");
        c.width = sl.img.width; c.height = sl.img.height;
        c.getContext("2d").putImageData(sl.img, 0, 0);
        return { id: sl.id, name: sl.name, visible: sl.visible, opacity: sl.opacity, canvas: c };
      });
      _wbLayerState.activeIdx = Math.max(0, Math.min(_wbLayerState.layers.length - 1, snap.activeIdx));
      wbState.pxDraftDirty = true;
      wbCompositeLayers();
      _renderLayersPanel();
    } else {
      _syncUndoBadges();
    }
    if (typeof syncWbUiFromOps === "function") syncWbUiFromOps();
    const nowErase = Array.isArray(wbState.ops?.erase_strokes) ? wbState.ops.erase_strokes.length : 0;
    if (nowErase !== hadErase && typeof scheduleWorkbenchPreview === "function") {
      scheduleWorkbenchPreview();
    } else if (typeof drawWorkbenchCanvas === "function") {
      drawWorkbenchCanvas();
    }
  }

  function wbInitLayersFromCanvas(pxCanvas) {
    _wbLayerState.undoStack = [];
    _wbLayerState.redoStack = [];
    _wbLayerState.layers = [];
    _wbLayerState.activeIdx = 0;
    if (pxCanvas) {
      _wbLayerState.layers.push({
        id: "base",
        name: "Base Sprite",
        visible: true,
        opacity: 1.0,
        canvas: _cloneCanvasWithData(pxCanvas),
      });
    }
    _renderLayersPanel();
  }
  window.wbInitLayersFromCanvas = wbInitLayersFromCanvas;

  window.wbPushClientStrokeUndo = function() {
    if (!_wbLayerState.layers.length && wbState.pxCanvas) wbInitLayersFromCanvas(wbState.pxCanvas);
    if (!_wbLayerState.layers.length && !wbState.ops?.erase_strokes && !wbState.maskStrokes) return;
    _wbLayerState.undoStack.push(_snapshotState());
    if (_wbLayerState.undoStack.length > 40) _wbLayerState.undoStack.shift();
    _wbLayerState.redoStack = [];
    _syncUndoBadges();
  };

  window.wbClientUndo = function() {
    if (!_wbLayerState.undoStack.length) return false;
    _wbLayerState.redoStack.push(_snapshotState());
    const prev = _wbLayerState.undoStack.pop();
    _restoreSnapshot(prev);
    return true;
  };

  window.wbClientRedo = function() {
    if (!_wbLayerState.redoStack.length) return false;
    _wbLayerState.undoStack.push(_snapshotState());
    const next = _wbLayerState.redoStack.pop();
    _restoreSnapshot(next);
    return true;
  };

  window.wbGetActivePixelCtx = function() {
    if (!_wbLayerState.layers.length && wbState.pxCanvas) wbInitLayersFromCanvas(wbState.pxCanvas);
    const l = _wbLayerState.layers[_wbLayerState.activeIdx];
    return l ? l.canvas.getContext("2d") : (wbState.pxCanvas ? wbState.pxCanvas.getContext("2d") : null);
  };

  function wbCompositeLayers() {
    if (!wbState.pxCanvas || !_wbLayerState.layers.length) return;
    const ctx = wbState.pxCanvas.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, wbState.pxCanvas.width, wbState.pxCanvas.height);
    for (const l of _wbLayerState.layers) {
      if (!l.visible) continue;
      ctx.save();
      ctx.globalAlpha = Math.max(0, Math.min(1, l.opacity));
      ctx.drawImage(l.canvas, 0, 0);
      ctx.restore();
    }
    wbState.pxDraftDirty = true;
  }
  window.wbCompositeLayers = wbCompositeLayers;

  document.getElementById("wbPxUndoBtn")?.addEventListener("click", () => window.wbClientUndo());
  document.getElementById("wbPxRedoBtn")?.addEventListener("click", () => window.wbClientRedo());
  document.getElementById("wbLayersToggleBtn")?.addEventListener("click", () => {
    const p = document.getElementById("wbLayersPanel");
    if (p) p.style.display = p.style.display === "none" ? "" : "none";
  });
  document.getElementById("wbLayerAddBtn")?.addEventListener("click", () => {
    if (!wbState.pxCanvas) return;
    if (_wbLayerState.layers.length >= 5) { showToast("Maximum 5 pixel layers reached", "warn"); return; }
    window.wbPushClientStrokeUndo();
    const c = document.createElement("canvas");
    c.width = wbState.pxCanvas.width; c.height = wbState.pxCanvas.height;
    _wbLayerState.layers.push({ id: `layer_${Date.now()}`, name: `Layer ${_wbLayerState.layers.length}`, visible: true, opacity: 1.0, canvas: c });
    _wbLayerState.activeIdx = _wbLayerState.layers.length - 1;
    _renderLayersPanel();
  });
  document.getElementById("wbLayerMergeBtn")?.addEventListener("click", () => {
    const idx = _wbLayerState.activeIdx;
    if (idx <= 0 || _wbLayerState.layers.length < 2) return;
    window.wbPushClientStrokeUndo();
    const top = _wbLayerState.layers[idx];
    const below = _wbLayerState.layers[idx - 1];
    if (top.visible) {
      const bctx = below.canvas.getContext("2d");
      bctx.save();
      bctx.globalAlpha = top.opacity;
      bctx.drawImage(top.canvas, 0, 0);
      bctx.restore();
    }
    _wbLayerState.layers.splice(idx, 1);
    _wbLayerState.activeIdx = idx - 1;
    wbCompositeLayers();
    _renderLayersPanel();
    drawWorkbenchCanvas();
  });
  document.getElementById("wbLayerFlattenBtn")?.addEventListener("click", () => {
    if (_wbLayerState.layers.length <= 1 || !wbState.pxCanvas) return;
    window.wbPushClientStrokeUndo();
    wbCompositeLayers();
    _wbLayerState.layers = [{ id: "base", name: "Base Sprite", visible: true, opacity: 1.0, canvas: _cloneCanvasWithData(wbState.pxCanvas) }];
    _wbLayerState.activeIdx = 0;
    _renderLayersPanel();
    drawWorkbenchCanvas();
  });
  document.getElementById("wbLayersList")?.addEventListener("click", (e) => {
    const delBtn = e.target.closest(".wb-layer-del");
    if (delBtn && _wbLayerState.layers.length > 1) {
      e.stopPropagation();
      window.wbPushClientStrokeUndo();
      const idx = Number(delBtn.dataset.idx);
      _wbLayerState.layers.splice(idx, 1);
      _wbLayerState.activeIdx = Math.max(0, Math.min(_wbLayerState.layers.length - 1, _wbLayerState.activeIdx));
      wbCompositeLayers();
      _renderLayersPanel();
      drawWorkbenchCanvas();
      return;
    }
    if (e.target.classList.contains("wb-layer-vis") || e.target.classList.contains("wb-layer-op")) return;
    const row = e.target.closest("[data-layer-idx]");
    if (row) {
      _wbLayerState.activeIdx = Number(row.dataset.layerIdx);
      _renderLayersPanel();
    }
  });
  document.getElementById("wbLayersList")?.addEventListener("input", (e) => {
    const idx = Number(e.target.dataset.idx);
    const l = _wbLayerState.layers[idx];
    if (!l) return;
    if (e.target.classList.contains("wb-layer-vis")) l.visible = e.target.checked;
    else if (e.target.classList.contains("wb-layer-op")) l.opacity = Number(e.target.value || 100) / 100;
    wbCompositeLayers();
    drawWorkbenchCanvas();
  });
  document.getElementById("wbMatExpandBtn")?.addEventListener("click", () => {
    const card = document.getElementById("wbMaterialsCard");
    const btn = document.getElementById("wbMatExpandBtn");
    if (!card) return;
    const expanded = card.classList.toggle("wb-mat-expanded");
    if (btn) btn.textContent = expanded ? "Compact Stage" : "Expand Stage";
  });

  // -----------------------------------------------------------------------
  // 6. Environments 4-Plane Parallax Tester
  // -----------------------------------------------------------------------
  const DEFAULT_PARALLAX_PLANES = [
    { id: "sky", label: "Sky Gradient", mul: 0.10, visible: true, color: "#15233b", srcUrl: "", compId: "" },
    { id: "far", label: "Far Mountains", mul: 0.30, visible: true, color: "#1e3352", srcUrl: "", compId: "" },
    { id: "mid", label: "Mid Ruins", mul: 0.60, visible: true, color: "#284666", srcUrl: "", compId: "" },
    { id: "near", label: "Near Props", mul: 1.00, visible: true, color: "#12212e", srcUrl: "", compId: "" },
  ];
  const _envParallax = {
    playing: true,
    raf: 0,
    lastTs: 0,
    scrollX: 0,
    dragging: false,
    dragLastX: 0,
    loadedKitId: "",
    saveTimer: 0,
    planes: JSON.parse(JSON.stringify(DEFAULT_PARALLAX_PLANES)),
  };

  function _scheduleSaveParallaxPlanes() {
    const kit = typeof getSelectedWorldKit === "function" ? getSelectedWorldKit() : null;
    if (!kit) return;
    kit.parallax_planes = _envParallax.planes.map(p => ({
      id: p.id, label: p.label, mul: p.mul, visible: p.visible, srcUrl: p.srcUrl || "", compId: p.compId || "",
    }));
    if (_envParallax.saveTimer) clearTimeout(_envParallax.saveTimer);
    _envParallax.saveTimer = setTimeout(async () => {
      try {
        const r = await fetch(`/api/world_kits/${encodeURIComponent(kit.id)}/parallax`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ parallaxPlanes: kit.parallax_planes }),
        });
        if (r.ok) {
          const d = await r.json();
          if (d.world_kit) {
            state.worldKits = (state.worldKits || []).map(w => w.id === d.world_kit.id ? d.world_kit : w);
          }
        }
      } catch (_) {}
    }, 280);
  }

  function _syncParallaxPlanesFromActiveKit() {
    const kit = typeof getSelectedWorldKit === "function" ? getSelectedWorldKit() : null;
    const kid = kit ? kit.id : "";
    if (kid === _envParallax.loadedKitId) return;
    _envParallax.loadedKitId = kid;
    if (kit && Array.isArray(kit.parallax_planes) && kit.parallax_planes.length) {
      _envParallax.planes = DEFAULT_PARALLAX_PLANES.map((def, i) => {
        const saved = kit.parallax_planes[i] || kit.parallax_planes.find(sp => sp.id === def.id);
        return saved ? { ...def, ...saved } : { ...def };
      });
    } else {
      _envParallax.planes = JSON.parse(JSON.stringify(DEFAULT_PARALLAX_PLANES));
      if (kit) {
        const comps = kit.components || [];
        const bd = comps.find(c => c.id === "backdrop_parallax" && c.preview_url);
        const propC = comps.find(c => c.kind === "prop" && c.preview_url);
        if (bd) {
          _envParallax.planes[0].srcUrl = bd.preview_url;
          _envParallax.planes[0].compId = bd.id;
        }
        if (propC) {
          _envParallax.planes[3].srcUrl = propC.preview_url;
          _envParallax.planes[3].compId = propC.id;
        }
      }
    }
    _envParallax.planes.forEach(p => { if (p.srcUrl) _loadStageImg(p.srcUrl, drawEnvParallaxFrame); });
  }

  function _renderEnvPlanesControls() {
    const list = document.getElementById("envParLayersList");
    if (!list) return;
    _syncParallaxPlanesFromActiveKit();
    const activeKit = typeof getSelectedWorldKit === "function" ? getSelectedWorldKit() : null;
    const kitsOrdered = activeKit
      ? [activeKit, ...(state.worldKits || []).filter(w => w.id !== activeKit.id)]
      : (state.worldKits || []);
    const wkSources = [];
    for (const wk of kitsOrdered) {
      for (const c of (wk.components || [])) {
        if (!c || !c.preview_url || (c.status && c.status !== "ready")) continue;
        if (c.kind === "atlas") continue;
        wkSources.push({ url: c.preview_url, label: `${wk.name}: ${c.name || c.id}`, compId: c.id });
      }
    }
    const stills = state.assets.filter(a => a.kind === "still" && a.status === "ready");
    const optsSig = `${_envParallax.loadedKitId}|${wkSources.map(w => w.url).join(",")}|${stills.map(a => a.preview_url).join(",")}`;
    const srcSelectHtml = [
      `<option value="" data-comp-id="">Procedural Depth Layer</option>`,
      wkSources.length ? `<optgroup label="World Kits & Backdrops">${wkSources.map(w => `<option value="${esc(w.url)}" data-comp-id="${esc(w.compId)}">${esc(w.label)}</option>`).join("")}</optgroup>` : "",
      stills.length ? `<optgroup label="Project Sprites & Stills">${stills.map(a => `<option value="${esc(a.preview_url)}" data-comp-id="">${esc(a.name)}</option>`).join("")}</optgroup>` : "",
    ].join("");
    if (list.dataset.optsSig !== optsSig || !list.children.length) {
      list.dataset.optsSig = optsSig;
      list.innerHTML = _envParallax.planes.map((p, i) => `
        <div class="parallax-layer-row">
          <input type="checkbox" data-pvis="${i}" ${p.visible ? "checked" : ""}>
          <strong>${esc(p.label)}</strong>
          <input type="range" data-pmul="${i}" min="0" max="150" value="${Math.round(p.mul * 100)}" title="Speed multiplier">
          <span style="color:var(--dim);font-size:11px" data-plab="${i}">${p.mul.toFixed(2)}× scroll</span>
          <select class="input" data-psrc="${i}" style="font-size:11px;padding:3px 6px">${srcSelectHtml}</select>
        </div>
      `).join("");
    }
    _envParallax.planes.forEach((p, i) => {
      const sel = list.querySelector(`[data-psrc="${i}"]`);
      if (sel) sel.value = p.srcUrl || "";
    });
  }

  function _drawProceduralPlane(ctx, idx, W, H, offsetX) {
    const period = 320;
    const shift = ((offsetX % period) + period) % period;
    ctx.save();
    if (idx === 0) {
      const grad = ctx.createLinearGradient(0, 0, 0, H);
      grad.addColorStop(0, "#0b1426");
      grad.addColorStop(0.65, "#193052");
      grad.addColorStop(1, "#264463");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "rgba(253, 230, 138, 0.8)";
      ctx.beginPath(); ctx.arc(W - 95 - shift * 0.15, 58, 22, 0, Math.PI * 2); ctx.fill();
    } else if (idx === 1) {
      ctx.fillStyle = "#192d4a";
      ctx.beginPath(); ctx.moveTo(0, H);
      for (let x = -period; x <= W + period; x += 80) {
        const px = x - shift;
        const py = H * 0.52 - Math.abs(Math.sin((x + 40) * 0.015)) * 68;
        ctx.lineTo(px, py);
      }
      ctx.lineTo(W, H); ctx.closePath(); ctx.fill();
    } else if (idx === 2) {
      ctx.fillStyle = "#223b59";
      for (let x = -period; x <= W + period; x += 160) {
        const px = x - shift;
        ctx.fillRect(px + 20, H * 0.56, 22, H * 0.44);
        ctx.fillRect(px + 68, H * 0.62, 18, H * 0.38);
        ctx.fillRect(px + 14, H * 0.54, 78, 10);
      }
    } else if (idx === 3) {
      ctx.fillStyle = "#0e1929";
      ctx.fillRect(0, H * 0.84, W, H * 0.16);
      ctx.fillStyle = "#2EC4B6";
      for (let x = -period; x <= W + period; x += 160) {
        const px = x - shift;
        ctx.fillRect(px + 40, H * 0.78, 10, 18);
        ctx.beginPath(); ctx.arc(px + 45, H * 0.76, 8, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.restore();
  }

  function drawEnvParallaxFrame() {
    const cv = document.getElementById("envParallaxCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0a101b";
    ctx.fillRect(0, 0, W, H);

    _envParallax.planes.forEach((p, idx) => {
      if (!p.visible) return;
      const ox = _envParallax.scrollX * p.mul;
      if (p.srcUrl && _varImgCache.get(p.srcUrl)?.complete) {
        const im = _varImgCache.get(p.srcUrl);
        const sc = H / Math.max(1, im.naturalHeight);
        const tileW = Math.max(64, im.naturalWidth * sc);
        const shift = ((ox % tileW) + tileW) % tileW;
        for (let x = -shift; x < W; x += tileW) {
          ctx.drawImage(im, x, 0, tileW, H);
        }
      } else {
        _drawProceduralPlane(ctx, idx, W, H, ox);
      }
    });
  }

  function _stopEnvParallaxLoop() {
    if (_envParallax.raf) cancelAnimationFrame(_envParallax.raf);
    _envParallax.raf = 0;
  }

  function _tickEnvParallax(ts) {
    if (!_envParallax.playing || state.activeView !== "create" || state.createMode !== "studio" || state.activeCategory !== "environments") {
      _stopEnvParallaxLoop();
      return;
    }
    const dt = Math.min(0.1, Math.max(0.001, (ts - (_envParallax.lastTs || ts)) / 1000));
    _envParallax.lastTs = ts;
    const speed = Number(document.getElementById("envParSpeedRange")?.value ?? 48);
    _envParallax.scrollX = (_envParallax.scrollX + speed * dt) % 10000;
    const scrub = document.getElementById("envParScrub");
    if (scrub) scrub.value = String(Math.round(((_envParallax.scrollX % 1000) + 1000) % 1000));
    drawEnvParallaxFrame();
    _envParallax.raf = requestAnimationFrame(_tickEnvParallax);
  }

  function _ensureEnvParallaxLoop() {
    _renderEnvPlanesControls();
    drawEnvParallaxFrame();
    if (_envParallax.playing && !_envParallax.raf) {
      _envParallax.lastTs = performance.now();
      _envParallax.raf = requestAnimationFrame(_tickEnvParallax);
    }
  }

  document.getElementById("envParPlayBtn")?.addEventListener("click", () => {
    _envParallax.playing = !_envParallax.playing;
    document.getElementById("envParPlayBtn").textContent = _envParallax.playing ? "Pause Pan" : "Play Pan";
    if (_envParallax.playing) _ensureEnvParallaxLoop();
    else _stopEnvParallaxLoop();
  });
  document.getElementById("envParSpeedRange")?.addEventListener("input", (e) => {
    const val = document.getElementById("envParSpeedVal");
    if (val) val.textContent = e.target.value;
  });
  document.getElementById("envParScrub")?.addEventListener("input", (e) => {
    _envParallax.scrollX = Number(e.target.value || 0);
    drawEnvParallaxFrame();
  });
  const _onEnvLayerChange = (e) => {
    if (e.target.dataset.pvis !== undefined) {
      _envParallax.planes[Number(e.target.dataset.pvis)].visible = e.target.checked;
      _scheduleSaveParallaxPlanes();
      drawEnvParallaxFrame();
    } else if (e.target.dataset.pmul !== undefined) {
      const idx = Number(e.target.dataset.pmul);
      const mul = Number(e.target.value || 0) / 100;
      _envParallax.planes[idx].mul = mul;
      const lab = document.querySelector(`[data-plab="${idx}"]`);
      if (lab) lab.textContent = `${mul.toFixed(2)}× scroll`;
      _scheduleSaveParallaxPlanes();
      drawEnvParallaxFrame();
    } else if (e.target.dataset.psrc !== undefined) {
      const idx = Number(e.target.dataset.psrc);
      const url = e.target.value || "";
      const opt = e.target.selectedOptions && e.target.selectedOptions[0];
      _envParallax.planes[idx].srcUrl = url;
      _envParallax.planes[idx].compId = opt?.dataset?.compId || "";
      _scheduleSaveParallaxPlanes();
      if (url) _loadStageImg(url, drawEnvParallaxFrame);
      else drawEnvParallaxFrame();
    }
  };
  document.getElementById("envParLayersList")?.addEventListener("input", _onEnvLayerChange);
  document.getElementById("envParLayersList")?.addEventListener("change", _onEnvLayerChange);
  (() => {
    const cv = document.getElementById("envParallaxCanvas");
    if (!cv) return;
    cv.addEventListener("pointerdown", (e) => { _envParallax.dragging = true; _envParallax.dragLastX = e.clientX; });
    window.addEventListener("pointermove", (e) => {
      if (!_envParallax.dragging) return;
      _envParallax.scrollX -= (e.clientX - _envParallax.dragLastX);
      _envParallax.dragLastX = e.clientX;
      drawEnvParallaxFrame();
    });
    window.addEventListener("pointerup", () => { _envParallax.dragging = false; });
  })();

  // Initialize on boot if already in studio route
  syncSlice41Stages();
})();
