// =========================================================================
// SLICE 42: SPINE-STYLE RIG DOPESHEET, PLAYABLE SCENES & CTRL+K PALETTE
// =========================================================================
(() => {
  // -----------------------------------------------------------------------
  // 1. Modular Rig 60 FPS Live Deform, Setup/Animate Mode & Dopesheet
  // -----------------------------------------------------------------------
  const DEFAULT_RIG_BONES = [
    { id: "pelvis", parent: "", x: 0.50, y: 0.60 },
    { id: "torso", parent: "pelvis", x: 0.50, y: 0.56 },
    { id: "head", parent: "torso", x: 0.50, y: 0.32 },
    { id: "back_arm", parent: "torso", x: 0.43, y: 0.40 },
    { id: "front_arm", parent: "torso", x: 0.56, y: 0.40 },
    { id: "back_leg", parent: "pelvis", x: 0.45, y: 0.62 },
    { id: "front_leg", parent: "pelvis", x: 0.55, y: 0.62 },
  ];

  const modPro = {
    mode: "setup", // "setup" | "animate"
    selectedBoneId: "torso",
    draftDirty: false,
    loadedCharId: "",
    loadedClipKey: "",
    origSnapshot: null,
    boneRot: {},
    boneScale: {},
    playing: false,
    raf: 0,
    lastTs: 0,
    curFrame: 0,
    frameCount: 16,
    easing: "ease_in_out",
    onion: true,
    keyframes: {}, // { boneId: { frameIdx: { dx, dy, rot, scale } } }
    events: {},    // { frameIdx: "footstep" | "hitbox_on" | ... }
    drag: null,
  };
  window._isModProDraftDirty = () => !!modPro.draftDirty;

  function _getActiveModClipKey() {
    return String(state.modActiveAction || "idle").trim().toLowerCase() || "idle";
  }

  function _captureModOrigSnapshot(ch) {
    if (!ch) return null;
    return {
      bone_overrides: JSON.parse(JSON.stringify(ch.bone_overrides || {})),
      pivot_overrides: JSON.parse(JSON.stringify(ch.pivot_overrides || {})),
      dopesheet_overrides: JSON.parse(JSON.stringify(ch.dopesheet_overrides || { bone_rot: {}, bone_scale: {}, clips: {} })),
    };
  }

  function _loadClipFromDopesheet(ch, clipKey) {
    const ds = (ch && ch.dopesheet_overrides) || {};
    modPro.boneRot = JSON.parse(JSON.stringify(ds.bone_rot || {}));
    modPro.boneScale = JSON.parse(JSON.stringify(ds.bone_scale || {}));
    const cdata = (ds.clips && ds.clips[clipKey]) || {};
    modPro.frameCount = Math.max(4, Number(cdata.frameCount || 16));
    modPro.easing = String(cdata.easing || "ease_in_out");
    const easeSel = document.getElementById("modDsEaseSel");
    if (easeSel) easeSel.value = modPro.easing;
    modPro.keyframes = JSON.parse(JSON.stringify(cdata.keyframes || {}));
    modPro.events = JSON.parse(JSON.stringify(cdata.events || {}));
    modPro.curFrame = 0;
  }

  function _syncModProFromChar(ch, force = false) {
    const cid = ch ? String(ch.id || "") : "";
    const clipKey = _getActiveModClipKey();
    if (!cid) {
      modPro.loadedCharId = "";
      modPro.loadedClipKey = "";
      modPro.origSnapshot = null;
      modPro.boneRot = {};
      modPro.boneScale = {};
      modPro.keyframes = {};
      modPro.events = {};
      modPro.draftDirty = false;
      return;
    }
    if (force || cid !== modPro.loadedCharId) {
      modPro.loadedCharId = cid;
      modPro.loadedClipKey = clipKey;
      modPro.origSnapshot = _captureModOrigSnapshot(ch);
      _loadClipFromDopesheet(ch, clipKey);
      modPro.draftDirty = false;
    } else if (clipKey !== modPro.loadedClipKey) {
      modPro.loadedClipKey = clipKey;
      _loadClipFromDopesheet(ch, clipKey);
    }
  }

  function _getActiveBones(ch) {
    if (ch && typeof _getModRigDef === "function") {
      const rig = _getModRigDef(ch.rig_id);
      if (rig && Array.isArray(rig.bones) && rig.bones.length) return rig.bones;
    }
    return DEFAULT_RIG_BONES;
  }

  function _easeT(t, mode) {
    if (mode === "step") return 0;
    if (mode === "ease_in_out") return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    return t;
  }

  function _sampleBonePoseAtFrame(boneId, frameFloat) {
    const track = modPro.keyframes[boneId];
    if (!track) return { dx: 0, dy: 0, rot: modPro.boneRot[boneId] || 0, scale: modPro.boneScale[boneId] || 1 };
    const frames = Object.keys(track).map(Number).filter(n => !Number.isNaN(n)).sort((a, b) => a - b);
    if (!frames.length) return { dx: 0, dy: 0, rot: modPro.boneRot[boneId] || 0, scale: modPro.boneScale[boneId] || 1 };
    if (frames.length === 1 || frameFloat <= frames[0]) return { ...track[frames[0]] };
    if (frameFloat >= frames[frames.length - 1]) return { ...track[frames[frames.length - 1]] };
    let a = frames[0], b = frames[frames.length - 1];
    for (let i = 0; i < frames.length - 1; i++) {
      if (frameFloat >= frames[i] && frameFloat <= frames[i + 1]) { a = frames[i]; b = frames[i + 1]; break; }
    }
    const rawT = (frameFloat - a) / Math.max(0.0001, b - a);
    const t = _easeT(rawT, modPro.easing);
    const ka = track[a], kb = track[b];
    return {
      dx: ka.dx + (kb.dx - ka.dx) * t,
      dy: ka.dy + (kb.dy - ka.dy) * t,
      rot: ka.rot + (kb.rot - ka.rot) * t,
      scale: ka.scale + (kb.scale - ka.scale) * t,
    };
  }

  function _computeDeformedBones(ch, frameFloat, flipW) {
    const defs = _getActiveBones(ch);
    const ovr = (ch && ch.bone_overrides) || {};
    const out = defs.map(b => {
      const bx = Array.isArray(ovr[b.id]) ? Number(ovr[b.id][0]) : Number(b.x);
      const by = Array.isArray(ovr[b.id]) ? Number(ovr[b.id][1]) : Number(b.y);
      const p = modPro.mode === "animate"
        ? _sampleBonePoseAtFrame(b.id, frameFloat)
        : { dx: 0, dy: 0, rot: modPro.boneRot[b.id] || 0, scale: modPro.boneScale[b.id] || 1 };
      let nx = bx + p.dx;
      const ny = by + p.dy;
      if (flipW) nx = 1.0 - nx;
      return { id: b.id, parent: b.parent || "", nx, ny, baseX: bx, baseY: by, rot: p.rot, scale: p.scale };
    });
    return out;
  }

  function _drawLimbOverlay(ctx, ch, cw, chH, frameFloat, alpha, tintMode) {
    const flipW = ["w", "nw", "sw"].includes(String(state.modActiveDir || "e").toLowerCase());
    const pts = _computeDeformedBones(ch, frameFloat, flipW);
    const map = Object.fromEntries(pts.map(p => [p.id, p]));
    ctx.save();
    ctx.globalAlpha = alpha;
    for (const p of pts) {
      if (p.parent && map[p.parent]) {
        const par = map[p.parent];
        ctx.strokeStyle = tintMode ? "rgba(56,189,248,0.45)" : "rgba(56,189,248,0.88)";
        ctx.lineWidth = tintMode ? 4 : 6 * (p.scale || 1);
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(par.nx * cw, par.ny * chH);
        ctx.lineTo(p.nx * cw, p.ny * chH);
        ctx.stroke();
      }
    }
    if (!tintMode) {
      for (const p of pts) {
        const x = p.nx * cw, y = p.ny * chH;
        const isSel = p.id === modPro.selectedBoneId;
        if (isSel) {
          ctx.strokeStyle = "#22C55E";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(x, y, 13 * (p.scale || 1), -Math.PI * 0.65, -Math.PI * 0.65 + ((p.rot || 0) * Math.PI) / 180 + Math.PI * 0.5);
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(x, y, isSel ? 6 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? "#22C55E" : "#FACC15";
        ctx.fill();
        ctx.strokeStyle = "#090D16";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  function renderModProControls() {
    const ch = typeof getSelectedModChar === "function" ? getSelectedModChar() : null;
    const bones = _getActiveBones(ch);
    const outliner = document.getElementById("modBoneOutliner");
    if (outliner) {
      outliner.innerHTML = bones.map(b =>
        `<button type="button" class="mod-outliner-row${b.id === modPro.selectedBoneId ? " active" : ""}" data-mbone="${esc(b.id)}">
          <span>${esc(b.id)}</span>
          ${b.parent ? `<span style="color:var(--dim);font-size:10px">→ ${esc(b.parent)}</span>` : ""}
        </button>`
      ).join("");
    }
    const selLab = document.getElementById("modSelBoneLabel");
    if (selLab) selLab.textContent = `Bone: ${modPro.selectedBoneId}${modPro.draftDirty ? " *" : ""}`;
    const rotEl = document.getElementById("modBoneRotRange");
    const scEl = document.getElementById("modBoneScaleRange");
    if (rotEl) rotEl.value = String(Math.round(modPro.boneRot[modPro.selectedBoneId] || 0));
    if (scEl) scEl.value = String(Math.round((modPro.boneScale[modPro.selectedBoneId] || 1) * 100));

    const dsGrid = document.getElementById("modDsGrid");
    if (dsGrid) {
      const fIdx = Math.round(modPro.curFrame);
      const header = `<div class="mod-ds-row" style="background:#11192a">
        <div class="mod-ds-label">Track</div>
        ${Array.from({ length: modPro.frameCount }, (_, i) => {
          const ev = modPro.events[i];
          return `<div class="mod-ds-cell${i === fIdx ? " cur" : ""}" data-dsframe="${i}" title="Frame ${i + 1}${ev ? ` (${esc(ev)})` : ""}" style="font-size:10px;color:${i === fIdx ? "#38BDF8" : "#64748B"}">${ev ? `<span class="mod-ds-ev">${esc(ev.slice(0, 3))}</span>` : i + 1}</div>`;
        }).join("")}
      </div>`;
      const rows = bones.map(b => {
        const track = modPro.keyframes[b.id] || {};
        return `<div class="mod-ds-row">
          <div class="mod-ds-label">${esc(b.id)}</div>
          ${Array.from({ length: modPro.frameCount }, (_, i) =>
            `<div class="mod-ds-cell${i === fIdx ? " cur" : ""}" data-dsbone="${esc(b.id)}" data-dsframe="${i}" title="${esc(b.id)} @ F${i + 1}">
              ${track[i] ? `<span class="mod-ds-kf"></span>` : ""}
            </div>`
          ).join("")}
        </div>`;
      }).join("");
      dsGrid.innerHTML = header + rows;
    }
  }

  function _drawModLiveDeformPreview(ctx, ch, cw, chH, frameFloat, flipW) {
    if (typeof modStageState === "undefined" || !modStageState.sheetImg || !modStageState.sheetImg.complete || !modStageState.sheetImg.naturalWidth) return;
    const p = modPro.mode === "animate"
      ? _sampleBonePoseAtFrame(modPro.selectedBoneId, frameFloat)
      : {
          dx: 0,
          dy: 0,
          rot: modPro.boneRot[modPro.selectedBoneId] || 0,
          scale: modPro.boneScale[modPro.selectedBoneId] || 1,
        };
    const pts = _computeDeformedBones(ch, frameFloat, flipW);
    const sel = pts.find(b => b.id === modPro.selectedBoneId) || pts[0];
    if (!sel) return;
    const fIdx = Math.max(0, Math.min(Math.max(1, modStageState.frameCount) - 1, Math.round(frameFloat) % Math.max(1, modStageState.frameCount)));
    const cols = Math.max(1, modStageState.cols);
    const sx = (fIdx % cols) * modStageState.cellW;
    const sy = Math.floor(fIdx / cols) * modStageState.cellH;
    const pivX = sel.baseX * cw;
    const pivY = sel.baseY * chH;
    const dxPx = (flipW ? -p.dx : p.dx) * cw;
    const dyPx = p.dy * chH;
    ctx.clearRect(0, 0, cw, chH);
    ctx.save();
    ctx.translate(pivX + dxPx, pivY + dyPx);
    ctx.rotate(((flipW ? -p.rot : p.rot) * Math.PI) / 180);
    ctx.scale(p.scale || 1, p.scale || 1);
    ctx.translate(-pivX, -pivY);
    ctx.drawImage(modStageState.sheetImg, sx, sy, modStageState.cellW, modStageState.cellH, 0, 0, cw, chH);
    ctx.restore();
  }

  if (typeof drawModStageCanvas === "function") {
    const _origDrawMod = drawModStageCanvas;
    drawModStageCanvas = function() {
      _origDrawMod();
      const canvas = document.getElementById("modStageCanvas");
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const ch = typeof getSelectedModChar === "function" ? getSelectedModChar() : null;
      const flipW = ["w", "nw", "sw"].includes(String(state.modActiveDir || "e").toLowerCase());
      if (ch && (modPro.draftDirty || modPro.mode === "animate")) {
        _drawModLiveDeformPreview(ctx, ch, canvas.width, canvas.height, modPro.curFrame, flipW);
      }
      const showGizmo = (typeof modStageState !== "undefined" && modStageState.editMode) || modPro.draftDirty || modPro.mode === "animate" || document.getElementById("modShowSkelChk")?.checked;
      if (!ch || !showGizmo) return;
      if (modPro.mode === "animate" && modPro.onion) {
        const prevF = (Math.floor(modPro.curFrame) - 1 + modPro.frameCount) % modPro.frameCount;
        _drawLimbOverlay(ctx, ch, canvas.width, canvas.height, prevF, 0.28, true);
      }
      _drawLimbOverlay(ctx, ch, canvas.width, canvas.height, modPro.curFrame, 1.0, false);
      if (typeof _computeModPivotPoints === "function") {
        ctx.save();
        for (const pv of _computeModPivotPoints(ch)) {
          const px = pv.nx * canvas.width, py = pv.ny * canvas.height;
          ctx.fillStyle = "#22d3ee";
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 1.5;
          ctx.fillRect(px - 4.5, py - 4.5, 9, 9);
          ctx.strokeRect(px - 4.5, py - 4.5, 9, 9);
        }
        ctx.restore();
      }
    };
  }
  if (typeof renderModCharEditor === "function") {
    const _origRenderModEd = renderModCharEditor;
    renderModCharEditor = function() {
      const ch = typeof getSelectedModChar === "function" ? getSelectedModChar() : null;
      _syncModProFromChar(ch, false);
      _origRenderModEd();
      renderModProControls();
    };
  }

  (() => {
    const cv = document.getElementById("modStageCanvas");
    if (!cv) return;
    cv.addEventListener("pointerdown", (ev) => {
      const ch = typeof getSelectedModChar === "function" ? getSelectedModChar() : null;
      if (!ch) return;
      _syncModProFromChar(ch, false);
      const rect = cv.getBoundingClientRect();
      const nx = Math.max(0.02, Math.min(0.98, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const ny = Math.max(0.02, Math.min(0.98, (ev.clientY - rect.top) / Math.max(1, rect.height)));
      const flipW = ["w", "nw", "sw"].includes(String(state.modActiveDir || "e").toLowerCase());
      let best = null, bestD = 0.08;
      if (modPro.mode === "setup" && typeof _computeModPivotPoints === "function") {
        for (const pv of _computeModPivotPoints(ch)) {
          const d = Math.hypot(pv.nx - nx, pv.ny - ny);
          if (d < bestD) { bestD = d; best = { kind: "pivot", id: pv.slot, baseBx: pv.baseBx, baseBy: pv.baseBy }; }
        }
      }
      const pts = _computeDeformedBones(ch, modPro.curFrame, flipW);
      for (const p of pts) {
        const d = Math.hypot(p.nx - nx, p.ny - ny);
        if (d < bestD) { bestD = d; best = { kind: "bone", id: p.id, boneId: p.id, baseX: p.baseX, baseY: p.baseY }; }
      }
      if (!best) return;
      ev.stopImmediatePropagation();
      if (best.kind === "bone") modPro.selectedBoneId = best.boneId;
      modPro.drag = best;
      cv.setPointerCapture(ev.pointerId);
      renderModProControls();
      drawModStageCanvas();
    }, true);

    cv.addEventListener("pointermove", (ev) => {
      if (!modPro.drag) return;
      ev.stopImmediatePropagation();
      const ch = typeof getSelectedModChar === "function" ? getSelectedModChar() : null;
      if (!ch) return;
      const rect = cv.getBoundingClientRect();
      const nx = Math.max(0.02, Math.min(0.98, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const ny = Math.max(0.02, Math.min(0.98, (ev.clientY - rect.top) / Math.max(1, rect.height)));
      const flipW = ["w", "nw", "sw"].includes(String(state.modActiveDir || "e").toLowerCase());
      const rawX = flipW ? (1.0 - nx) : nx;
      if (modPro.drag.kind === "pivot") {
        const ox = Number((rawX - modPro.drag.baseBx).toFixed(4));
        const oy = Number((ny - modPro.drag.baseBy).toFixed(4));
        const prev = (ch.pivot_overrides || {})[modPro.drag.id] || {};
        ch.pivot_overrides = { ...(ch.pivot_overrides || {}), [modPro.drag.id]: { ...prev, offset_x: ox, offset_y: oy } };
        modPro.draftDirty = true;
      } else if (modPro.mode === "animate") {
        const fi = Math.round(modPro.curFrame);
        if (!modPro.keyframes[modPro.drag.boneId]) modPro.keyframes[modPro.drag.boneId] = {};
        modPro.keyframes[modPro.drag.boneId][fi] = {
          dx: Number((rawX - modPro.drag.baseX).toFixed(4)),
          dy: Number((ny - modPro.drag.baseY).toFixed(4)),
          rot: modPro.boneRot[modPro.drag.boneId] || 0,
          scale: modPro.boneScale[modPro.drag.boneId] || 1,
        };
        modPro.draftDirty = true;
      } else {
        ch.bone_overrides = { ...(ch.bone_overrides || {}), [modPro.drag.boneId]: [Number(rawX.toFixed(4)), Number(ny.toFixed(4))] };
        modPro.draftDirty = true;
      }
      renderModProControls();
      drawModStageCanvas();
    }, true);

    const endDrag = (ev) => {
      if (!modPro.drag) return;
      ev.stopImmediatePropagation();
      modPro.drag = null;
      try { cv.releasePointerCapture(ev.pointerId); } catch {}
    };
    cv.addEventListener("pointerup", endDrag, true);
    cv.addEventListener("pointercancel", endDrag, true);
  })();

  function _stopModProLoop() {
    modPro.playing = false;
    if (modPro.raf) cancelAnimationFrame(modPro.raf);
    modPro.raf = 0;
    const btn = document.getElementById("modDsPlayBtn");
    if (btn) btn.textContent = "Play Animate";
  }

  function _tickModProLoop(ts) {
    if (!modPro.playing || state.activeView !== "create" || state.createMode !== "studio" || state.activeCategory !== "characters" || state.charSubMode !== "mod") {
      _stopModProLoop();
      return;
    }
    const dt = Math.min(0.08, Math.max(0.001, (ts - (modPro.lastTs || ts)) / 1000));
    modPro.lastTs = ts;
    modPro.curFrame = (modPro.curFrame + dt * 12) % modPro.frameCount;
    const badge = document.getElementById("modFrameBadge");
    if (badge) badge.textContent = `F ${Math.floor(modPro.curFrame) + 1}/${modPro.frameCount}`;
    drawModStageCanvas();
    modPro.raf = requestAnimationFrame(_tickModProLoop);
  }

  document.getElementById("modModeSeg")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-modmode]");
    if (!btn) return;
    modPro.mode = btn.dataset.modmode;
    document.querySelectorAll("#modModeSeg button").forEach(b => b.classList.toggle("active", b === btn));
    if (modPro.mode === "setup") _stopModProLoop();
    drawModStageCanvas();
    renderModProControls();
  });
  document.getElementById("modBoneOutliner")?.addEventListener("click", (e) => {
    const row = e.target.closest("[data-mbone]");
    if (!row) return;
    modPro.selectedBoneId = row.dataset.mbone;
    renderModProControls();
    drawModStageCanvas();
  });
  document.getElementById("modBoneRotRange")?.addEventListener("input", (e) => {
    modPro.boneRot[modPro.selectedBoneId] = Number(e.target.value || 0);
    modPro.draftDirty = true;
    drawModStageCanvas();
    renderModProControls();
  });
  document.getElementById("modBoneScaleRange")?.addEventListener("input", (e) => {
    modPro.boneScale[modPro.selectedBoneId] = Number(e.target.value || 100) / 100;
    modPro.draftDirty = true;
    drawModStageCanvas();
    renderModProControls();
  });
  document.getElementById("modCommitRigBtn")?.addEventListener("click", async () => {
    const ch = typeof getSelectedModChar === "function" ? getSelectedModChar() : null;
    if (!ch) { showToast("Select a modular character first", "err"); return; }
    const clipKey = _getActiveModClipKey();
    const r = await fetch(`/api/modular_characters/${encodeURIComponent(ch.id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        boneOverrides: ch.bone_overrides || {},
        pivotOverrides: ch.pivot_overrides || {},
        dopesheetOverrides: {
          bone_rot: modPro.boneRot,
          bone_scale: modPro.boneScale,
          clips: {
            [clipKey]: {
              frameCount: modPro.frameCount,
              easing: modPro.easing,
              keyframes: modPro.keyframes,
              events: modPro.events,
            },
          },
        },
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    if (d.modular_character && Array.isArray(state.modularCharacters)) {
      state.modularCharacters = state.modularCharacters.map(c => c.id === d.modular_character.id ? d.modular_character : c);
    }
    modPro.draftDirty = false;
    _syncModProFromChar(d.modular_character || ch, true);
    renderModProControls();
    const renderBtn = document.getElementById("modRenderBtn");
    if (renderBtn && typeof renderBtn.onclick === "function") {
      await renderBtn.onclick();
    } else {
      drawModStageCanvas();
    }
    showToast("Committed rig & dopesheet overrides", "ok");
  });
  document.getElementById("modDiscardRigBtn")?.addEventListener("click", () => {
    const ch = typeof getSelectedModChar === "function" ? getSelectedModChar() : null;
    if (ch && modPro.origSnapshot) {
      ch.bone_overrides = JSON.parse(JSON.stringify(modPro.origSnapshot.bone_overrides || {}));
      ch.pivot_overrides = JSON.parse(JSON.stringify(modPro.origSnapshot.pivot_overrides || {}));
      ch.dopesheet_overrides = JSON.parse(JSON.stringify(modPro.origSnapshot.dopesheet_overrides || { bone_rot: {}, bone_scale: {}, clips: {} }));
    }
    modPro.draftDirty = false;
    _syncModProFromChar(ch, true);
    drawModStageCanvas();
    renderModProControls();
    showToast("Discarded client rig draft", "ok");
  });
  document.getElementById("modDsPlayBtn")?.addEventListener("click", () => {
    if (modPro.playing) { _stopModProLoop(); return; }
    modPro.mode = "animate";
    document.querySelectorAll("#modModeSeg button").forEach(b => b.classList.toggle("active", b.dataset.modmode === "animate"));
    modPro.playing = true;
    modPro.lastTs = performance.now();
    document.getElementById("modDsPlayBtn").textContent = "Pause Animate";
    modPro.raf = requestAnimationFrame(_tickModProLoop);
  });
  document.getElementById("modDsAddKfBtn")?.addEventListener("click", () => {
    const fi = Math.round(modPro.curFrame);
    const bid = modPro.selectedBoneId;
    if (!modPro.keyframes[bid]) modPro.keyframes[bid] = {};
    modPro.keyframes[bid][fi] = { dx: 0, dy: 0, rot: modPro.boneRot[bid] || 0, scale: modPro.boneScale[bid] || 1 };
    modPro.draftDirty = true;
    renderModProControls();
  });
  document.getElementById("modDsDelKfBtn")?.addEventListener("click", () => {
    const fi = Math.round(modPro.curFrame);
    const bid = modPro.selectedBoneId;
    if (modPro.keyframes[bid]) delete modPro.keyframes[bid][fi];
    modPro.draftDirty = true;
    renderModProControls();
  });
  document.getElementById("modDsEaseSel")?.addEventListener("change", (e) => { modPro.easing = e.target.value; modPro.draftDirty = true; });
  document.getElementById("modDsOnionChk")?.addEventListener("change", (e) => { modPro.onion = e.target.checked; drawModStageCanvas(); });
  document.getElementById("modDsAddEventBtn")?.addEventListener("click", () => {
    const fi = Math.round(modPro.curFrame);
    const evName = document.getElementById("modDsAddEventSel")?.value || "footstep";
    modPro.events[fi] = modPro.events[fi] === evName ? "" : evName;
    if (!modPro.events[fi]) delete modPro.events[fi];
    modPro.draftDirty = true;
    renderModProControls();
  });
  document.getElementById("modDsGrid")?.addEventListener("click", (e) => {
    const cell = e.target.closest("[data-dsframe]");
    if (!cell) return;
    _stopModProLoop();
    modPro.curFrame = Number(cell.dataset.dsframe || 0);
    if (cell.dataset.dsbone) modPro.selectedBoneId = cell.dataset.dsbone;
    renderModProControls();
    drawModStageCanvas();
  });
  document.getElementById("modDsExportJsonBtn")?.addEventListener("click", async () => {
    const txt = JSON.stringify({ frameCount: modPro.frameCount, easing: modPro.easing, keyframes: modPro.keyframes, events: modPro.events }, null, 2);
    try { await navigator.clipboard.writeText(txt); showToast("Copied dopesheet JSON to clipboard", "ok"); }
    catch (_) { showToast("Dopesheet track prepared", "ok"); }
  });

  // -----------------------------------------------------------------------
  // 2. Scenes Assembler: Layer Visibility, Zoom/Pan, Entity Palette & WASD Playtest
  // -----------------------------------------------------------------------
  const BUILTIN_ENTITIES = [
    { kind: "brush_select", label: "Paint Terrain" },
    { kind: "collider_solid", label: "+ Solid Collider" },
    { kind: "collider_platform", label: "+ 1-Way Platform" },
    { kind: "collider_hazard", label: "+ Hazard Zone" },
    { kind: "collider_erase", label: "Erase Collider" },
    { kind: "loot_chest", label: "+ Loot Chest", type: "loot_chest", solid: true, hp: 20, loot: "gold_25", trigger: "open_chest", color: "#F59E0B" },
    { kind: "enemy", label: "+ Enemy Slime", type: "enemy", solid: false, hp: 40, loot: "slime_core", trigger: "aggro", color: "#F87171" },
    { kind: "hazard", label: "+ Spike Hazard", type: "hazard", solid: false, hp: 0, loot: "", trigger: "damage_10", color: "#FB7185" },
    { kind: "portal", label: "+ Portal Exit", type: "portal", solid: false, hp: 0, loot: "", trigger: "next_level", color: "#A855F7" },
    { kind: "npc", label: "+ NPC Guide", type: "npc", solid: true, hp: 100, loot: "", trigger: "dialogue", color: "#38BDF8" },
  ];

  const scPro = {
    zoom: 1.0,
    panX: 0,
    panY: 0,
    panning: false,
    panLast: null,
    colDragStart: null,
    colDragCur: null,
    bgmAudio: null,
    layers: { backdrop: true, ground: true, wall: true, colliders: true, props: true, vfx: true, hud: true },
    activeBrushKind: "brush_select",
    selectedPropIdx: -1,
    selectedListKind: "entities", // "props" | "entities"
    playtest: false,
    playRaf: 0,
    playCollected: new Set(),
    keys: new Set(),
    hero: { x: 2, y: 2, vx: 0, vy: 0, hp: 100, maxHp: 100, loot: 0, facing: 1, flashT: 0, banner: "" },
    vfxRings: [],
  };
  window._scProState = scPro;

  const _COLLIDER_COLORS = {
    solid: { stroke: "rgba(239, 68, 68, 0.92)", fill: "rgba(239, 68, 68, 0.18)" },
    platform: { stroke: "rgba(245, 158, 11, 0.95)", fill: "rgba(245, 158, 11, 0.16)" },
    hazard: { stroke: "rgba(251, 113, 133, 0.95)", fill: "rgba(251, 113, 133, 0.22)" },
  };

  function _drawCollisionRect(ctx, geom, rx, ry, rw, rh, kind, labelText = "") {
    const pal = _COLLIDER_COLORS[kind] || _COLLIDER_COLORS.solid;
    ctx.save();
    ctx.fillStyle = pal.fill;
    ctx.strokeStyle = pal.stroke;
    ctx.lineWidth = 2;
    if (kind === "platform") ctx.setLineDash([5, 3]);
    if (geom.isometric) {
      const isoPt = (u, v) => [
        geom.ox + (u - v) * (geom.cw * 0.5),
        geom.oy - geom.ch * 0.5 + (u + v) * (geom.ch * 0.5),
      ];
      const [p0, p1, p2, p3] = [
        isoPt(rx, ry),
        isoPt(rx + rw, ry),
        isoPt(rx + rw, ry + rh),
        isoPt(rx, ry + rh),
      ];
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.lineTo(p3[0], p3[1]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      if (labelText) {
        ctx.setLineDash([]);
        ctx.fillStyle = pal.stroke;
        ctx.font = "bold 10px sans-serif";
        ctx.fillText(labelText, (p0[0] + p2[0]) * 0.5 - 16, (p0[1] + p2[1]) * 0.5 + 3);
      }
      ctx.restore();
      return;
    }
    const px = geom.ox + rx * geom.cw;
    const py = geom.oy + ry * geom.ch;
    const pw = rw * geom.cw;
    const ph = rh * geom.ch;
    ctx.fillRect(px, py, pw, ph);
    ctx.strokeRect(px, py, pw, ph);
    if (labelText) {
      ctx.setLineDash([]);
      ctx.fillStyle = pal.stroke;
      ctx.font = "bold 10px sans-serif";
      ctx.fillText(labelText, px + 4, py + 11);
    }
    ctx.restore();
  }

  function renderScEntityPalette() {
    const pal = document.getElementById("scEntityPalette");
    if (!pal) return;
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    const wkId = (sc && sc.world_kit_id) || state.selectedWorldKitId || "";
    const world = (state.worldKits || []).find(w => w.id === wkId);
    const wkProps = (world && Array.isArray(world.components) ? world.components : [])
      .filter(c => c.kind === "prop" && c.status === "ready")
      .map(c => ({ kind: `world_prop:${c.id}`, label: `+ ${c.name || c.id}` }));
    const chips = [
      BUILTIN_ENTITIES[0],
      ...wkProps,
      ...BUILTIN_ENTITIES.slice(1),
    ];
    pal.innerHTML = chips.map(ent =>
      `<button type="button" class="sc-entity-chip${scPro.activeBrushKind === ent.kind ? " active" : ""}" data-scent="${esc(ent.kind)}">${esc(ent.label)}</button>`
    ).join("");
    _syncScEntityInspector();
  }

  function _getSelectedScObject(sc) {
    if (!sc || scPro.selectedPropIdx < 0) return null;
    const arr = scPro.selectedListKind === "props" ? (sc.props || []) : (sc.entities || []);
    return arr[scPro.selectedPropIdx] || null;
  }

  function _syncScEntityInspector() {
    const box = document.getElementById("scEntityInspector");
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    if (!box) return;
    const p = _getSelectedScObject(sc);
    if (!p) { box.style.display = "none"; return; }
    box.style.display = "";
    document.getElementById("scEntName").value = p.name || p.id || "entity";
    document.getElementById("scEntType").value = p.entity_type || (scPro.selectedListKind === "props" ? "prop" : "loot_chest");
    document.getElementById("scEntHp").value = p.hp ?? 20;
    document.getElementById("scEntLoot").value = p.loot || "";
    document.getElementById("scEntTrigger").value = p.trigger_event || "";
    document.getElementById("scEntSolid").checked = p.solid !== false;
  }

  function _tileRectForScene(sc, W, H) {
    const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
    if (sc.perspective === "isometric") {
      const tw = Math.min(48, Math.max(18, Math.floor((W * 0.85) / Math.max(1, (cols + rows) * 0.5))));
      const th = Math.round(tw * 0.5);
      const ox = W * 0.5, oy = Math.max(36, Math.floor((H - (cols + rows) * th * 0.5) * 0.45));
      return { rows, cols, cw: tw, ch: th, ox, oy, isometric: true };
    }
    const cw = Math.max(4, Math.floor(W / cols)), ch = Math.max(4, Math.floor(H / rows));
    const ox = Math.floor((W - cw * cols) * 0.5), oy = Math.floor((H - ch * rows) * 0.5);
    return { rows, cols, cw, ch, ox, oy, isometric: false };
  }

  function _cellCenterForScene(geom, c, r) {
    if (geom.isometric) {
      return {
        cx: geom.ox + (c - r) * (geom.cw * 0.5),
        cy: geom.oy + (c + r) * (geom.ch * 0.5),
      };
    }
    return {
      cx: geom.ox + (c + 0.5) * geom.cw,
      cy: geom.oy + (r + 0.5) * geom.ch,
    };
  }

  function _pixelToCellForScene(sc, px, py, W, H) {
    const geom = _tileRectForScene(sc, W, H);
    if (geom.isometric) {
      const dx = (px - geom.ox) / Math.max(1, geom.cw * 0.5);
      const dy = (py - geom.oy) / Math.max(1, geom.ch * 0.5);
      return [Math.floor((dx + dy) * 0.5 + 0.5), Math.floor((dy - dx) * 0.5 + 0.5)];
    }
    return [Math.floor((px - geom.ox) / geom.cw), Math.floor((py - geom.oy) / geom.ch)];
  }

  function _drawPlaytestOverlay(ctx, sc, W, H) {
    const geom = _tileRectForScene(sc, W, H);
    const { cw, ch } = geom;
    ctx.save();
    // Draw hero entity
    const hPos = _cellCenterForScene(geom, scPro.hero.x - 0.5, scPro.hero.y - 0.5);
    const hx = hPos.cx, hy = hPos.cy;
    const hr = Math.max(8, Math.min(cw, ch) * 0.36);
    ctx.fillStyle = scPro.hero.flashT > 0 ? "#FCA5A5" : "#38BDF8";
    ctx.beginPath(); ctx.arc(hx, hy, hr, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 2; ctx.stroke();
    // Facing indicator
    ctx.fillStyle = "#FDE68A";
    ctx.beginPath(); ctx.arc(hx + scPro.hero.facing * hr * 0.65, hy, 3.5, 0, Math.PI * 2); ctx.fill();

    // Active VFX burst rings
    for (const r of scPro.vfxRings) {
      const rp = _cellCenterForScene(geom, r.x - 0.5, r.y - 0.5);
      ctx.strokeStyle = `rgba(56, 189, 248, ${Math.max(0, r.life)})`;
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(rp.cx, rp.cy, (1 - r.life) * cw * 1.4, 0, Math.PI * 2); ctx.stroke();
    }

    if (scPro.layers.hud) {
      ctx.fillStyle = "rgba(9, 13, 22, 0.85)";
      ctx.fillRect(10, 10, 290, 34);
      ctx.strokeStyle = "#38BDF8"; ctx.lineWidth = 1;
      ctx.strokeRect(10, 10, 290, 34);
      ctx.fillStyle = "#22C55E";
      ctx.fillRect(18, 20, Math.max(0, (scPro.hero.hp / scPro.hero.maxHp) * 90), 12);
      ctx.fillStyle = "#E2E8F0"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "left";
      ctx.fillText(`HP ${scPro.hero.hp}  |  Loot: ${scPro.hero.loot}  |  WASD + E  |  ESC exit`, 116, 30);
      if (scPro.hero.banner) {
        ctx.fillStyle = "rgba(16, 185, 129, 0.9)";
        ctx.fillRect(10, H - 36, 260, 26);
        ctx.fillStyle = "#04120B";
        ctx.fillText(scPro.hero.banner, 18, H - 19);
      }
    }
    ctx.restore();
  }

  if (typeof renderSceneCanvas === "function") {
    const _origRenderScene = renderSceneCanvas;
    renderSceneCanvas = function(sc) {
      const cv = document.getElementById("scPreviewCanvas");
      if (!cv) return _origRenderScene(sc);
      const ctx = cv.getContext("2d");
      ctx.save();
      ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.fillStyle = "#0e1520";
      ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.setTransform(scPro.zoom, 0, 0, scPro.zoom, scPro.panX, scPro.panY);
      _origRenderScene(sc);
      if (sc && sc.tile_grid && sc.tile_grid.length && scPro.layers.props) {
        const geom = _tileRectForScene(sc, cv.width, cv.height);
        const { cw, ch } = geom;
        (sc.entities || []).forEach((p, idx) => {
          const eid = String(p.id || `ent_${idx}`);
          if (scPro.playtest && scPro.playCollected.has(eid)) return;
          const pos = _cellCenterForScene(geom, Number(p.tile_x || 0), Number(p.tile_y || 0));
          const meta = BUILTIN_ENTITIES.find(e => e.type === p.entity_type) || { color: "#38BDF8" };
          const isSel = scPro.selectedListKind === "entities" && idx === scPro.selectedPropIdx;
          ctx.fillStyle = meta.color;
          ctx.beginPath(); ctx.arc(pos.cx, pos.cy, Math.max(6, Math.min(cw, ch) * 0.28), 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = isSel ? "#FFFFFF" : "#090D16";
          ctx.lineWidth = isSel ? 2.5 : 1.5;
          ctx.stroke();
          if (isSel) {
            ctx.strokeStyle = "#38BDF8";
            ctx.strokeRect(pos.cx - cw * 0.45, pos.cy - ch * 0.45, cw * 0.9, ch * 0.9);
          }
        });
        if (scPro.selectedListKind === "props" && scPro.selectedPropIdx >= 0 && Array.isArray(sc.props) && sc.props[scPro.selectedPropIdx]) {
          const pr = sc.props[scPro.selectedPropIdx];
          const pos = _cellCenterForScene(geom, Number(pr.tile_x || 0), Number(pr.tile_y || 0));
          ctx.strokeStyle = "#38BDF8";
          ctx.lineWidth = 2;
          ctx.strokeRect(pos.cx - cw * 0.45, pos.cy - ch * 0.45, cw * 0.9, ch * 0.9);
        }
      }
      if (sc && sc.tile_grid && sc.tile_grid.length && scPro.layers.colliders) {
        const geomC = _tileRectForScene(sc, cv.width, cv.height);
        for (const col of (sc.collisions || [])) {
          _drawCollisionRect(ctx, geomC, Number(col.x || 0), Number(col.y || 0), Number(col.w || 1), Number(col.h || 1), String(col.kind || "solid"), String(col.kind || "solid").toUpperCase());
        }
        if (scPro.colDragStart && scPro.colDragCur) {
          const x0 = Math.min(scPro.colDragStart[0], scPro.colDragCur[0]);
          const y0 = Math.min(scPro.colDragStart[1], scPro.colDragCur[1]);
          const w0 = Math.abs(scPro.colDragCur[0] - scPro.colDragStart[0]) + 1;
          const h0 = Math.abs(scPro.colDragCur[1] - scPro.colDragStart[1]) + 1;
          const pk = scPro.activeBrushKind.replace("collider_", "");
          _drawCollisionRect(ctx, geomC, x0, y0, w0, h0, pk, pk.toUpperCase());
        }
      }
      if (scPro.playtest && sc && sc.tile_grid && sc.tile_grid.length) {
        _drawPlaytestOverlay(ctx, sc, cv.width, cv.height);
      }
      ctx.restore();
    };
  }
  if (typeof renderSceneDetails === "function") {
    const _origRenderScDet = renderSceneDetails;
    renderSceneDetails = function(sc) {
      _origRenderScDet(sc);
      renderScEntityPalette();
    };
  }

  function _hasCollisionAt(sc, fx, fy, targetKind = "") {
    for (const col of (sc.collisions || [])) {
      const k = String(col.kind || "solid");
      if (targetKind && k !== targetKind) continue;
      const x = Number(col.x || 0), y = Number(col.y || 0);
      const w = Number(col.w || 1), h = Number(col.h || 1);
      if (fx >= x && fx < x + w && fy >= y && fy < y + h) return true;
    }
    return false;
  }

  function _collisionKindAt(sc, fx, fy) {
    if (_hasCollisionAt(sc, fx, fy, "solid")) return "solid";
    if (_hasCollisionAt(sc, fx, fy, "hazard")) return "hazard";
    if (_hasCollisionAt(sc, fx, fy, "platform")) return "platform";
    return "";
  }

  function _platformSupportY(sc, fx, prevFootY, nextFootY) {
    for (const col of (sc.collisions || [])) {
      if (String(col.kind || "") !== "platform") continue;
      const x = Number(col.x || 0), y = Number(col.y || 0), w = Number(col.w || 1);
      if (fx >= x && fx < x + w && prevFootY <= y + 0.25 && nextFootY >= y) {
        return y;
      }
    }
    return null;
  }

  function _stepPlaytest(ts) {
    if (!scPro.playtest || state.activeView !== "scenes") {
      _exitScPlaytest();
      return;
    }
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    if (!sc || !sc.tile_grid || !sc.tile_grid.length) { _exitScPlaytest(); return; }
    const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
    const isSide = sc.perspective === "side_scroller";
    const dt = scPro._lastPlayTs
      ? Math.min(0.05, Math.max(0.001, (ts - scPro._lastPlayTs) / 1000))
      : 0.016;
    scPro._lastPlayTs = ts;
    const speed = 5.5;
    let mx = 0, my = 0;
    if (scPro.keys.has("a") || scPro.keys.has("arrowleft")) { mx -= 1; scPro.hero.facing = -1; }
    if (scPro.keys.has("d") || scPro.keys.has("arrowright")) { mx += 1; scPro.hero.facing = 1; }
    if (!isSide) {
      if (scPro.keys.has("w") || scPro.keys.has("arrowup")) my -= 1;
      if (scPro.keys.has("s") || scPro.keys.has("arrowdown")) my += 1;
    }

    const solidAt = (fx, fy) => {
      const c = Math.floor(fx), r = Math.floor(fy);
      if (c < 0 || c >= cols || r < 0 || r >= rows) return true;
      if (_hasCollisionAt(sc, fx, fy, "solid")) return true;
      const code = Number(sc.tile_grid[r][c]);
      if (code === 2 || (isSide && code === 1)) return true;
      if (Array.isArray(sc.props) && sc.props.some(p => p.solid !== false && Math.floor(p.tile_x) === c && Math.floor(p.tile_y) === r)) return true;
      if (Array.isArray(sc.entities) && sc.entities.some(p => !scPro.playCollected.has(String(p.id)) && p.solid !== false && Math.floor(p.tile_x) === c && Math.floor(p.tile_y) === r)) return true;
      return false;
    };

    const nx = scPro.hero.x + mx * speed * dt;
    if (!solidAt(nx, scPro.hero.y)) scPro.hero.x = nx;
    if (isSide) {
      scPro.hero.vy += 18 * dt;
      const onPlat = _platformSupportY(sc, scPro.hero.x, scPro.hero.y + 0.35, scPro.hero.y + 0.45) !== null;
      const grounded = solidAt(scPro.hero.x, scPro.hero.y + 0.45) || onPlat;
      if (grounded && (scPro.keys.has("w") || scPro.keys.has(" ") || scPro.keys.has("arrowup"))) scPro.hero.vy = -7.8;
      const ny = scPro.hero.y + scPro.hero.vy * dt;
      const platTop = scPro.hero.vy >= 0 ? _platformSupportY(sc, scPro.hero.x, scPro.hero.y + 0.35, ny + 0.35) : null;
      if (platTop !== null) {
        scPro.hero.y = platTop - 0.35;
        scPro.hero.vy = 0;
      } else if (scPro.hero.vy < 0 && solidAt(scPro.hero.x, ny - 0.35)) {
        scPro.hero.vy = 0;
      } else if (!solidAt(scPro.hero.x, ny + 0.35)) {
        scPro.hero.y = ny;
      } else {
        scPro.hero.vy = 0;
      }
    } else {
      const ny = scPro.hero.y + my * speed * dt;
      if (!solidAt(scPro.hero.x, ny)) scPro.hero.y = ny;
    }

    const hazardEntityHit = Array.isArray(sc.entities) && sc.entities.some(
      ent => String(ent.entity_type || "") === "hazard"
        && Math.hypot((Number(ent.tile_x || 0) + 0.5) - scPro.hero.x, (Number(ent.tile_y || 0) + 0.5) - scPro.hero.y) < 0.7
    );
    const hazardBoxHit = _hasCollisionAt(sc, scPro.hero.x, scPro.hero.y, "hazard")
      || _hasCollisionAt(sc, scPro.hero.x, scPro.hero.y + 0.35, "hazard");
    if ((hazardBoxHit || hazardEntityHit) && scPro.hero.flashT <= 0) {
      scPro.hero.hp = Math.max(0, scPro.hero.hp - 10);
      scPro.hero.flashT = 0.8;
      scPro.hero.banner = "Hazard hit! -10 HP";
      if (scPro.hero.hp <= 0) {
        scPro.hero.x = Number(sc.player?.spawn_tile_x ?? 2) + 0.5;
        scPro.hero.y = Number(sc.player?.spawn_tile_y ?? 2) + 0.5;
        scPro.hero.vx = 0;
        scPro.hero.vy = 0;
        scPro.hero.hp = scPro.hero.maxHp;
        scPro.hero.banner = "Respawned at start!";
      }
    }

    scPro.vfxRings = scPro.vfxRings.filter(r => { r.life -= dt * 2.2; return r.life > 0; });
    if (scPro.hero.flashT > 0) scPro.hero.flashT = Math.max(0, scPro.hero.flashT - dt);
    renderSceneCanvas(sc);
    scPro.playRaf = requestAnimationFrame(_stepPlaytest);
  }

  function _stopScPlaytestBgm() {
    if (scPro.bgmAudio) { try { scPro.bgmAudio.pause(); scPro.bgmAudio.currentTime = 0; } catch (_) {} scPro.bgmAudio = null; }
  }
  window._stopScPlaytestBgm = _stopScPlaytestBgm;

  function _startScPlaytestBgm(sc) {
    _stopScPlaytestBgm();
    if (typeof window._stopSceneBgmPreviewOnly === "function") window._stopSceneBgmPreviewOnly();
    const kitId = (sc && sc.audio && sc.audio.bgm_kit_id) || document.getElementById("scBgmKitSel")?.value || "";
    if (!kitId) return;
    const kit = (state.audioKits || []).find(k => k.id === kitId);
    if (!kit || !Array.isArray(kit.takes) || !kit.takes.length) return;
    const takeId = (sc && sc.audio && sc.audio.bgm_take_id) || "";
    const take = kit.takes.find(t => t.take_id === takeId) || kit.takes[0];
    if (!take || !take.play_url) return;
    try {
      const a = new Audio(`${take.play_url}?v=${encodeURIComponent(kit.updated_at || "0")}`);
      a.loop = true;
      const volDb = Number((sc && sc.audio && sc.audio.bgm_volume_db) ?? -3.0);
      a.volume = Math.max(0.05, Math.min(1, Math.pow(10, volDb / 20)));
      a.play()?.catch(() => {});
      scPro.bgmAudio = a;
    } catch (_) {}
  }

  function _enterScPlaytest() {
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    if (!sc || !sc.tile_grid || !sc.tile_grid.length) { showToast("Select or assemble a scene first", "warn"); return; }
    if (scPro.playRaf) { cancelAnimationFrame(scPro.playRaf); scPro.playRaf = 0; }
    scPro._lastPlayTs = 0;
    scPro.playtest = true;
    scPro.playCollected = new Set();
    scPro.hero = {
      x: Number(sc.player?.spawn_tile_x ?? 2) + 0.5,
      y: Number(sc.player?.spawn_tile_y ?? 2) + 0.5,
      vx: 0, vy: 0, hp: 100, maxHp: 100, loot: 0, facing: 1, flashT: 0, banner: "Playtest Active!",
    };
    _startScPlaytestBgm(sc);
    const cv = document.getElementById("scPreviewCanvas");
    const btn = document.getElementById("scPlaytestBtn");
    if (cv) cv.classList.add("sc-playtest-active");
    if (btn) btn.textContent = "Exit Playtest (Esc)";
    scPro.playRaf = requestAnimationFrame(_stepPlaytest);
  }

  function _exitScPlaytest() {
    scPro.playtest = false;
    scPro._lastPlayTs = 0;
    scPro.keys.clear();
    scPro.playCollected = new Set();
    scPro.vfxRings = [];
    _stopScPlaytestBgm();
    if (scPro.playRaf) cancelAnimationFrame(scPro.playRaf);
    scPro.playRaf = 0;
    const cv = document.getElementById("scPreviewCanvas");
    const btn = document.getElementById("scPlaytestBtn");
    if (cv) cv.classList.remove("sc-playtest-active");
    if (btn) btn.textContent = "Playtest (WASD)";
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    if (sc) renderSceneCanvas(sc);
  }

  document.getElementById("scPlaytestBtn")?.addEventListener("click", () => {
    if (scPro.playtest) _exitScPlaytest();
    else _enterScPlaytest();
  });
  document.getElementById("scResetViewBtn")?.addEventListener("click", () => {
    scPro.zoom = 1.0; scPro.panX = 0; scPro.panY = 0;
    const lab = document.getElementById("scZoomLabel");
    if (lab) lab.textContent = "1.0× (Wheel Zoom · Shift+Drag Pan)";
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    if (sc) renderSceneCanvas(sc);
  });
  document.getElementById("scLayerBar")?.addEventListener("change", (e) => {
    const lyr = e.target.dataset.sclayer;
    if (!lyr) return;
    scPro.layers[lyr] = e.target.checked;
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    if (sc) renderSceneCanvas(sc);
  });
  document.getElementById("scEntityPalette")?.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-scent]");
    if (!chip) return;
    scPro.activeBrushKind = chip.dataset.scent;
    renderScEntityPalette();
  });
  ["scEntName", "scEntType", "scEntHp", "scEntLoot", "scEntTrigger", "scEntSolid"].forEach(id => {
    document.getElementById(id)?.addEventListener("input", () => {
      const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
      const p = _getSelectedScObject(sc);
      if (!p) return;
      if (typeof _pushSceneHistory === "function") _pushSceneHistory(sc);
      p.name = document.getElementById("scEntName").value;
      if (scPro.selectedListKind === "entities") {
        p.entity_type = document.getElementById("scEntType").value;
      }
      p.hp = Number(document.getElementById("scEntHp").value || 0);
      p.loot = document.getElementById("scEntLoot").value;
      p.trigger_event = document.getElementById("scEntTrigger").value;
      p.solid = document.getElementById("scEntSolid").checked;
      _scDraftDirty = true;
      renderSceneCanvas(sc);
    });
  });
  document.getElementById("scEntDeleteBtn")?.addEventListener("click", () => {
    const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
    if (!sc || scPro.selectedPropIdx < 0) return;
    const arr = scPro.selectedListKind === "props" ? sc.props : sc.entities;
    if (!Array.isArray(arr)) return;
    if (typeof _pushSceneHistory === "function") _pushSceneHistory(sc);
    arr.splice(scPro.selectedPropIdx, 1);
    scPro.selectedPropIdx = -1;
    _scDraftDirty = true;
    _syncScEntityInspector();
    renderSceneCanvas(sc);
  });

  (() => {
    const cv = document.getElementById("scPreviewCanvas");
    if (!cv) return;
    cv.addEventListener("wheel", (ev) => {
      if (state.activeView !== "scenes") return;
      ev.preventDefault();
      const next = ev.deltaY < 0 ? scPro.zoom * 1.15 : scPro.zoom / 1.15;
      scPro.zoom = Math.max(0.5, Math.min(3.0, Number(next.toFixed(2))));
      const lab = document.getElementById("scZoomLabel");
      if (lab) lab.textContent = `${scPro.zoom.toFixed(1)}× (Wheel Zoom · Shift+Drag Pan)`;
      const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
      if (sc) renderSceneCanvas(sc);
    }, { passive: false });

    cv.addEventListener("pointerdown", (ev) => {
      if (scPro.playtest) { ev.stopImmediatePropagation(); return; }
      if (ev.button === 1 || (ev.shiftKey && !ev.altKey)) {
        ev.stopImmediatePropagation();
        scPro.panning = true;
        scPro.panLast = { x: ev.clientX, y: ev.clientY };
        return;
      }
      const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
      if (!sc || !sc.tile_grid || !sc.tile_grid.length) return;
      const rect = cv.getBoundingClientRect();
      const px = (((ev.clientX - rect.left) / Math.max(1, rect.width)) * cv.width - scPro.panX) / scPro.zoom;
      const py = (((ev.clientY - rect.top) / Math.max(1, rect.height)) * cv.height - scPro.panY) / scPro.zoom;
      const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
      const [c, r] = _pixelToCellForScene(sc, px, py, cv.width, cv.height);
      if (c < 0 || c >= cols || r < 0 || r >= rows) {
        if (scPro.activeBrushKind !== "brush_select") ev.stopImmediatePropagation();
        return;
      }

      if (!ev.altKey) {
        const hitEnt = Array.isArray(sc.entities) ? sc.entities.findIndex(p => Number(p.tile_x) === c && Number(p.tile_y) === r) : -1;
        if (hitEnt >= 0 && scPro.activeBrushKind === "brush_select") {
          ev.stopImmediatePropagation();
          scPro.selectedListKind = "entities";
          scPro.selectedPropIdx = hitEnt;
          _syncScEntityInspector();
          renderSceneCanvas(sc);
          return;
        }
        const hitProp = Array.isArray(sc.props) ? sc.props.findIndex(p => Number(p.tile_x) === c && Number(p.tile_y) === r) : -1;
        if (hitProp >= 0 && scPro.activeBrushKind === "brush_select") {
          ev.stopImmediatePropagation();
          scPro.selectedListKind = "props";
          scPro.selectedPropIdx = hitProp;
          _syncScEntityInspector();
          renderSceneCanvas(sc);
          return;
        }
      }
      if (scPro.activeBrushKind === "collider_erase") {
        ev.stopImmediatePropagation();
        scPro.colErasing = true;
        scPro.colEraseSnapshotTaken = false;
        const list = Array.isArray(sc.collisions) ? sc.collisions : [];
        const beforeLen = list.length;
        const kept = list.filter(col => !(c >= Number(col.x || 0) && c < Number(col.x || 0) + Number(col.w || 1) && r >= Number(col.y || 0) && r < Number(col.y || 0) + Number(col.h || 1)));
        if (kept.length !== beforeLen) {
          if (typeof _pushSceneHistory === "function") _pushSceneHistory(sc);
          scPro.colEraseSnapshotTaken = true;
          sc.collisions = kept;
          renderSceneDetails(sc);
        }
        return;
      }
      if (scPro.activeBrushKind.startsWith("collider_")) {
        ev.stopImmediatePropagation();
        scPro.colDragStart = [c, r];
        scPro.colDragCur = [c, r];
        renderSceneCanvas(sc);
        return;
      }
      if (scPro.activeBrushKind !== "brush_select") {
        ev.stopImmediatePropagation();
        if (scPro.activeBrushKind.startsWith("world_prop:")) {
          const propId = scPro.activeBrushKind.slice("world_prop:".length);
          const world = (state.worldKits || []).find(w => w.id === sc.world_kit_id);
          const comp = world && Array.isArray(world.components) ? world.components.find(k => k.id === propId) : null;
          if (!comp) return;
          if (!Array.isArray(sc.props)) sc.props = [];
          if (typeof _pushSceneHistory === "function") _pushSceneHistory(sc);
          sc.props.push({
            id: comp.id,
            name: comp.name || comp.id,
            tile_x: c,
            tile_y: r,
            solid: true,
            pivot_x: comp.pivot_x ?? 0.5,
            pivot_y: comp.pivot_y ?? 0.88,
          });
          _scDraftDirty = true;
          scPro.selectedListKind = "props";
          scPro.selectedPropIdx = sc.props.length - 1;
          _syncScEntityInspector();
          renderSceneCanvas(sc);
          return;
        }
        const spec = BUILTIN_ENTITIES.find(e => e.kind === scPro.activeBrushKind);
        if (!spec) return;
        if (!Array.isArray(sc.entities)) sc.entities = [];
        if (typeof _pushSceneHistory === "function") _pushSceneHistory(sc);
        sc.entities.push({
          id: `ent_${Date.now()}`,
          name: spec.label.replace(/^\+\s*/, ""),
          entity_type: spec.type,
          tile_x: c,
          tile_y: r,
          solid: spec.solid,
          hp: spec.hp,
          loot: spec.loot,
          trigger_event: spec.trigger,
        });
        _scDraftDirty = true;
        scPro.selectedListKind = "entities";
        scPro.selectedPropIdx = sc.entities.length - 1;
        _syncScEntityInspector();
        renderSceneCanvas(sc);
      }
    }, true);

    window.addEventListener("pointermove", (ev) => {
      if (scPro.colErasing) {
        const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
        if (sc && sc.tile_grid && sc.tile_grid.length && Array.isArray(sc.collisions)) {
          const rect = cv.getBoundingClientRect();
          const px = (((ev.clientX - rect.left) / Math.max(1, rect.width)) * cv.width - scPro.panX) / scPro.zoom;
          const py = (((ev.clientY - rect.top) / Math.max(1, rect.height)) * cv.height - scPro.panY) / scPro.zoom;
          const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
          const [cc, rr] = _pixelToCellForScene(sc, px, py, cv.width, cv.height);
          if (cc >= 0 && cc < cols && rr >= 0 && rr < rows) {
            const kept = sc.collisions.filter(col => !(cc >= Number(col.x || 0) && cc < Number(col.x || 0) + Number(col.w || 1) && rr >= Number(col.y || 0) && rr < Number(col.y || 0) + Number(col.h || 1)));
            if (kept.length !== sc.collisions.length) {
              if (!scPro.colEraseSnapshotTaken && typeof _pushSceneHistory === "function") _pushSceneHistory(sc);
              scPro.colEraseSnapshotTaken = true;
              sc.collisions = kept;
              renderSceneDetails(sc);
            }
          }
        }
        return;
      }
      if (scPro.colDragStart) {
        const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
        if (sc && sc.tile_grid && sc.tile_grid.length) {
          const rect = cv.getBoundingClientRect();
          const px = (((ev.clientX - rect.left) / Math.max(1, rect.width)) * cv.width - scPro.panX) / scPro.zoom;
          const py = (((ev.clientY - rect.top) / Math.max(1, rect.height)) * cv.height - scPro.panY) / scPro.zoom;
          const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
          const [cc, rr] = _pixelToCellForScene(sc, px, py, cv.width, cv.height);
          scPro.colDragCur = [Math.max(0, Math.min(cols - 1, cc)), Math.max(0, Math.min(rows - 1, rr))];
          renderSceneCanvas(sc);
        }
        return;
      }
      if (!scPro.panning || !scPro.panLast) return;
      const rect = cv.getBoundingClientRect();
      const sx = cv.width / Math.max(1, rect.width);
      const sy = cv.height / Math.max(1, rect.height);
      scPro.panX += (ev.clientX - scPro.panLast.x) * sx;
      scPro.panY += (ev.clientY - scPro.panLast.y) * sy;
      scPro.panLast = { x: ev.clientX, y: ev.clientY };
      const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
      if (sc) renderSceneCanvas(sc);
    });
    window.addEventListener("pointerup", () => {
      if (scPro.colDragStart && scPro.colDragCur) {
        const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
        if (sc && sc.tile_grid && sc.tile_grid.length) {
          const x0 = Math.min(scPro.colDragStart[0], scPro.colDragCur[0]);
          const y0 = Math.min(scPro.colDragStart[1], scPro.colDragCur[1]);
          const w0 = Math.abs(scPro.colDragCur[0] - scPro.colDragStart[0]) + 1;
          const h0 = Math.abs(scPro.colDragCur[1] - scPro.colDragStart[1]) + 1;
          const kind = scPro.activeBrushKind.replace("collider_", "");
          if (typeof _pushSceneHistory === "function") _pushSceneHistory(sc);
          if (!Array.isArray(sc.collisions)) sc.collisions = [];
          sc.collisions.push({ id: `col_${Date.now()}`, kind, x: x0, y: y0, w: w0, h: h0 });
          renderSceneDetails(sc);
        }
      }
      scPro.colDragStart = null;
      scPro.colDragCur = null;
      scPro.colErasing = false;
      scPro.colEraseSnapshotTaken = false;
      scPro.panning = false;
      scPro.panLast = null;
    });
  })();

  window.addEventListener("keydown", (ev) => {
    if (!scPro.playtest) return;
    const tag = (document.activeElement?.tagName || "").toUpperCase();
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag) || document.activeElement?.isContentEditable) return;
    if (ev.key === "Escape") { ev.preventDefault(); _exitScPlaytest(); return; }
    const k = ev.key.toLowerCase();
    if (["w", "a", "s", "d", " ", "arrowup", "arrowdown", "arrowleft", "arrowright"].includes(k)) {
      ev.preventDefault();
      scPro.keys.add(k);
    } else if (k === "e" || k === "j") {
      scPro.vfxRings.push({ x: scPro.hero.x, y: scPro.hero.y, life: 1.0 });
      const sc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
      if (sc) {
        const nearby = [...(sc.entities || []), ...(sc.props || [])];
        for (const p of nearby) {
          const eid = String(p.id || "");
          if (Math.hypot((Number(p.tile_x || 0) + 0.5) - scPro.hero.x, (Number(p.tile_y || 0) + 0.5) - scPro.hero.y) <= 1.6) {
            if (p.loot && !scPro.playCollected.has(eid)) {
              scPro.playCollected.add(eid);
              scPro.hero.loot += 1;
              scPro.hero.banner = `Collected ${p.loot}!`;
            } else if (p.trigger_event) {
              scPro.hero.banner = `Trigger: ${p.trigger_event}`;
            }
          }
        }
      }
    }
  });
  window.addEventListener("keyup", (ev) => {
    if (scPro.playtest) scPro.keys.delete(ev.key.toLowerCase());
  });
  window.addEventListener("blur", () => {
    scPro.keys.clear();
  });
  renderScEntityPalette();

  // -----------------------------------------------------------------------
  // 3. Global Ctrl+K Command Palette
  // -----------------------------------------------------------------------
  let _cmdkItems = [];
  let _cmdkSelIdx = 0;

  function _buildCommandCatalog() {
    const cmds = [
      { title: "Go: Create Hub", tag: "View", run: () => typeof openCreateHub === "function" && openCreateHub({ scrollTop: true }) },
      { title: "Go: Asset Library", tag: "View", run: () => setActiveView("library") },
      { title: "Go: Compare Versions", tag: "View", run: () => setActiveView("compare") },
      { title: "Go: Refinement Workbench", tag: "View", run: () => setActiveView("workbench") },
      { title: "Go: 2D Scene Assembler", tag: "View", run: () => setActiveView("scenes") },
      { title: "Go: Projects & Style Bible", tag: "View", run: () => setActiveView("projects") },
      { title: "Studio: Hero Sprites", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("characters", "hero", { scrollTop: true }) },
      { title: "Studio: Pose Kit + Keypoint Doll", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("characters", "kit", { scrollTop: true }) },
      { title: "Studio: 4/8-Dir Character", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("characters", "dir", { scrollTop: true }) },
      { title: "Studio: Modular Rig + Dopesheet", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("characters", "mod", { scrollTop: true }) },
      { title: "Studio: Items & Icons", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("items", "", { scrollTop: true }) },
      { title: "Studio: Animations Player", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("animations", "", { scrollTop: true }) },
      { title: "Studio: World Builder Tilesets", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("tilesets", "", { scrollTop: true }) },
      { title: "Studio: Environments Parallax", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("environments", "", { scrollTop: true }) },
      { title: "Studio: UI Kit Editor", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("ui_kits", "kit", { scrollTop: true }) },
      { title: "Studio: UI Layout Builder", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("ui_kits", "builder", { scrollTop: true }) },
      { title: "Studio: VFX Flipbooks", tag: "Studio", run: () => typeof openStudioPage === "function" && openStudioPage("vfx", "", { scrollTop: true }) },
      { title: "Action: Import & Pixelize Art", tag: "Modal", run: () => typeof openStudioModal === "function" && openStudioModal("importImageModal") },
      { title: "Action: Export Options & History", tag: "Modal", run: () => document.getElementById("libExportOptsBtn")?.click() },
      { title: "Action: Toggle Controls Rail", tag: "UI", run: () => document.getElementById("toggleRailBtn")?.click() },
      { title: "Action: Toggle Simple / Advanced Mode", tag: "UI", run: () => {
        const isSimple = document.body.classList.contains("ui-simple");
        if (typeof setUiMode === "function") setUiMode(isSimple ? "advanced" : "simple");
      } },
      { title: "Action: Keyboard Shortcuts (?)", tag: "Help", run: () => typeof openStudioModal === "function" && openStudioModal("shortcutsModal") },
      { title: "Action: Start Scene Playtest (WASD)", tag: "Scenes", run: () => { setActiveView("scenes"); _enterScPlaytest(); } },
    ];
    (state.projects || []).slice(0, 12).forEach(p => {
      cmds.push({
        title: `Project: ${p.name}`,
        tag: "Switch",
        run: () => {
          const sel = document.getElementById("activeProjectSel");
          if (sel) { sel.value = p.id; sel.dispatchEvent(new Event("change")); }
        },
      });
    });
    (state.assets || []).slice(0, 60).forEach(a => {
      cmds.push({
        title: `Asset: ${a.name} (${a.kind || "still"})`,
        tag: "Workbench",
        run: () => {
          const tt = a.kind === "animation" ? "job_animation" : "job_still";
          const jid = a.job_id || state.selectedJobId || "";
          if (typeof setActiveView === "function") setActiveView("workbench");
          if (typeof loadWorkbenchTarget === "function" && jid) {
            loadWorkbenchTarget({ target_type: tt, source_id: jid, item_id: a.id }, 0);
          }
        },
      });
    });
    (state.directionalKits || []).slice(0, 20).forEach(k => {
      cmds.push({
        title: `4/8-Dir Kit: ${k.name || k.id}`,
        tag: "Dir Studio",
        run: () => {
          state.selectedDirKitId = k.id;
          if (typeof openStudioPage === "function") openStudioPage("characters", "dir", { scrollTop: true });
          if (typeof renderDirCharSelector === "function") renderDirCharSelector();
          if (typeof renderDirCharEditor === "function") renderDirCharEditor();
        },
      });
    });
    (state.modularCharacters || []).slice(0, 20).forEach(ch => {
      cmds.push({
        title: `Modular Rig: ${ch.name || ch.id}`,
        tag: "Mod Rig",
        run: () => {
          state.selectedModCharId = ch.id;
          if (typeof openStudioPage === "function") openStudioPage("characters", "mod", { scrollTop: true });
          if (typeof renderModCharSelector === "function") renderModCharSelector();
          if (typeof renderModCharEditor === "function") renderModCharEditor();
        },
      });
    });
    (state.worldKits || []).slice(0, 20).forEach(wk => {
      cmds.push({
        title: `World Kit: ${wk.name || wk.id}`,
        tag: "World",
        run: () => {
          state.selectedWorldKitId = wk.id;
          if (typeof openStudioPage === "function") openStudioPage("tilesets", "", { scrollTop: true });
          if (typeof renderWorldKitSelector === "function") renderWorldKitSelector();
          if (typeof renderWorldKitEditor === "function") renderWorldKitEditor();
        },
      });
    });
    (state.uiKits || []).slice(0, 20).forEach(uk => {
      cmds.push({
        title: `UI Kit: ${uk.name || uk.id}`,
        tag: "UI Kit",
        run: () => {
          state.selectedUiKitId = uk.id;
          if (typeof openStudioPage === "function") openStudioPage("ui_kits", "kit", { scrollTop: true });
          if (typeof renderUiKitSelector === "function") renderUiKitSelector();
          if (typeof renderUiKitEditor === "function") renderUiKitEditor();
        },
      });
    });
    (state.uiLayouts || []).slice(0, 20).forEach(lay => {
      cmds.push({
        title: `UI Layout: ${lay.name || lay.id}`,
        tag: "Layout",
        run: () => {
          state.selectedUiLayoutId = lay.id;
          if (typeof openStudioPage === "function") openStudioPage("ui_kits", "builder", { scrollTop: true });
          if (typeof renderUiLayoutSelectors === "function") renderUiLayoutSelectors();
          if (typeof renderUiLayoutBuilder === "function") renderUiLayoutBuilder();
        },
      });
    });
    (state.vfxKits || []).slice(0, 20).forEach(vk => {
      cmds.push({
        title: `VFX Flipbook: ${vk.name || vk.id}`,
        tag: "VFX",
        run: () => {
          state.selectedVfxKitId = vk.id;
          if (typeof openStudioPage === "function") openStudioPage("vfx", "", { scrollTop: true });
          if (typeof renderVfxKitSelector === "function") renderVfxKitSelector();
          if (typeof renderVfxKitEditor === "function") renderVfxKitEditor();
        },
      });
    });
    (state.scenes || []).slice(0, 20).forEach(sc => {
      cmds.push({
        title: `Scene: ${sc.name || sc.id}`,
        tag: "Scenes",
        run: () => {
          state.selectedSceneId = sc.id;
          if (typeof setActiveView === "function") setActiveView("scenes");
          if (typeof renderScenesView === "function") renderScenesView();
        },
      });
    });
    return cmds;
  }

  function _renderCmdPalette() {
    const q = (document.getElementById("cmdkInput")?.value || "").trim().toLowerCase();
    const catalog = _buildCommandCatalog();
    _cmdkItems = q ? catalog.filter(c => c.title.toLowerCase().includes(q) || c.tag.toLowerCase().includes(q)) : catalog;
    _cmdkSelIdx = Math.max(0, Math.min(_cmdkItems.length - 1, _cmdkSelIdx));
    const list = document.getElementById("cmdkList");
    if (!list) return;
    list.innerHTML = _cmdkItems.length
      ? _cmdkItems.slice(0, 20).map((c, idx) =>
          `<button type="button" class="cmdk-item${idx === _cmdkSelIdx ? " active" : ""}" data-cmdidx="${idx}">
            <span>${esc(c.title)}</span>
            <span class="pill">${esc(c.tag)}</span>
          </button>`
        ).join("")
      : `<div class="field-hint" style="padding:12px;text-align:center">No matching commands</div>`;
    list.querySelector(".cmdk-item.active")?.scrollIntoView({ block: "nearest" });
  }

  function openCommandPalette() {
    _cmdkSelIdx = 0;
    const inp = document.getElementById("cmdkInput");
    if (inp) inp.value = "";
    _renderCmdPalette();
    if (typeof openStudioModal === "function") openStudioModal("cmdPaletteModal");
    setTimeout(() => inp?.focus(), 20);
  }

  document.getElementById("topbarCmdKBtn")?.addEventListener("click", openCommandPalette);
  document.getElementById("cmdkInput")?.addEventListener("input", () => { _cmdkSelIdx = 0; _renderCmdPalette(); });
  document.getElementById("cmdkList")?.addEventListener("click", (e) => {
    const item = e.target.closest("[data-cmdidx]");
    if (!item) return;
    const cmd = _cmdkItems[Number(item.dataset.cmdidx)];
    if (typeof closeStudioModal === "function") closeStudioModal("cmdPaletteModal");
    if (cmd) cmd.run();
  });
  document.getElementById("cmdkInput")?.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      _cmdkSelIdx = (_cmdkSelIdx + 1) % Math.max(1, Math.min(20, _cmdkItems.length));
      _renderCmdPalette();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      const maxN = Math.max(1, Math.min(20, _cmdkItems.length));
      _cmdkSelIdx = (_cmdkSelIdx - 1 + maxN) % maxN;
      _renderCmdPalette();
    } else if (e.key === "Enter") {
      e.preventDefault();
      const cmd = _cmdkItems[_cmdkSelIdx];
      if (typeof closeStudioModal === "function") closeStudioModal("cmdPaletteModal");
      if (cmd) cmd.run();
    }
  });
  document.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      openCommandPalette();
    }
  });
})();

// -------------------------------------------------------------------------
// 4. Slice 43B: 4/8-Dir Character WASD / Arrow Live Tester
// -------------------------------------------------------------------------
(() => {
  let _wasdOn = false;
  const _held = new Set();
  const DIR_MAP = {
    "0,-1": "n", "1,-1": "ne", "1,0": "e", "1,1": "se",
    "0,1": "s", "-1,1": "sw", "-1,0": "w", "-1,-1": "nw",
  };
  const FOUR_DIR_FALLBACK = { ne: "e", se: "e", nw: "w", sw: "w" };

  function _syncBtn() {
    const b = document.getElementById("dirWasdToggleBtn");
    if (!b) return;
    b.classList.toggle("btn-teal", _wasdOn);
    b.textContent = _wasdOn ? "WASD Active (Esc)" : "Test WASD 8-Way";
  }

  function _applyHeldDir() {
    if (!_wasdOn) return;
    const kit = typeof getSelectedDirKit === "function" ? getSelectedDirKit() : null;
    const dx = (_held.has("d") || _held.has("arrowright") ? 1 : 0) - (_held.has("a") || _held.has("arrowleft") ? 1 : 0);
    const dy = (kit && kit.direction_mode === "2dir")
      ? 0
      : ((_held.has("s") || _held.has("arrowdown") ? 1 : 0) - (_held.has("w") || _held.has("arrowup") ? 1 : 0));
    let next = DIR_MAP[`${dx},${dy}`];
    if (!next) return;
    if (kit && kit.direction_mode === "4dir" && FOUR_DIR_FALLBACK[next]) {
      next = FOUR_DIR_FALLBACK[next];
    } else if (kit && kit.direction_mode === "2dir") {
      next = dx < 0 ? "w" : "e";
    }
    const acts = new Set((kit && kit.clips ? kit.clips : []).map(c => c.action));
    const walkAct = acts.has("walk") ? "walk" : (acts.has("run") ? "run" : state.dirActiveAction);
    if (state.dirActiveFacing !== next || state.dirActiveAction !== walkAct || !state.dirPlaying) {
      state.dirActiveFacing = next;
      state.dirActiveAction = walkAct;
      state.dirPlaying = true;
      if (typeof renderDirCharEditor === "function") renderDirCharEditor();
    }
  }

  document.getElementById("dirWasdToggleBtn")?.addEventListener("click", () => {
    _wasdOn = !_wasdOn;
    _held.clear();
    _syncBtn();
    if (_wasdOn) {
      showToast("WASD / Arrow keys active for live 8-direction walk test (Esc to stop)", "ok");
    }
  });

  window.addEventListener("keydown", (ev) => {
    if (!_wasdOn) return;
    if (ev.key === "Escape") {
      _wasdOn = false;
      _held.clear();
      _syncBtn();
      return;
    }
    const inDirStudio = state.activeView === "create" && state.activeCategory === "characters" && state.charSubMode === "dir";
    if (!inDirStudio) {
      _wasdOn = false;
      _held.clear();
      _syncBtn();
      return;
    }
    const tag = (ev.target?.tagName || "").toUpperCase();
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag) || ev.target?.isContentEditable) return;
    const k = ev.key.toLowerCase();
    if (["w", "a", "s", "d", "arrowup", "arrowdown", "arrowleft", "arrowright"].includes(k)) {
      ev.preventDefault();
      _held.add(k);
      _applyHeldDir();
    }
  });

  window.addEventListener("keyup", (ev) => {
    if (!_wasdOn) return;
    const k = ev.key.toLowerCase();
    if (_held.delete(k)) {
      if (_held.size > 0) {
        _applyHeldDir();
      } else {
        const kit = typeof getSelectedDirKit === "function" ? getSelectedDirKit() : null;
        const acts = new Set((kit && kit.clips ? kit.clips : []).map(c => c.action));
        if (acts.has("idle") && state.dirActiveAction !== "idle") {
          state.dirActiveAction = "idle";
          if (typeof renderDirCharEditor === "function") renderDirCharEditor();
        }
      }
    }
  });
})();
