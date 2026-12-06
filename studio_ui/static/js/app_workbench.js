// =========================================================================
// VISUAL REFINEMENT WORKBENCH
// =========================================================================
const wbState = {
  target: null,
  info: null,
  origImg: null,
  prevImg: null,
  tool: "inspect",
  bg: "checker",
  splitPct: 50,
  zoom: 1,
  frameIdx: 0,
  ops: {
    alpha_erode_px: 0, alpha_threshold: 0, defringe_strength: 0, auto_center_trim: false, pad_margin: 8,
    hue_shift: 0, saturation: 1.0, brightness: 1.0, contrast: 1.0,
    gamma: 1.0, shadows: 0.0, midtones: 0.0, highlights: 0.0, temperature: 0.0, sharpen: 0.0,
    pixel_snap_grid: 0, palette_colors: 0,
    outline_px: 0, outline_mode: "outer", outline_color: "#141820",
    erase_strokes: [], pivot_x: 0.5, pivot_y: 0.5, trim_start: 0, trim_end: 0, drop_frames: [], fps: null, loop: null,
  },
  maskStrokes: [],
  stagedEdit: null,
  painting: false,
  panX: 0,
  panY: 0,
  panning: false,
  panStart: null,
  spaceDown: false,
  hoverPt: null,
  prevFrameImg: null,
  pxLastPt: null,
  pxStrokePts: [],
  pxPreStrokeImgData: null,
  lastStrokeNorm: null,
  previewTimer: null,
  pxCanvas: null,
  pxDraftDirty: false,
  pxShapeStart: null,
  pxShapeCur: null,
  pxMarqueeStart: null,
  pxMarquee: null,
  animPlaying: false,
  animTimer: null,
  activeCueAudios: [],
  paletteColors: [],
  timeline: { fps: 12, loop: true, frame_durations: {}, audio_cues: [], boxes: [] },
};

function _loadB64Image(b64) {
  return new Promise((resolve) => {
    if (!b64) { resolve(null); return; }
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => resolve(null);
    im.src = `data:image/png;base64,${b64}`;
  });
}

async function _loadWbOnionFrame(info, frameIdx) {
  const f = Number(frameIdx || 0);
  if (!info || !info.is_sequence || f <= 0 || !Array.isArray(info.frame_thumbs_b64)) {
    wbState.prevFrameImg = null;
    return;
  }
  const b64 = info.frame_thumbs_b64[f - 1];
  wbState.prevFrameImg = b64 ? await _loadB64Image(b64) : null;
}

function populateWorkbenchItemOptions() {
  const ttype = document.getElementById("wbTargetTypeSel").value;
  const sid = document.getElementById("wbSourceSel").value;
  const itemSel = document.getElementById("wbItemSel");
  let opts = [];
  if (ttype === "world_component") {
    const kit = state.worldKits.find(k => k.id === sid);
    opts = (kit ? kit.components || [] : []).map(c => ({ id: c.id, label: `${c.name} (${c.kind})` }));
  } else if (ttype === "directional_direction") {
    const kit = state.directionalKits.find(k => k.id === sid);
    opts = (kit ? kit.directions || [] : []).map(d => ({ id: d.direction, label: `${d.direction.toUpperCase()} (${d.source_kind})` }));
  } else if (ttype === "directional_clip") {
    const kit = state.directionalKits.find(k => k.id === sid);
    opts = (kit ? kit.clips || [] : []).map(c => ({ id: c.clip_name, label: `${c.clip_name} (${c.frame_count}f)` }));
  } else if (ttype === "ui_component") {
    const kit = state.uiKits.find(k => k.id === sid);
    opts = (kit ? kit.components || [] : []).map(c => ({ id: c.id, label: `${c.name} (${c.kind})` }));
  } else if (ttype === "vfx_kit") {
    const kit = state.vfxKits.find(k => k.id === sid);
    opts = kit ? [{ id: kit.id, label: `${kit.name} (${kit.frame_count}f)` }] : [];
  } else {
    const wantKind = ttype === "job_animation" ? "animation" : "still";
    const matching = state.assets.filter(a => (!sid || a.job_id === sid) && a.kind === wantKind);
    opts = matching.map(a => ({ id: a.id, label: `${a.name} (${a.width || 0}×${a.height || 0})` }));
  }
  itemSel.innerHTML = opts.length
    ? opts.map(o => `<option value="${esc(o.id)}">${esc(o.label)}</option>`).join("")
    : `<option value="">No items available</option>`;
}

function populateWorkbenchSourceOptions() {
  const ttype = document.getElementById("wbTargetTypeSel").value;
  const srcSel = document.getElementById("wbSourceSel");
  let opts = [];
  if (ttype === "directional_direction" || ttype === "directional_clip") {
    opts = state.directionalKits.filter(k => k.status === "ready").map(k => ({ id: k.id, label: `${k.name} (${k.direction_mode})` }));
  } else if (ttype === "world_component") {
    opts = state.worldKits.map(k => ({ id: k.id, label: k.name }));
  } else if (ttype === "vfx_kit") {
    opts = state.vfxKits.map(k => ({ id: k.id, label: k.name }));
  } else if (ttype === "ui_component") {
    opts = state.uiKits.map(k => ({ id: k.id, label: k.name }));
  } else {
    opts = state.jobs.map(j => ({ id: j.job_id, label: j.job_id }));
  }
  srcSel.innerHTML = opts.length
    ? opts.map(o => `<option value="${esc(o.id)}">${esc(o.label)}</option>`).join("")
    : `<option value="">No sources yet</option>`;
  populateWorkbenchItemOptions();
}

function initWorkbenchSelectors() {
  populateWorkbenchSourceOptions();
  if (!wbState.target && document.getElementById("wbSourceSel").value && document.getElementById("wbItemSel").value) {
    loadSelectedWorkbenchTarget();
  }
}

function syncWbUiFromOps() {
  const o = wbState.ops;
  document.getElementById("wbErodeRange").value = String(o.alpha_erode_px || 0);
  document.getElementById("wbErodeVal").textContent = String(o.alpha_erode_px || 0);
  document.getElementById("wbCutoffRange").value = String(o.alpha_threshold || 0);
  document.getElementById("wbCutoffVal").textContent = String(o.alpha_threshold || 0);
  document.getElementById("wbDefringeRange").value = String(o.defringe_strength || 0);
  document.getElementById("wbDefringeVal").textContent = `${Math.round((o.defringe_strength || 0) * 100)}%`;
  document.getElementById("wbAutoCenterChk").checked = !!o.auto_center_trim;
  document.getElementById("wbHueRange").value = String(o.hue_shift || 0);
  document.getElementById("wbHueVal").textContent = `${Math.round(o.hue_shift || 0)}°`;
  document.getElementById("wbSatRange").value = String(o.saturation ?? 1);
  document.getElementById("wbSatVal").textContent = Number(o.saturation ?? 1).toFixed(2);
  document.getElementById("wbBrightRange").value = String(o.brightness ?? 1);
  document.getElementById("wbBrightVal").textContent = Number(o.brightness ?? 1).toFixed(2);
  document.getElementById("wbContrastRange").value = String(o.contrast ?? 1);
  document.getElementById("wbContrastVal").textContent = Number(o.contrast ?? 1).toFixed(2);
  document.getElementById("wbGammaRange").value = String(o.gamma ?? 1);
  document.getElementById("wbGammaVal").textContent = Number(o.gamma ?? 1).toFixed(2);
  document.getElementById("wbShadowsRange").value = String(o.shadows ?? 0);
  document.getElementById("wbShadowsVal").textContent = Number(o.shadows ?? 0).toFixed(2);
  document.getElementById("wbHighlightsRange").value = String(o.highlights ?? 0);
  document.getElementById("wbHighlightsVal").textContent = Number(o.highlights ?? 0).toFixed(2);
  document.getElementById("wbTempRange").value = String(o.temperature ?? 0);
  document.getElementById("wbTempVal").textContent = Number(o.temperature ?? 0).toFixed(2);
  document.getElementById("wbSharpenRange").value = String(o.sharpen ?? 0);
  document.getElementById("wbSharpenVal").textContent = Number(o.sharpen ?? 0).toFixed(2);
  document.getElementById("wbPixelGridSel").value = String(o.pixel_snap_grid || 0);
  document.getElementById("wbPaletteSel").value = String(o.palette_colors || 0);
  document.getElementById("wbOutlinePx").value = String(o.outline_px || 0);
  document.getElementById("wbOutlineVal").textContent = String(o.outline_px || 0);
  document.getElementById("wbOutlineMode").value = String(o.outline_mode || "outer");
  document.getElementById("wbOutlineColor").value = String(o.outline_color || "#141820");
  document.getElementById("wbTrimStartInput").value = String(o.trim_start || 0);
  document.getElementById("wbTrimEndInput").value = String(o.trim_end || 0);
  if (o.fps != null) document.getElementById("wbFpsInput").value = String(o.fps);
  if (o.loop != null) document.getElementById("wbLoopChk").checked = !!o.loop;
  document.getElementById("wbClearStrokesBtn").textContent = `Clear Brush (${(o.erase_strokes || []).length})`;
  document.getElementById("wbClearMaskBtn").textContent = `Clear AI Mask (${(wbState.maskStrokes || []).length})`;
  const px = o.pivot_x != null ? Number(o.pivot_x) : 0.5;
  const py = o.pivot_y != null ? Number(o.pivot_y) : 0.5;
  const w = wbState.info ? wbState.info.width : 0;
  const h = wbState.info ? wbState.info.height : 0;
  document.getElementById("wbPivotLabel").textContent = `Pivot: (${px.toFixed(2)}, ${py.toFixed(2)}) · Godot offset (${((0.5 - px) * w).toFixed(1)}, ${((0.5 - py) * h).toFixed(1)})`;
}

function drawWorkbenchCanvas() {
  const cv = document.getElementById("wbCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  if (wbState.bg === "light") {
    ctx.fillStyle = "#e8eef5";
    ctx.fillRect(0, 0, W, H);
  } else if (wbState.bg === "dark") {
    ctx.fillStyle = "#0a0d12";
    ctx.fillRect(0, 0, W, H);
  } else {
    const sz = 20;
    for (let y = 0; y < H; y += sz) {
      for (let x = 0; x < W; x += sz) {
        ctx.fillStyle = ((x / sz + y / sz) % 2 === 0) ? "#232c3b" : "#161c27";
        ctx.fillRect(x, y, sz, sz);
      }
    }
  }

  const orig = wbState.origImg;
  const prev = (wbState.pxDraftDirty && wbState.pxCanvas) ? wbState.pxCanvas : (wbState.prevImg || orig);
  if (!orig && !prev) {
    ctx.fillStyle = "#8a99ad";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Select an asset above or click Refine on any Library / Kit card", W / 2, H / 2);
    return;
  }
  const refIm = prev || orig;
  const pad = 28;
  const avail = W - pad * 2;
  const baseScale = Math.min(avail / refIm.width, avail / refIm.height) * Number(wbState.zoom || 1);
  const dw = refIm.width * baseScale;
  const dh = refIm.height * baseScale;
  const dx = (W - dw) / 2 + Number(wbState.panX || 0);
  const dy = (H - dh) / 2 + Number(wbState.panY || 0);
  const splitX = dx + dw * (Number(wbState.splitPct || 50) / 100);
  const isPaintTool = wbState.tool === "erase" || wbState.tool === "ai_mask" || wbState.tool.startsWith("pixel_");
  const showSplit = !isPaintTool || !!wbState.stagedEdit;

  const showGrid = !!document.getElementById("wbPxGridChk")?.checked;
  const showOnion = !!document.getElementById("wbOnionSkinChk")?.checked;
  ctx.imageSmoothingEnabled = !(wbState.ops.pixel_snap_grid > 0 || wbState.tool.startsWith("pixel_") || Number(wbState.zoom || 1) >= 4 || showGrid);

  if (showOnion && wbState.prevFrameImg) {
    ctx.save();
    ctx.globalAlpha = 0.28;
    ctx.drawImage(wbState.prevFrameImg, dx, dy, dw, dh);
    ctx.restore();
  }

  const tileSrc = prev || orig;
  if (document.getElementById("wbPxTileModeChk")?.checked && tileSrc) {
    ctx.save();
    ctx.globalAlpha = 0.55;
    for (let ty = -1; ty <= 1; ty++) {
      for (let tx = -1; tx <= 1; tx++) {
        if (tx === 0 && ty === 0) continue;
        ctx.drawImage(tileSrc, dx + tx * dw, dy + ty * dh, dw, dh);
      }
    }
    ctx.restore();
  }

  if (showSplit) {
    if (orig) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitX, H);
      ctx.clip();
      ctx.drawImage(orig, dx, dy, dw, dh);
      ctx.restore();
    }
    if (prev) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitX, 0, W - splitX, H);
      ctx.clip();
      ctx.drawImage(prev, dx, dy, dw, dh);
      ctx.restore();
    }
  } else if (prev || orig) {
    ctx.drawImage(prev || orig, dx, dy, dw, dh);
  }

  // Pixel grid overlay when enabled
  if (showGrid && refIm.width > 0 && refIm.height > 0) {
    const pxStepX = Math.max(1, Math.ceil(refIm.width / 96));
    const pxStepY = Math.max(1, Math.ceil(refIm.height / 96));
    const cellW = dw / refIm.width;
    const cellH = dh / refIm.height;
    ctx.save();
    ctx.strokeStyle = "rgba(148,163,184,0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x <= refIm.width; x += pxStepX) {
      const gx = dx + x * cellW;
      ctx.moveTo(gx, dy);
      ctx.lineTo(gx, dy + dh);
    }
    for (let y = 0; y <= refIm.height; y += pxStepY) {
      const gy = dy + y * cellH;
      ctx.moveTo(dx, gy);
      ctx.lineTo(dx + dw, gy);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Live Line / Rect / Ellipse shape draft preview
  if (wbState.pxShapeStart && wbState.pxShapeCur && refIm.width > 0) {
    const cellW = dw / refIm.width;
    const cellH = dh / refIm.height;
    const [sx, sy] = wbState.pxShapeStart;
    const [ex, ey] = wbState.pxShapeCur;
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    if (wbState.tool === "pixel_rect") {
      const x0 = dx + Math.min(sx, ex) * cellW;
      const y0 = dy + Math.min(sy, ey) * cellH;
      const rw = (Math.abs(ex - sx) + 1) * cellW;
      const rh = (Math.abs(ey - sy) + 1) * cellH;
      ctx.strokeRect(x0, y0, rw, rh);
    } else if (wbState.tool === "pixel_ellipse") {
      ctx.beginPath();
      ctx.ellipse(
        dx + (sx + 0.5) * cellW,
        dy + (sy + 0.5) * cellH,
        Math.max(cellW * 0.5, Math.abs(ex - sx) * cellW),
        Math.max(cellH * 0.5, Math.abs(ey - sy) * cellH),
        0, 0, Math.PI * 2,
      );
      ctx.stroke();
    } else if (wbState.tool === "pixel_line") {
      ctx.beginPath();
      ctx.moveTo(dx + (sx + 0.5) * cellW, dy + (sy + 0.5) * cellH);
      ctx.lineTo(dx + (ex + 0.5) * cellW, dy + (ey + 0.5) * cellH);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Marquee floating pixels + selection box
  if (wbState.pxMarquee && refIm.width > 0) {
    const cellW = dw / refIm.width;
    const cellH = dh / refIm.height;
    const m = wbState.pxMarquee;
    if (wbState.pxMarqueeFloat && wbState.pxMarqueeFloat.canvas) {
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(
        wbState.pxMarqueeFloat.canvas,
        dx + m.x0 * cellW,
        dy + m.y0 * cellH,
        (m.x1 - m.x0 + 1) * cellW,
        (m.y1 - m.y0 + 1) * cellH,
      );
      ctx.restore();
    }
    ctx.save();
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(dx + m.x0 * cellW, dy + m.y0 * cellH, (m.x1 - m.x0 + 1) * cellW, (m.y1 - m.y0 + 1) * cellH);
    ctx.restore();
  }

  // Symmetry axis guide lines
  const symXOn = !!document.getElementById("wbPxSymXChk")?.checked;
  const symYOn = !!document.getElementById("wbPxSymYChk")?.checked;
  if ((symXOn || symYOn) && refIm.width > 0 && refIm.height > 0) {
    ctx.save();
    ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    if (symXOn) {
      const rawAx = document.getElementById("wbPxSymAxisX")?.value;
      const axPos = (rawAx !== "" && rawAx != null && !Number.isNaN(Number(rawAx)))
        ? ((Math.max(0, Math.min(refIm.width - 1, Math.round(Number(rawAx)))) + 0.5) / refIm.width)
        : 0.5;
      const lx = dx + axPos * dw;
      ctx.beginPath();
      ctx.moveTo(lx, dy);
      ctx.lineTo(lx, dy + dh);
      ctx.stroke();
    }
    if (symYOn) {
      const ly = dy + dh * 0.5;
      ctx.beginPath();
      ctx.moveTo(dx, ly);
      ctx.lineTo(dx + dw, ly);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Split divider line & labels (when Before/After split active)
  if (showSplit) {
    ctx.strokeStyle = "rgba(56,189,248,0.85)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(splitX, dy);
    ctx.lineTo(splitX, dy + dh);
    ctx.stroke();
    ctx.fillStyle = "rgba(10,13,18,0.75)";
    ctx.fillRect(dx + 6, dy + 6, 52, 18);
    ctx.fillRect(dx + dw - 52, dy + 6, 46, 18);
    ctx.fillStyle = "#dbeafe";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Before", dx + 12, dy + 19);
    ctx.fillText("After", dx + dw - 44, dy + 19);
  }

  // Hover cursor outline for active brush / pixel tool
  if (wbState.hoverPt && refIm.width > 0) {
    const pt = wbState.hoverPt;
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 1.25;
    if (wbState.tool === "erase" || wbState.tool === "ai_mask") {
      const rad = Math.max(0.01, Math.min(0.2, Number(document.getElementById("wbBrushSize")?.value || 5) / 100));
      const rr = Math.max(3, rad * Math.min(dw, dh));
      ctx.beginPath();
      ctx.arc(dx + pt.nx * dw, dy + pt.ny * dh, rr, 0, Math.PI * 2);
      ctx.stroke();
    } else if (wbState.tool.startsWith("pixel_")) {
      const sz = (wbState.tool === "pixel_draw" || wbState.tool === "pixel_erase" || wbState.tool === "pixel_dither")
        ? Number(document.getElementById("wbPxSizeSel")?.value || 1)
        : 1;
      const cellW = dw / refIm.width;
      const cellH = dh / refIm.height;
      const r0 = -(Math.floor(sz / 2));
      ctx.strokeRect(dx + (pt.ix + r0) * cellW, dy + (pt.iy + r0) * cellH, sz * cellW, sz * cellH);
    }
    ctx.restore();
  }

  // AI mask brush translucent overlay
  if (wbState.maskStrokes && wbState.maskStrokes.length) {
    const minDim = Math.max(1, Math.min(dw, dh));
    ctx.save();
    ctx.fillStyle = "rgba(236, 72, 153, 0.42)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
    ctx.lineWidth = 1.5;
    for (const ms of wbState.maskStrokes) {
      const mx = dx + ms.x * dw;
      const my = dy + ms.y * dh;
      const mr = Math.max(3, ms.r * minDim);
      ctx.beginPath();
      ctx.arc(mx, my, mr, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  // Timeline Hitbox/Hurtbox/Anchor overlay for current frame (Slice 65)
  const curFidx = wbState.frameIdx || 0;
  const tlBoxes = (wbState.timeline && Array.isArray(wbState.timeline.boxes))
    ? wbState.timeline.boxes.filter(b => Number(b.frame_index) === curFidx)
    : [];
  for (const b of tlBoxes) {
    const kind = String(b.kind || "hitbox");
    const strokeCol = kind === "hurtbox" ? "rgba(56, 217, 232, 0.95)" : (kind === "anchor" ? "rgba(246, 196, 69, 0.95)" : "rgba(255, 82, 82, 0.95)");
    const fillCol = kind === "hurtbox" ? "rgba(56, 217, 232, 0.16)" : (kind === "anchor" ? "rgba(246, 196, 69, 0.18)" : "rgba(255, 82, 82, 0.16)");
    const rx = dx + Number(b.x || 0) * dw;
    const ry = dy + Number(b.y || 0) * dh;
    const rw = Number(b.w || 0.2) * dw;
    const rh = Number(b.h || 0.2) * dh;
    ctx.save();
    ctx.fillStyle = fillCol;
    ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 2;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.fillStyle = strokeCol;
    ctx.font = "bold 10px sans-serif";
    ctx.fillText(kind.toUpperCase(), rx + 4, Math.max(ry + 11, ry + 11));
    ctx.restore();
  }

  // Pivot crosshair overlay
  const px = wbState.ops.pivot_x != null ? Number(wbState.ops.pivot_x) : 0.5;
  const py = wbState.ops.pivot_y != null ? Number(wbState.ops.pivot_y) : 0.5;
  const cx = dx + px * dw;
  const cy = dy + py * dh;
  ctx.strokeStyle = "#fbbf24";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx - 10, cy); ctx.lineTo(cx + 10, cy);
  ctx.moveTo(cx, cy - 10); ctx.lineTo(cx, cy + 10);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, 4, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.stroke();

  wbState._drawRect = { dx, dy, dw, dh };

  // 1x Native PiP preview canvas
  const pipCv = document.getElementById("wbPipCanvas");
  if (pipCv && (prev || orig)) {
    const pctx = pipCv.getContext("2d");
    const pw = pipCv.width, ph = pipCv.height;
    const srcIm = prev || orig;
    pctx.clearRect(0, 0, pw, ph);
    pctx.imageSmoothingEnabled = false;
    const sc = Math.min(pw / Math.max(1, srcIm.width), ph / Math.max(1, srcIm.height));
    const iw = srcIm.width * sc, ih = srcIm.height * sc;
    pctx.drawImage(srcIm, (pw - iw) * 0.5, (ph - ih) * 0.5, iw, ih);
  }
}

function renderWbFrameStrip() {
  const card = document.getElementById("wbAnimCard");
  const info = wbState.info;
  if (!info || !info.is_sequence) {
    card.style.display = "none";
    return;
  }
  card.style.display = "";
  const drops = new Set(wbState.ops.drop_frames || []);
  const thumbs = info.frame_thumbs_b64 || [];
  const tl = wbState.timeline || {};
  const durs = tl.frame_durations || {};
  const cues = Array.isArray(tl.audio_cues) ? tl.audio_cues : [];
  const boxes = Array.isArray(tl.boxes) ? tl.boxes : [];
  document.getElementById("wbFrameStrip").innerHTML = thumbs.map((b64, i) => {
    const isDrop = drops.has(i);
    const isCur = wbState.frameIdx === i;
    const fCues = cues.filter(c => Number(c.frame_index) === i).length;
    const fBoxes = boxes.filter(b => Number(b.frame_index) === i).length;
    const hold = Number(durs[String(i)] || 1);
    const badges = [
      Math.abs(hold - 1) > 0.01 ? `${hold}x` : "",
      fCues ? `♪${fCues}` : "",
      fBoxes ? `□${fBoxes}` : "",
    ].filter(Boolean).join(" ");
    return `
      <div style="display:flex;flex-direction:column;align-items:center;gap:3px;padding:4px;border-radius:7px;border:1px solid ${isCur ? "var(--accent)" : "var(--line)"};opacity:${isDrop ? "0.35" : "1"}">
        <img src="data:image/png;base64,${b64}" data-wb-frame="${i}" style="width:46px;height:46px;object-fit:contain;cursor:pointer;background:#0a0d12;border-radius:4px">
        ${badges ? `<span style="font-size:9px;color:var(--accent)">${esc(badges)}</span>` : ""}
        <button type="button" class="btn btn-sm" data-wb-drop="${i}" style="padding:1px 6px;font-size:10px">${isDrop ? "Restore" : `#${i + 1} ×`}</button>
      </div>
    `;
  }).join("");
}

function syncWbHistoryUi(info) {
  const undoBtn = document.getElementById("wbUndoBtn");
  const redoBtn = document.getElementById("wbRedoBtn");
  const badge = document.getElementById("wbVersionBadge");
  const sel = document.getElementById("wbVersionSelect");
  const vers = (info && Array.isArray(info.versions)) ? info.versions : [];
  const total = Number((info && info.total_versions) ?? vers.length ?? 0);
  const curIdx = Number((info && info.version_cursor) ?? -1);
  if (undoBtn) undoBtn.disabled = !(info && info.can_undo);
  if (redoBtn) redoBtn.disabled = !(info && info.can_redo);
  if (badge) badge.textContent = total > 0 ? `v${curIdx + 1}/${total}` : "v0/0";
  if (sel) {
    if (!vers.length) {
      sel.innerHTML = `<option value="">Original (unmodified)</option>`;
      sel.disabled = true;
    } else {
      sel.innerHTML = vers.map(v => `<option value="${esc(v.version_id)}">${esc(v.version_id)} · ${esc(v.label || v.action || "")}</option>`).join("");
      sel.value = info.current_version_id || vers[vers.length - 1].version_id;
      sel.disabled = false;
    }
  }
}

function _resetPxCanvasFromImg(im) {
  wbState.pxDraftDirty = false;
  wbState.pxShapeStart = null;
  wbState.pxShapeCur = null;
  if (!im) { wbState.pxCanvas = null; return; }
  const off = document.createElement("canvas");
  off.width = Math.max(1, im.width);
  off.height = Math.max(1, im.height);
  const octx = off.getContext("2d");
  octx.imageSmoothingEnabled = false;
  octx.clearRect(0, 0, off.width, off.height);
  octx.drawImage(im, 0, 0);
  wbState.pxCanvas = off;
  if (typeof window.wbInitLayersFromCanvas === "function") window.wbInitLayersFromCanvas(off);
}

function _constrainPxShapeEnd(tool, start, end, shift) {
  if (!shift || !start || !end) return end;
  const [x0, y0] = start;
  const [x1, y1] = end;
  const dx = x1 - x0;
  const dy = y1 - y0;
  if (tool === "pixel_line") {
    const adx = Math.abs(dx), ady = Math.abs(dy);
    if (adx > ady * 2) return [x1, y0];
    if (ady > adx * 2) return [x0, y1];
    const s = Math.max(adx, ady);
    return [x0 + (dx >= 0 ? s : -s), y0 + (dy >= 0 ? s : -s)];
  }
  const s = Math.max(Math.abs(dx), Math.abs(dy));
  return [x0 + (dx >= 0 ? s : -s), y0 + (dy >= 0 ? s : -s)];
}

async function loadWbPalette() {
  const swEl = document.getElementById("wbPaletteSwatches");
  const cntEl = document.getElementById("wbPaletteCount");
  if (!wbState.target || !swEl) return;
  const qs = new URLSearchParams({ ...wbState.target, frame_index: String(wbState.frameIdx || 0), max_colors: "24" });
  try {
    const r = await fetch(`/api/workbench/palette?${qs.toString()}`);
    if (!r.ok) return;
    const d = await r.json();
    const pal = d.palette || {};
    const cols = pal.colors || [];
    wbState.paletteColors = cols;
    if (cntEl) cntEl.textContent = `${pal.unique_colors ?? cols.length} colors`;
    swEl.innerHTML = cols.map(c =>
      `<button type="button" data-swatch-hex="${esc(c.hex)}" title="${esc(c.hex)} (${c.pct}%)" style="width:22px;height:22px;border-radius:5px;border:1px solid rgba(255,255,255,0.28);background:${esc(c.hex)};cursor:pointer"></button>`
    ).join("");
  } catch (_) {}
}

function _formatWbQaSummary(qa) {
  if (!qa || typeof qa !== "object") return "No QA telemetry";
  const score = qa.qa_score != null ? `QA ${qa.qa_score}/100` : "QA checked";
  const grade = qa.qa_grade ? ` (${qa.qa_grade})` : "";
  const flags = Array.isArray(qa.qa_flags) && qa.qa_flags.length ? ` · ${qa.qa_flags.slice(0, 4).join(", ")}` : "";
  return `${score}${grade}${flags}`;
}

async function applyWbVersionState(info, toastMsg) {
  wbState.info = info;
  wbState.ops = {
    ...(info.saved_ops || wbState.ops),
    pivot_x: info.pivot_x != null ? info.pivot_x : 0.5,
    pivot_y: info.pivot_y != null ? info.pivot_y : 0.5,
    fps: info.fps,
    loop: info.loop,
  };
  wbState.origImg = await _loadB64Image(info.original_png_b64);
  wbState.prevImg = await _loadB64Image(info.current_png_b64);
  _resetPxCanvasFromImg(wbState.prevImg || wbState.origImg);
  document.getElementById("wbTargetBadge").textContent = `${info.label} (${info.width}×${info.height})`;
  document.getElementById("wbRevertBtn").disabled = !info.can_revert;
  document.getElementById("wbQaDelta").textContent = info.qa
    ? `Version ${info.current_version_id || "current"} · ${_formatWbQaSummary(info.qa)}`
    : `Version ${info.current_version_id || "original"} · ${info.width}×${info.height}`;
  syncWbUiFromOps();
  syncWbHistoryUi(info);
  await _loadWbOnionFrame(info, wbState.frameIdx || 0);
  renderWbFrameStrip();
  drawWorkbenchCanvas();
  loadWbPalette();
  loadWbMaterials();
  if (toastMsg) showToast(toastMsg, "ok");
}

async function openWorkbenchTarget(target) {
  wbState.stagedEdit = null;
  wbState.maskStrokes = [];
  const sbox = document.getElementById("wbStagedBox");
  if (sbox) sbox.style.display = "none";
  wbState.target = {
    target_type: target.target_type,
    source_id: target.source_id,
    item_id: target.item_id || "",
  };
  setActiveView("workbench");
  document.getElementById("wbTargetTypeSel").value = wbState.target.target_type;
  populateWorkbenchSourceOptions();
  document.getElementById("wbSourceSel").value = wbState.target.source_id;
  populateWorkbenchItemOptions();
  if (wbState.target.item_id) document.getElementById("wbItemSel").value = wbState.target.item_id;

  const qs = new URLSearchParams({ ...wbState.target, frame_index: String(wbState.frameIdx || 0) });
  const r = await fetch(`/api/workbench/inspect?${qs.toString()}`);
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  wbState.info = info;
  wbState.ops = {
    ...info.saved_ops,
    pivot_x: info.pivot_x != null ? info.pivot_x : 0.5,
    pivot_y: info.pivot_y != null ? info.pivot_y : 0.5,
    fps: info.fps,
    loop: info.loop,
  };
  wbState.origImg = await _loadB64Image(info.original_png_b64);
  wbState.prevImg = await _loadB64Image(info.current_png_b64);
  _resetPxCanvasFromImg(wbState.prevImg || wbState.origImg);
  document.getElementById("wbTargetBadge").textContent = `${info.label} (${info.width}×${info.height})`;
  document.getElementById("wbRevertBtn").disabled = !info.can_revert;
  document.getElementById("wbQaDelta").textContent = info.qa ? _formatWbQaSummary(info.qa) : `Loaded ${info.width}×${info.height} · ${info.can_revert ? "Refined backup active" : "Original untouched"}`;
  syncWbUiFromOps();
  syncWbHistoryUi(info);
  await _loadWbOnionFrame(info, wbState.frameIdx || 0);
  await loadWbTimeline();
  renderWbFrameStrip();
  drawWorkbenchCanvas();
  loadWbPalette();
  loadWbMaterials();
}

async function loadSelectedWorkbenchTarget() {
  const target = {
    target_type: document.getElementById("wbTargetTypeSel").value,
    source_id: document.getElementById("wbSourceSel").value,
    item_id: document.getElementById("wbItemSel").value,
  };
  if (!target.source_id || !target.item_id) return;
  wbState.frameIdx = 0;
  await openWorkbenchTarget(target);
}

async function previewWorkbench() {
  if (!wbState.target) return;
  const r = await fetch("/api/workbench/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target, ops: wbState.ops, frameIndex: wbState.frameIdx }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  wbState.origImg = await _loadB64Image(res.original_png_b64);
  wbState.prevImg = await _loadB64Image(res.preview_png_b64);
  document.getElementById("wbQaDelta").textContent = `Live Preview · ${res.width}×${res.height} · FG ${res.foreground_pct}% · ${res.frame_count} frame(s)`;
  drawWorkbenchCanvas();
}

function scheduleWorkbenchPreview() {
  syncWbUiFromOps();
  drawWorkbenchCanvas();
  if (wbState.previewTimer) clearTimeout(wbState.previewTimer);
  wbState.previewTimer = setTimeout(previewWorkbench, 120);
}

document.addEventListener("click", (e) => {
  const wbBtn = e.target.closest("[data-wb-type]");
  if (wbBtn) {
    wbState.frameIdx = 0;
    openWorkbenchTarget({
      target_type: wbBtn.dataset.wbType,
      source_id: wbBtn.dataset.wbSource,
      item_id: wbBtn.dataset.wbItem || "",
    });
  }
});

document.getElementById("vfxRefineBtn").onclick = () => {
  const kit = getSelectedVfxKit();
  if (!kit) return;
  wbState.frameIdx = 0;
  openWorkbenchTarget({ target_type: "vfx_kit", source_id: kit.id, item_id: kit.id });
};
document.getElementById("wbTargetTypeSel").onchange = populateWorkbenchSourceOptions;
document.getElementById("wbSourceSel").onchange = populateWorkbenchItemOptions;
document.getElementById("wbLoadTargetBtn").onclick = loadSelectedWorkbenchTarget;
document.getElementById("wbPreviewBtn").onclick = previewWorkbench;
document.getElementById("wbApplyBtn").onclick = async () => {
  if (!wbState.target) return;
  if (wbState.pxDraftDirty && wbState.pxCanvas) {
    const rp = await fetch("/api/workbench/pixel_edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target: wbState.target,
        frameIndex: wbState.frameIdx || 0,
        applyAllFrames: !!document.getElementById("wbPxAllFramesChk")?.checked,
        canvasPngB64: wbState.pxCanvas.toDataURL("image/png"),
      }),
    });
    if (!rp.ok) { showToast(await rp.text(), "err"); return; }
    const pInfo = await rp.json();
    await applyWbVersionState(pInfo, "Auto-committed pixel draft before Apply & Save");
  }
  const r = await fetch("/api/workbench/apply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target, ops: wbState.ops }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  await applyWbVersionState(info, `Applied refinements (${info.current_version_id || "saved"})`);
};
document.getElementById("wbUndoBtn").onclick = async () => {
  if (!wbState.target) return;
  const r = await fetch("/api/workbench/undo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  await applyWbVersionState(info, info.undone ? `Undid to ${info.current_version_id}` : "Nothing to undo");
};
document.getElementById("wbRedoBtn").onclick = async () => {
  if (!wbState.target) return;
  const r = await fetch("/api/workbench/redo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  await applyWbVersionState(info, info.redone ? `Redid to ${info.current_version_id}` : "Nothing to redo");
};
document.getElementById("wbVersionSelect").onchange = async (e) => {
  const vid = e.target.value;
  if (!wbState.target || !vid) return;
  const r = await fetch("/api/workbench/restore_version", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target, versionId: vid }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  await applyWbVersionState(info, `Restored version ${info.current_version_id}`);
};
document.getElementById("wbRevertBtn").onclick = async () => {
  if (!wbState.target) return;
  const r = await fetch("/api/workbench/revert", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  wbState.frameIdx = 0;
  await openWorkbenchTarget(wbState.target);
  showToast(`Reverted ${info.label} back to original`, "ok");
};

document.getElementById("wbToolSeg").addEventListener("click", (e) => {
  const b = e.target.closest("[data-wbtool]");
  if (!b) return;
  wbState.tool = b.dataset.wbtool;
  document.querySelectorAll("#wbToolSeg button").forEach(x => x.classList.toggle("active", x === b));
  drawWorkbenchCanvas();
});
document.getElementById("wbBgSeg").addEventListener("click", (e) => {
  const b = e.target.closest("[data-wbbg]");
  if (!b) return;
  wbState.bg = b.dataset.wbbg;
  document.querySelectorAll("#wbBgSeg button").forEach(x => x.classList.toggle("active", x === b));
  drawWorkbenchCanvas();
});
document.getElementById("wbZoomSel").onchange = (e) => { wbState.zoom = Number(e.target.value || 1); drawWorkbenchCanvas(); };
const _wbResetViewBtn = document.getElementById("wbResetViewBtn");
if (_wbResetViewBtn) {
  _wbResetViewBtn.onclick = () => {
    wbState.zoom = 1;
    wbState.panX = 0;
    wbState.panY = 0;
    document.getElementById("wbZoomSel").value = "1";
    drawWorkbenchCanvas();
  };
}
document.getElementById("wbSplitRange").oninput = (e) => {
  wbState.splitPct = Number(e.target.value || 50);
  document.getElementById("wbSplitLabel").textContent = `${wbState.splitPct}%`;
  drawWorkbenchCanvas();
};
document.getElementById("wbPivotBottomBtn").onclick = () => { wbState.ops.pivot_x = 0.5; wbState.ops.pivot_y = 1.0; syncWbUiFromOps(); drawWorkbenchCanvas(); };
document.getElementById("wbPivotCenterBtn").onclick = () => { wbState.ops.pivot_x = 0.5; wbState.ops.pivot_y = 0.5; syncWbUiFromOps(); drawWorkbenchCanvas(); };
document.getElementById("wbClearStrokesBtn").onclick = () => { wbState.ops.erase_strokes = []; scheduleWorkbenchPreview(); };
document.getElementById("wbClearMaskBtn").onclick = () => { wbState.maskStrokes = []; syncWbUiFromOps(); drawWorkbenchCanvas(); };

document.getElementById("wbInpaintPreviewBtn").onclick = async () => {
  if (!wbState.target) { showToast("Load an asset first", "err"); return; }
  const prompt = document.getElementById("wbInpaintPrompt").value.trim();
  if (!prompt) { showToast("Describe what to change inside the mask", "err"); return; }
  if (!wbState.maskStrokes.length) { showToast("Paint at least one AI Mask Brush stroke first", "err"); return; }
  const statusEl = document.getElementById("wbInpaintStatus");
  statusEl.textContent = "Running local Qwen-Image-Edit masked inpaint on GPU...";
  const payload = {
    target: wbState.target,
    prompt,
    maskStrokes: wbState.maskStrokes,
    frameIndex: wbState.frameIdx || 0,
    denoise: Number(document.getElementById("wbInpaintDenoise").value || 0.92),
    featherPx: Number(document.getElementById("wbInpaintFeather").value || 6),
    tier: document.getElementById("wbInpaintTier").value,
    seed: Number(document.getElementById("wbInpaintSeed").value || 31101),
    waitForGpuS: 30,
  };
  const r = await fetch("/api/workbench/inpaint/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    const errTxt = await r.text();
    statusEl.textContent = `Error: ${errTxt}`;
    showToast(errTxt, "err");
    return;
  }
  const d = await r.json();
  wbState.stagedEdit = d;
  document.getElementById("wbStagedBeforeImg").src = `data:image/png;base64,${d.before_png_b64}`;
  document.getElementById("wbStagedAfterImg").src = `data:image/png;base64,${d.after_png_b64}`;
  const pm = d.preservation_metrics || {};
  document.getElementById("wbStagedMetrics").textContent =
    `Edit ${d.edit_id} · ${d.wall_s}s · Mask ${pm.mask_coverage_pct ?? "?"}% · Outside-mask pixels changed: ${pm.outside_mask_pixels_changed ?? 0} (bit-identical preservation)`;
  document.getElementById("wbStagedBox").style.display = "";
  statusEl.textContent = "Staged AI edit ready — review Before/After and Approve or Discard.";
  wbState.prevImg = await _loadB64Image(d.after_png_b64);
  drawWorkbenchCanvas();
};

document.getElementById("wbInpaintApplyBtn").onclick = async () => {
  if (!wbState.stagedEdit) return;
  const r = await fetch("/api/workbench/inpaint/apply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ editId: wbState.stagedEdit.edit_id }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  wbState.stagedEdit = null;
  wbState.maskStrokes = [];
  document.getElementById("wbStagedBox").style.display = "none";
  document.getElementById("wbInpaintStatus").textContent = "Applied AI edit (backup preserved for Revert Original).";
  await openWorkbenchTarget(wbState.target);
  showToast(`Applied AI edit to ${info.label}`, "ok");
};

document.getElementById("wbInpaintDiscardBtn").onclick = async () => {
  if (!wbState.stagedEdit) return;
  await fetch("/api/workbench/inpaint/discard", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ editId: wbState.stagedEdit.edit_id }),
  });
  wbState.stagedEdit = null;
  document.getElementById("wbStagedBox").style.display = "none";
  document.getElementById("wbInpaintStatus").textContent = "Staged edit discarded.";
  await previewWorkbench();
};

[
  ["wbErodeRange", "alpha_erode_px", Number],
  ["wbCutoffRange", "alpha_threshold", Number],
  ["wbDefringeRange", "defringe_strength", Number],
  ["wbHueRange", "hue_shift", Number],
  ["wbSatRange", "saturation", Number],
  ["wbBrightRange", "brightness", Number],
  ["wbContrastRange", "contrast", Number],
  ["wbGammaRange", "gamma", Number],
  ["wbShadowsRange", "shadows", Number],
  ["wbHighlightsRange", "highlights", Number],
  ["wbTempRange", "temperature", Number],
  ["wbSharpenRange", "sharpen", Number],
  ["wbPixelGridSel", "pixel_snap_grid", Number],
  ["wbPaletteSel", "palette_colors", Number],
  ["wbOutlinePx", "outline_px", Number],
  ["wbOutlineMode", "outline_mode", String],
  ["wbOutlineColor", "outline_color", String],
  ["wbTrimStartInput", "trim_start", Number],
  ["wbTrimEndInput", "trim_end", Number],
  ["wbFpsInput", "fps", Number],
].forEach(([elId, key, cast]) => {
  document.getElementById(elId).addEventListener("input", (e) => {
    wbState.ops[key] = cast(e.target.value);
    scheduleWorkbenchPreview();
  });
});
document.getElementById("wbAutoCenterChk").onchange = (e) => { wbState.ops.auto_center_trim = e.target.checked; scheduleWorkbenchPreview(); };
document.getElementById("wbLoopChk").onchange = (e) => { wbState.ops.loop = e.target.checked; };

document.getElementById("wbFrameStrip").addEventListener("click", async (e) => {
  const dropBtn = e.target.closest("[data-wb-drop]");
  if (dropBtn) {
    const idx = Number(dropBtn.dataset.wbDrop);
    const cur = new Set(wbState.ops.drop_frames || []);
    if (cur.has(idx)) cur.delete(idx); else cur.add(idx);
    wbState.ops.drop_frames = [...cur].sort((a, b) => a - b);
    renderWbFrameStrip();
    scheduleWorkbenchPreview();
    return;
  }
  const thumb = e.target.closest("[data-wb-frame]");
  if (thumb) {
    wbState.frameIdx = Number(thumb.dataset.wbFrame);
    await _loadWbOnionFrame(wbState.info, wbState.frameIdx);
    renderWbFrameStrip();
    renderWbTimelineControls();
    previewWorkbench();
  }
});

const _WB_TIMELINE_TARGETS = new Set(["job_animation", "vfx_kit", "directional_clip"]);

function _populateWbCueTakes() {
  const kitSel = document.getElementById("wbCueKitSel");
  const takeSel = document.getElementById("wbCueTakeSel");
  if (!kitSel || !takeSel) return;
  const kid = kitSel.value || "";
  const kit = (state.audioKits || []).find(k => k.id === kid);
  const takes = kit && Array.isArray(kit.takes) ? kit.takes : [];
  if (!takes.length) {
    takeSel.innerHTML = `<option value="">-- First / Default Take --</option>`;
    return;
  }
  const prev = takeSel.value;
  takeSel.innerHTML = takes.map(t =>
    `<option value="${esc(t.take_id)}">${esc(t.name || t.cue_id || t.take_id)} · Take ${esc(t.variant)}</option>`
  ).join("");
  if (prev && takes.some(t => t.take_id === prev)) takeSel.value = prev;
}

function renderWbTimelineControls() {
  const sec = document.getElementById("wbTimelineSection");
  if (!sec) return;
  const ttype = (wbState.target && wbState.target.target_type) || "";
  if (!wbState.info || !wbState.info.is_sequence || !_WB_TIMELINE_TARGETS.has(ttype)) {
    sec.style.display = "none";
    return;
  }
  sec.style.display = "";
  const tl = wbState.timeline || { fps: 12, loop: true, frame_durations: {}, audio_cues: [], boxes: [] };
  const fidx = wbState.frameIdx || 0;
  const badge = document.getElementById("wbTlFrameBadge");
  if (badge) badge.textContent = `Frame ${fidx + 1}`;
  const holdEl = document.getElementById("wbFrameHoldInput");
  if (holdEl) {
    const holdVal = (tl.frame_durations || {})[String(fidx)];
    holdEl.value = holdVal != null ? String(holdVal) : "1";
  }

  const kitSel = document.getElementById("wbCueKitSel");
  if (kitSel) {
    const prevKit = kitSel.value;
    const kits = (state.audioKits || []).filter(k => k.status === "ready" || (k.takes || []).length > 0);
    if (!kits.length) {
      kitSel.innerHTML = `<option value="">(Generate an Audio Kit first)</option>`;
    } else {
      kitSel.innerHTML = kits.map(k =>
        `<option value="${esc(k.id)}">${esc(k.name || k.id)} (${esc(k.category || "sfx")})</option>`
      ).join("");
      if (prevKit && kits.some(k => k.id === prevKit)) kitSel.value = prevKit;
    }
    _populateWbCueTakes();
  }

  const listEl = document.getElementById("wbTimelineEventsList");
  if (listEl) {
    const rows = [];
    for (const c of (tl.audio_cues || [])) {
      rows.push({
        frame: Number(c.frame_index || 0),
        html: `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;padding:3px 6px;border:1px solid var(--line);border-radius:5px">
          <span><button type="button" class="btn btn-sm" data-wb-jump-frame="${Number(c.frame_index || 0)}" style="padding:1px 5px;font-size:10px">F${Number(c.frame_index || 0) + 1}</button> ♪ <strong>${esc(c.label || c.audio_kit_id)}</strong> (${esc(c.volume_db ?? 0)} dB, pitch ${esc(c.pitch_min ?? 0.95)}–${esc(c.pitch_max ?? 1.05)}x)</span>
          <button type="button" class="btn btn-danger btn-sm" data-wb-del-cue="${esc(c.cue_id)}" style="padding:1px 6px;font-size:10px">×</button>
        </div>`,
      });
    }
    for (const b of (tl.boxes || [])) {
      rows.push({
        frame: Number(b.frame_index || 0),
        html: `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;padding:3px 6px;border:1px solid var(--line);border-radius:5px">
          <span><button type="button" class="btn btn-sm" data-wb-jump-frame="${Number(b.frame_index || 0)}" style="padding:1px 5px;font-size:10px">F${Number(b.frame_index || 0) + 1}</button> □ <strong>${esc(b.kind)}</strong> (${esc(b.x)}, ${esc(b.y)}, ${esc(b.w)}×${esc(b.h)})</span>
          <button type="button" class="btn btn-danger btn-sm" data-wb-del-box="${esc(b.box_id)}" style="padding:1px 6px;font-size:10px">×</button>
        </div>`,
      });
    }
    rows.sort((a, b) => a.frame - b.frame);
    listEl.innerHTML = rows.length
      ? rows.map(r => r.html).join("")
      : `<span class="field-hint">No frame audio cues or hitboxes yet. Select a frame thumbnail above and add a cue or box.</span>`;
  }
}
window.renderWbTimelineControls = renderWbTimelineControls;

async function loadWbTimeline() {
  wbState.timeline = { fps: 12, loop: true, frame_durations: {}, audio_cues: [], boxes: [] };
  const ttype = (wbState.target && wbState.target.target_type) || "";
  if (!wbState.info || !wbState.info.is_sequence || !_WB_TIMELINE_TARGETS.has(ttype)) {
    renderWbTimelineControls();
    return;
  }
  try {
    const qs = new URLSearchParams(wbState.target);
    const r = await fetch(`/api/timeline?${qs.toString()}`);
    if (r.ok) {
      const d = await r.json();
      if (d && d.timeline) wbState.timeline = d.timeline;
    }
  } catch (_) {}
  const statusEl = document.getElementById("wbTimelineStatus");
  if (statusEl) statusEl.textContent = "";
  renderWbTimelineControls();
}

async function saveWbTimeline(quiet = false) {
  if (!wbState.target || !_WB_TIMELINE_TARGETS.has(wbState.target.target_type || "")) return null;
  const payload = {
    target: wbState.target,
    ...(wbState.timeline || {}),
    fps: Number(wbState.ops.fps || wbState.timeline?.fps || 12),
    loop: wbState.ops.loop !== false,
  };
  const r = await fetch("/api/timeline", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return null; }
  const d = await r.json();
  wbState.timeline = d.timeline || wbState.timeline;
  renderWbFrameStrip();
  renderWbTimelineControls();
  const statusEl = document.getElementById("wbTimelineStatus");
  if (statusEl) {
    const cuesN = (wbState.timeline.audio_cues || []).length;
    const boxN = (wbState.timeline.boxes || []).length;
    statusEl.textContent = `Saved (${cuesN} cue(s), ${boxN} box(es))`;
  }
  if (!quiet) showToast("Saved animation timeline", "ok");
  return wbState.timeline;
}

function _playWbTimelineCuesForFrame(fidx) {
  const cues = ((wbState.timeline && wbState.timeline.audio_cues) || []).filter(c => Number(c.frame_index) === fidx);
  for (const cue of cues) {
    const kit = (state.audioKits || []).find(k => k.id === cue.audio_kit_id);
    if (!kit || !Array.isArray(kit.takes) || !kit.takes.length) continue;
    const take = kit.takes.find(t => t.take_id === cue.take_id) || kit.takes[0];
    if (!take || !take.play_url) continue;
    const ver = encodeURIComponent(kit.updated_at || "0");
    try {
      const a = new Audio(`${take.play_url}?v=${ver}`);
      const gain = Math.pow(10, Number(cue.volume_db || 0) / 20);
      a.volume = Math.max(0, Math.min(1, gain));
      const pmin = Number(cue.pitch_min ?? 0.95);
      const pmax = Number(cue.pitch_max ?? 1.05);
      a.playbackRate = Math.max(0.5, Math.min(2.0, pmin + Math.random() * Math.max(0, pmax - pmin)));
      const list = (wbState.activeCueAudios = wbState.activeCueAudios || []);
      const cleanup = () => {
        const i = list.indexOf(a);
        if (i >= 0) list.splice(i, 1);
      };
      a.addEventListener("ended", cleanup);
      a.addEventListener("error", cleanup);
      list.push(a);
      a.play()?.catch(cleanup);
    } catch (_) {}
  }
}

document.getElementById("wbCueKitSel")?.addEventListener("change", _populateWbCueTakes);

document.getElementById("wbFrameHoldInput")?.addEventListener("change", () => {
  if (!wbState.timeline) wbState.timeline = { fps: 12, loop: true, frame_durations: {}, audio_cues: [], boxes: [] };
  const val = Math.max(0.25, Math.min(8, Number(document.getElementById("wbFrameHoldInput")?.value || 1)));
  const key = String(wbState.frameIdx || 0);
  if (!wbState.timeline.frame_durations) wbState.timeline.frame_durations = {};
  if (Math.abs(val - 1.0) <= 0.001) delete wbState.timeline.frame_durations[key];
  else wbState.timeline.frame_durations[key] = Number(val.toFixed(2));
  renderWbFrameStrip();
  const statusEl = document.getElementById("wbTimelineStatus");
  if (statusEl) statusEl.textContent = "Unsaved hold timing (click Save Timeline)";
});

document.getElementById("wbAddCueBtn")?.addEventListener("click", () => {
  const kid = document.getElementById("wbCueKitSel")?.value || "";
  if (!kid) { showToast("Generate and select an Audio Kit first", "warn"); return; }
  const tid = document.getElementById("wbCueTakeSel")?.value || "";
  const kit = (state.audioKits || []).find(k => k.id === kid);
  const take = kit && (kit.takes || []).find(t => t.take_id === tid);
  const label = (take && (take.name || take.cue_id)) || (kit && kit.name) || kid;
  const fidx = wbState.frameIdx || 0;
  if (!wbState.timeline) wbState.timeline = { fps: 12, loop: true, frame_durations: {}, audio_cues: [], boxes: [] };
  wbState.timeline.audio_cues.push({
    cue_id: `cue_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
    frame_index: fidx,
    audio_kit_id: kid,
    take_id: tid,
    label,
    volume_db: Number(document.getElementById("wbCueVolDb")?.value ?? 0),
    pitch_min: Number(document.getElementById("wbCuePitchMin")?.value ?? 0.95),
    pitch_max: Number(document.getElementById("wbCuePitchMax")?.value ?? 1.05),
  });
  renderWbFrameStrip();
  renderWbTimelineControls();
  const statusEl = document.getElementById("wbTimelineStatus");
  if (statusEl) statusEl.textContent = "Unsaved audio cue added (click Save Timeline)";
});

document.getElementById("wbAddBoxBtn")?.addEventListener("click", () => {
  const fidx = wbState.frameIdx || 0;
  const kind = document.getElementById("wbBoxKindSel")?.value || "hitbox";
  const x = Math.max(0, Math.min(0.99, Number(document.getElementById("wbBoxX")?.value ?? 0.3)));
  const y = Math.max(0, Math.min(0.99, Number(document.getElementById("wbBoxY")?.value ?? 0.2)));
  const w = Math.max(0.01, Math.min(1 - x, Number(document.getElementById("wbBoxW")?.value ?? 0.35)));
  const h = Math.max(0.01, Math.min(1 - y, Number(document.getElementById("wbBoxH")?.value ?? 0.4)));
  if (!wbState.timeline) wbState.timeline = { fps: 12, loop: true, frame_durations: {}, audio_cues: [], boxes: [] };
  wbState.timeline.boxes.push({
    box_id: `box_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
    frame_index: fidx,
    kind,
    x, y, w, h,
    label: kind,
  });
  renderWbFrameStrip();
  renderWbTimelineControls();
  drawWorkbenchCanvas();
  const statusEl = document.getElementById("wbTimelineStatus");
  if (statusEl) statusEl.textContent = "Unsaved box added (click Save Timeline)";
});

document.getElementById("wbTimelineEventsList")?.addEventListener("click", async (e) => {
  const jumpBtn = e.target.closest("[data-wb-jump-frame]");
  if (jumpBtn) {
    wbState.frameIdx = Number(jumpBtn.dataset.wbJumpFrame || 0);
    await _loadWbOnionFrame(wbState.info, wbState.frameIdx);
    renderWbFrameStrip();
    renderWbTimelineControls();
    previewWorkbench();
    return;
  }
  const delCue = e.target.closest("[data-wb-del-cue]");
  if (delCue && wbState.timeline) {
    const cid = delCue.dataset.wbDelCue;
    wbState.timeline.audio_cues = (wbState.timeline.audio_cues || []).filter(c => c.cue_id !== cid);
    renderWbFrameStrip();
    renderWbTimelineControls();
    return;
  }
  const delBox = e.target.closest("[data-wb-del-box]");
  if (delBox && wbState.timeline) {
    const bid = delBox.dataset.wbDelBox;
    wbState.timeline.boxes = (wbState.timeline.boxes || []).filter(b => b.box_id !== bid);
    renderWbFrameStrip();
    renderWbTimelineControls();
    drawWorkbenchCanvas();
  }
});

document.getElementById("wbSaveTimelineBtn")?.addEventListener("click", () => saveWbTimeline(false));

document.getElementById("wbExportTimelineBtn")?.addEventListener("click", async () => {
  const saved = await saveWbTimeline(true);
  if (!saved) return;
  let r = await fetch("/api/timeline/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target }),
  });
  if (r.status === 400) {
    const errTxt = await r.text();
    if (/allowNonCommercial|non[-_ ]commercial/i.test(errTxt) && window.confirm(`${errTxt}\n\nProceed with non-commercial export (allowNonCommercial=true)?`)) {
      r = await fetch("/api/timeline/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: wbState.target, allowNonCommercial: true }),
      });
    } else {
      showToast(errTxt, "err");
      return;
    }
  }
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  const statusEl = document.getElementById("wbTimelineStatus");
  if (statusEl) {
    statusEl.innerHTML = `Exported (${esc(res.files_count)} files) → <code>${esc(res.pack_dir)}</code> · <a href="${esc(res.download_url)}" target="_blank" rel="noopener noreferrer" style="color:var(--accent)">Download ZIP</a>`;
  }
  if (typeof openKitExportBanner === "function") {
    openKitExportBanner(`Exported Godot 4 Timeline Pack (${res.cues_count} cues, ${res.boxes_count} boxes) → ${res.pack_dir}`, res);
  }
  showToast("Exported Godot 4 Timeline Pack", "ok");
});

function _stopWbAnimPlay() {
  wbState.animPlaying = false;
  if (wbState.animTimer) { clearTimeout(wbState.animTimer); clearInterval(wbState.animTimer); wbState.animTimer = null; }
  if (Array.isArray(wbState.activeCueAudios)) {
    for (const a of wbState.activeCueAudios.splice(0)) {
      try { a.pause(); a.currentTime = 0; } catch (_) {}
    }
  }
  const btn = document.getElementById("wbAnimPlayBtn");
  if (btn) btn.textContent = "Play Frames";
}

document.getElementById("wbAnimPlayBtn")?.addEventListener("click", () => {
  if (wbState.animPlaying) {
    _stopWbAnimPlay();
    return;
  }
  if (wbState.pxDraftDirty) {
    showToast("Apply or discard unsaved pixel paint edits before playing frames", "warn");
    return;
  }
  const thumbs = (wbState.info && wbState.info.is_sequence && Array.isArray(wbState.info.frame_thumbs_b64))
    ? wbState.info.frame_thumbs_b64
    : [];
  if (thumbs.length < 2) {
    showToast("Load an animation sequence with 2+ frames to play inline", "warn");
    return;
  }
  wbState.animPlaying = true;
  const btn = document.getElementById("wbAnimPlayBtn");
  if (btn) btn.textContent = "Pause Frames";
  const fps = Math.max(1, Math.min(30, Number(wbState.ops.fps || wbState.info.fps || 8)));
  _playWbTimelineCuesForFrame(wbState.frameIdx || 0);

  const scheduleNext = () => {
    const durs = (wbState.timeline && wbState.timeline.frame_durations) || {};
    const hold = Math.max(0.25, Math.min(8, Number(durs[String(wbState.frameIdx || 0)] || 1)));
    wbState.animTimer = setTimeout(async () => {
      if (!wbState.animPlaying || state.activeView !== "workbench") {
        _stopWbAnimPlay();
        return;
      }
      const curThumbs = (wbState.info && wbState.info.frame_thumbs_b64) || [];
      if (!curThumbs.length) { _stopWbAnimPlay(); return; }
      wbState.frameIdx = (wbState.frameIdx + 1) % curThumbs.length;
      _playWbTimelineCuesForFrame(wbState.frameIdx);
      const im = await _loadB64Image(curThumbs[wbState.frameIdx]);
      if (im && !wbState.pxDraftDirty) {
        wbState.prevImg = im;
      }
      renderWbFrameStrip();
      renderWbTimelineControls();
      drawWorkbenchCanvas();
      if (wbState.animPlaying) scheduleNext();
    }, Math.round((1000 / fps) * hold));
  };
  scheduleNext();
});

(() => {
  const cv = document.getElementById("wbCanvas");

  function _pxGetSymCfg(w, h) {
    const symX = !!document.getElementById("wbPxSymXChk")?.checked;
    const symY = !!document.getElementById("wbPxSymYChk")?.checked;
    const rawAx = document.getElementById("wbPxSymAxisX")?.value;
    const axX = (rawAx !== "" && rawAx != null && !Number.isNaN(Number(rawAx)))
      ? Math.max(0, Math.min(w - 1, Math.round(Number(rawAx))))
      : null;
    return { symX, symY, axX };
  }

  function _pxSymPts(x, y, w, h, symX, symY, axX) {
    const mx = axX != null ? (2 * axX - x) : (w - 1 - x);
    const my = h - 1 - y;
    const xs = symX ? [x, mx] : [x];
    const ys = symY ? [y, my] : [y];
    const out = [];
    for (const px of xs) {
      for (const py of ys) {
        if (px >= 0 && px < w && py >= 0 && py < h) {
          if (!out.some(p => p[0] === px && p[1] === py)) out.push([px, py]);
        }
      }
    }
    return out;
  }

  function _pxStamp(pctx, x, y, hexCol, sz, eraseMode, symX, w, symY = false, axX = null) {
    const h = pctx.canvas.height;
    const r0 = -(Math.floor(sz / 2));
    for (const [cx, cy] of _pxSymPts(x, y, w, h, symX, symY, axX)) {
      if (eraseMode) {
        pctx.clearRect(cx + r0, cy + r0, sz, sz);
      } else {
        pctx.fillStyle = hexCol;
        pctx.fillRect(cx + r0, cy + r0, sz, sz);
      }
    }
  }

  function _pxBresenhamPoints(x0, y0, x1, y1) {
    const pts = [];
    let dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
    let sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1, err = dx + dy;
    let cx = x0, cy = y0;
    while (true) {
      pts.push([cx, cy]);
      if (cx === x1 && cy === y1) break;
      const e2 = 2 * err;
      if (e2 >= dy) { err += dy; cx += sx; }
      if (e2 <= dx) { err += dx; cy += sy; }
    }
    return pts;
  }

  function _pxPruneLCorners(points) {
    if (points.length < 3) return points;
    const out = [points[0]];
    for (let i = 1; i < points.length - 1; i++) {
      const p = out[out.length - 1], c = points[i], n = points[i + 1];
      if ((Math.abs(c[0] - p[0]) + Math.abs(c[1] - p[1]) === 1)
          && (Math.abs(n[0] - c[0]) + Math.abs(n[1] - c[1]) === 1)
          && Math.abs(n[0] - p[0]) === 1 && Math.abs(n[1] - p[1]) === 1) {
        continue;
      }
      out.push(c);
    }
    out.push(points[points.length - 1]);
    return out;
  }

  function _pxLine(pctx, x0, y0, x1, y1, hexCol, sz, symX, w, eraseMode = false, symY = false, axX = null) {
    for (const [cx, cy] of _pxBresenhamPoints(x0, y0, x1, y1)) {
      _pxStamp(pctx, cx, cy, hexCol, sz, eraseMode, symX, w, symY, axX);
    }
  }

  function _pxEllipse(pctx, cx, cy, rx, ry, hexCol, symX, w, symY = false, axX = null) {
    const arx = Math.max(1, Math.abs(Math.round(rx)));
    const ary = Math.max(1, Math.abs(Math.round(ry)));
    const rx2 = arx * arx, ry2 = ary * ary;
    const twoRx2 = 2 * rx2, twoRy2 = 2 * ry2;
    let x = 0, y = ary, px = 0, py = twoRx2 * y;
    const plot4 = (ox, oy) => {
      for (const [sx, sy] of [[cx + ox, cy + oy], [cx - ox, cy + oy], [cx + ox, cy - oy], [cx - ox, cy - oy]]) {
        _pxStamp(pctx, sx, sy, hexCol, 1, false, symX, w, symY, axX);
      }
    };
    plot4(x, y);
    let p = Math.round(ry2 - (rx2 * ary) + (0.25 * rx2));
    while (px < py) {
      x += 1;
      px += twoRy2;
      if (p < 0) p += ry2 + px;
      else { y -= 1; py -= twoRx2; p += ry2 + px - py; }
      plot4(x, y);
    }
    p = Math.round(ry2 * ((x + 0.5) ** 2) + rx2 * ((y - 1) ** 2) - rx2 * ry2);
    while (y > 0) {
      y -= 1;
      py -= twoRx2;
      if (p > 0) p += rx2 - py;
      else { x += 1; px += twoRy2; p += rx2 - py + px; }
      plot4(x, y);
    }
  }

  function _pxFloodFill(pctx, sx, sy, hexCol, symX, symY = false, axX = null) {
    const w = pctx.canvas.width, h = pctx.canvas.height;
    const imgData = pctx.getImageData(0, 0, w, h);
    const data = imgData.data;
    const rCol = parseInt(hexCol.slice(1, 3), 16), gCol = parseInt(hexCol.slice(3, 5), 16), bCol = parseInt(hexCol.slice(5, 7), 16);
    const seeds = _pxSymPts(sx, sy, w, h, symX, symY, axX);
    for (const [fx, fy] of seeds) {
      const base = (fy * w + fx) * 4;
      const tr = data[base], tg = data[base + 1], tb = data[base + 2], ta = data[base + 3];
      if (tr === rCol && tg === gCol && tb === bCol && ta === 255) continue;
      const vis = new Uint8Array(w * h);
      const stack = [fx, fy];
      while (stack.length) {
        const cy = stack.pop(), cx = stack.pop();
        if (cx < 0 || cx >= w || cy < 0 || cy >= h) continue;
        const idx1 = cy * w + cx;
        if (vis[idx1]) continue;
        const p = idx1 * 4;
        if (data[p] !== tr || data[p + 1] !== tg || data[p + 2] !== tb || data[p + 3] !== ta) continue;
        vis[idx1] = 1;
        data[p] = rCol; data[p + 1] = gCol; data[p + 2] = bCol; data[p + 3] = 255;
        stack.push(cx + 1, cy, cx - 1, cy, cx, cy + 1, cx, cy - 1);
      }
    }
    pctx.putImageData(imgData, 0, 0);
  }

  const _canvasToNorm = (ev) => {
    const r = wbState._drawRect;
    if (!r) return null;
    const rect = cv.getBoundingClientRect();
    const cx = ((ev.clientX - rect.left) / rect.width) * cv.width;
    const cy = ((ev.clientY - rect.top) / rect.height) * cv.height;
    const nx = Math.max(0, Math.min(1, (cx - r.dx) / Math.max(1, r.dw)));
    const ny = Math.max(0, Math.min(1, (cy - r.dy) / Math.max(1, r.dh)));
    const w = wbState.pxCanvas ? wbState.pxCanvas.width : (wbState.prevImg?.width || 256);
    const h = wbState.pxCanvas ? wbState.pxCanvas.height : (wbState.prevImg?.height || 256);
    const ix = Math.max(0, Math.min(w - 1, Math.floor(nx * w)));
    const iy = Math.max(0, Math.min(h - 1, Math.floor(ny * h)));
    return { nx, ny, ix, iy, w, h };
  };

  window.addEventListener("keydown", (e) => {
    if (state.activeView !== "workbench") return;
    if (e.code === "Space" && !/^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test((document.activeElement?.tagName || "").toUpperCase())) {
      if (!wbState.spaceDown) {
        wbState.spaceDown = true;
        if (cv) cv.style.cursor = "grab";
      }
      e.preventDefault();
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      wbState.spaceDown = false;
      if (cv && !wbState.panning) cv.style.cursor = "crosshair";
    }
  });

  const _pushInterpolatedStroke = (arr, pt, rad) => {
    const prev = wbState.lastStrokeNorm;
    if (!prev) {
      arr.push({ x: Number(pt.nx.toFixed(4)), y: Number(pt.ny.toFixed(4)), r: rad });
    } else {
      const dist = Math.hypot(pt.nx - prev.x, pt.ny - prev.y);
      const steps = Math.max(1, Math.min(32, Math.ceil(dist / Math.max(0.004, rad * 0.45))));
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        arr.push({
          x: Number((prev.x + (pt.nx - prev.x) * t).toFixed(4)),
          y: Number((prev.y + (pt.ny - prev.y) * t).toFixed(4)),
          r: rad,
        });
      }
    }
    wbState.lastStrokeNorm = { x: pt.nx, y: pt.ny };
  };

  const interact = (ev, isStart = false) => {
    const pt = _canvasToNorm(ev);
    if (!pt) return;
    wbState.hoverPt = pt;
    const coordEl = document.getElementById("wbPxCoordLabel");
    if (coordEl) coordEl.textContent = `px (${pt.ix}, ${pt.iy})`;
    if (wbState.tool === "pivot") {
      wbState.ops.pivot_x = Number(pt.nx.toFixed(3));
      wbState.ops.pivot_y = Number(pt.ny.toFixed(3));
      syncWbUiFromOps();
      drawWorkbenchCanvas();
    } else if (wbState.tool === "erase") {
      const rad = Math.max(0.01, Math.min(0.2, Number(document.getElementById("wbBrushSize").value || 5) / 100));
      if (isStart) {
        if (typeof window.wbPushClientStrokeUndo === "function") window.wbPushClientStrokeUndo();
        wbState.lastStrokeNorm = null;
      }
      _pushInterpolatedStroke(wbState.ops.erase_strokes, pt, rad);
      scheduleWorkbenchPreview();
    } else if (wbState.tool === "ai_mask") {
      const rad = Math.max(0.01, Math.min(0.2, Number(document.getElementById("wbBrushSize").value || 5) / 100));
      if (isStart) {
        if (typeof window.wbPushClientStrokeUndo === "function") window.wbPushClientStrokeUndo();
        wbState.lastStrokeNorm = null;
      }
      if (document.getElementById("wbMaskEraseChk")?.checked) {
        wbState.maskStrokes = (wbState.maskStrokes || []).filter(
          (ms) => Math.hypot((ms.x || 0) - pt.nx, (ms.y || 0) - pt.ny) > (rad + Number(ms.r || 0) * 0.5),
        );
      } else {
        _pushInterpolatedStroke(wbState.maskStrokes, pt, rad);
      }
      syncWbUiFromOps();
      drawWorkbenchCanvas();
    } else if (wbState.tool.startsWith("pixel_") && wbState.pxCanvas) {
      const pctx = (typeof window.wbGetActivePixelCtx === "function" && window.wbGetActivePixelCtx()) || wbState.pxCanvas.getContext("2d");
      const col = document.getElementById("wbPxColor").value || "#38BDF8";
      const bgCol = document.getElementById("wbPxBgColor")?.value || "#0F172A";
      const sz = Number(document.getElementById("wbPxSizeSel").value || 1);
      const { symX, symY, axX } = _pxGetSymCfg(pt.w, pt.h);
      const rightErase = !!document.getElementById("wbPxRightEraseChk")?.checked && ((ev.buttons & 2) !== 0 || ev.button === 2);
      if (wbState.tool === "pixel_draw" || wbState.tool === "pixel_erase" || wbState.tool === "pixel_dither") {
        const isErase = wbState.tool === "pixel_erase" || rightErase;
        const usePxPerf = !isErase && wbState.tool === "pixel_draw" && sz === 1 && !!document.getElementById("wbPxPerfectChk")?.checked;
        if (isStart) {
          if (typeof window.wbPushClientStrokeUndo === "function") window.wbPushClientStrokeUndo();
          wbState.pxLastPt = [pt.ix, pt.iy];
          wbState.pxStrokePts = [[pt.ix, pt.iy]];
          wbState.pxPreStrokeImgData = usePxPerf ? pctx.getImageData(0, 0, pt.w, pt.h) : null;
        }
        const [lx, ly] = wbState.pxLastPt || [pt.ix, pt.iy];
        if (usePxPerf && wbState.pxPreStrokeImgData) {
          for (const p of _pxBresenhamPoints(lx, ly, pt.ix, pt.iy)) {
            const lastSaved = wbState.pxStrokePts[wbState.pxStrokePts.length - 1];
            if (!lastSaved || lastSaved[0] !== p[0] || lastSaved[1] !== p[1]) wbState.pxStrokePts.push(p);
          }
          pctx.putImageData(wbState.pxPreStrokeImgData, 0, 0);
          for (const [cx, cy] of _pxPruneLCorners(wbState.pxStrokePts)) {
            _pxStamp(pctx, cx, cy, col, 1, false, symX, pt.w, symY, axX);
          }
        } else if (wbState.tool === "pixel_dither" && !isErase) {
          for (const [cx, cy] of _pxBresenhamPoints(lx, ly, pt.ix, pt.iy)) {
            const dCol = ((cx + cy) & 1) === 0 ? col : bgCol;
            _pxStamp(pctx, cx, cy, dCol, sz, false, symX, pt.w, symY, axX);
          }
        } else {
          _pxLine(pctx, lx, ly, pt.ix, pt.iy, col, sz, symX, pt.w, isErase, symY, axX);
        }
        wbState.pxLastPt = [pt.ix, pt.iy];
        wbState.pxDraftDirty = true;
        if (typeof window.wbCompositeLayers === "function") window.wbCompositeLayers();
        drawWorkbenchCanvas();
      } else if (wbState.tool === "pixel_marquee") {
        if (isStart) {
          const curM = wbState.pxMarquee;
          wbState.hadMarqueeBeforeDown = Boolean(curM);
          if (curM && pt.ix >= curM.x0 && pt.ix <= curM.x1 && pt.iy >= curM.y0 && pt.iy <= curM.y1) {
            if (typeof window.wbPushClientStrokeUndo === "function") window.wbPushClientStrokeUndo();
            const rw = Math.max(1, curM.x1 - curM.x0 + 1);
            const rh = Math.max(1, curM.y1 - curM.y0 + 1);
            const fcv = document.createElement("canvas");
            fcv.width = rw;
            fcv.height = rh;
            const fctx = fcv.getContext("2d");
            fctx.imageSmoothingEnabled = false;
            fctx.drawImage(pctx.canvas, curM.x0, curM.y0, rw, rh, 0, 0, rw, rh);
            pctx.clearRect(curM.x0, curM.y0, rw, rh);
            wbState.pxDraftDirty = true;
            if (typeof window.wbCompositeLayers === "function") window.wbCompositeLayers();
            wbState.pxMarqueeFloat = { canvas: fcv, startPt: [pt.ix, pt.iy], orig: { ...curM } };
          } else {
            wbState.pxMarqueeFloat = null;
            wbState.pxMarqueeStart = [pt.ix, pt.iy];
          }
        }
        if (wbState.pxMarqueeFloat) {
          const pf = wbState.pxMarqueeFloat;
          const ox = pt.ix - pf.startPt[0];
          const oy = pt.iy - pf.startPt[1];
          wbState.pxMarquee = {
            x0: pf.orig.x0 + ox,
            y0: pf.orig.y0 + oy,
            x1: pf.orig.x1 + ox,
            y1: pf.orig.y1 + oy,
          };
        } else if (wbState.pxMarqueeStart) {
          const [sx, sy] = wbState.pxMarqueeStart;
          wbState.pxMarquee = { x0: Math.min(sx, pt.ix), y0: Math.min(sy, pt.iy), x1: Math.max(sx, pt.ix), y1: Math.max(sy, pt.iy) };
        }
        drawWorkbenchCanvas();
      } else if (wbState.tool === "pixel_pick" && isStart) {
        const px = wbState.pxCanvas.getContext("2d").getImageData(pt.ix, pt.iy, 1, 1).data;
        if (px[3] > 0) {
          const hx = `#${px[0].toString(16).padStart(2, "0")}${px[1].toString(16).padStart(2, "0")}${px[2].toString(16).padStart(2, "0")}`;
          document.getElementById("wbPxColor").value = hx;
          document.getElementById("wbPaletteSwapFrom").value = hx.toUpperCase();
        }
      } else if (wbState.tool === "pixel_fill" && isStart) {
        if (typeof window.wbPushClientStrokeUndo === "function") window.wbPushClientStrokeUndo();
        _pxFloodFill(pctx, pt.ix, pt.iy, col, symX, symY, axX);
        wbState.pxDraftDirty = true;
        if (typeof window.wbCompositeLayers === "function") window.wbCompositeLayers();
        drawWorkbenchCanvas();
      } else if (wbState.tool === "pixel_line" || wbState.tool === "pixel_rect" || wbState.tool === "pixel_ellipse") {
        if (isStart) wbState.pxShapeStart = [pt.ix, pt.iy];
        wbState.pxShapeCur = _constrainPxShapeEnd(wbState.tool, wbState.pxShapeStart, [pt.ix, pt.iy], ev.shiftKey);
        drawWorkbenchCanvas();
      }
    }
  };
  cv.addEventListener("contextmenu", (e) => {
    if (wbState.tool.startsWith("pixel_")) e.preventDefault();
  });
  cv.addEventListener("pointerdown", (e) => {
    if (e.button === 1 || wbState.spaceDown) {
      e.preventDefault();
      wbState.panning = true;
      wbState.panStart = { x: e.clientX, y: e.clientY, ox: wbState.panX || 0, oy: wbState.panY || 0 };
      cv.style.cursor = "grabbing";
      return;
    }
    wbState.painting = true;
    interact(e, true);
  });
  cv.addEventListener("pointermove", (e) => {
    if (wbState.panning && wbState.panStart) {
      const rect = cv.getBoundingClientRect();
      const scaleX = cv.width / Math.max(1, rect.width);
      const scaleY = cv.height / Math.max(1, rect.height);
      wbState.panX = wbState.panStart.ox + (e.clientX - wbState.panStart.x) * scaleX;
      wbState.panY = wbState.panStart.oy + (e.clientY - wbState.panStart.y) * scaleY;
      drawWorkbenchCanvas();
      return;
    }
    if (wbState.painting) {
      interact(e, false);
    } else {
      const pt = _canvasToNorm(e);
      wbState.hoverPt = pt;
      const coordEl = document.getElementById("wbPxCoordLabel");
      if (pt && coordEl) coordEl.textContent = `px (${pt.ix}, ${pt.iy})`;
      if (wbState.tool === "erase" || wbState.tool === "ai_mask" || wbState.tool.startsWith("pixel_")) {
        drawWorkbenchCanvas();
      }
    }
  });
  cv.addEventListener("pointerleave", () => {
    if (!wbState.painting) {
      wbState.hoverPt = null;
      drawWorkbenchCanvas();
    }
  });
  window.addEventListener("pointerup", (upEv) => {
    if (wbState.panning) {
      wbState.panning = false;
      wbState.panStart = null;
      cv.style.cursor = wbState.spaceDown ? "grab" : "crosshair";
      return;
    }
    if (wbState.painting && wbState.pxShapeStart && wbState.pxShapeCur && wbState.pxCanvas) {
      if (typeof window.wbPushClientStrokeUndo === "function") window.wbPushClientStrokeUndo();
      const pctx = (typeof window.wbGetActivePixelCtx === "function" && window.wbGetActivePixelCtx()) || wbState.pxCanvas.getContext("2d");
      const col = document.getElementById("wbPxColor").value || "#38BDF8";
      const sz = Number(document.getElementById("wbPxSizeSel").value || 1);
      const { symX, symY, axX } = _pxGetSymCfg(wbState.pxCanvas.width, wbState.pxCanvas.height);
      const [x0, y0] = wbState.pxShapeStart;
      const [x1, y1] = _constrainPxShapeEnd(wbState.tool, wbState.pxShapeStart, wbState.pxShapeCur, upEv && upEv.shiftKey);
      if (wbState.tool === "pixel_line") {
        _pxLine(pctx, x0, y0, x1, y1, col, sz, symX, wbState.pxCanvas.width, false, symY, axX);
      } else if (wbState.tool === "pixel_rect") {
        const lx = Math.min(x0, x1), ty = Math.min(y0, y1), rw = Math.abs(x1 - x0) + 1, rh = Math.abs(y1 - y0) + 1;
        for (let py = ty; py < ty + rh; py++) {
          for (let px = lx; px < lx + rw; px++) {
            _pxStamp(pctx, px, py, col, 1, false, symX, wbState.pxCanvas.width, symY, axX);
          }
        }
      } else if (wbState.tool === "pixel_ellipse") {
        _pxEllipse(pctx, x0, y0, Math.abs(x1 - x0), Math.abs(y1 - y0), col, symX, wbState.pxCanvas.width, symY, axX);
      }
      wbState.pxDraftDirty = true;
      wbState.pxShapeStart = null;
      wbState.pxShapeCur = null;
      if (typeof window.wbCompositeLayers === "function") window.wbCompositeLayers();
      drawWorkbenchCanvas();
    }
    if (wbState.painting && wbState.pxMarqueeFloat && wbState.pxMarquee && wbState.pxCanvas) {
      const pctx = (typeof window.wbGetActivePixelCtx === "function" && window.wbGetActivePixelCtx()) || wbState.pxCanvas.getContext("2d");
      pctx.imageSmoothingEnabled = false;
      pctx.drawImage(wbState.pxMarqueeFloat.canvas, wbState.pxMarquee.x0, wbState.pxMarquee.y0);
      wbState.pxMarqueeFloat = null;
      wbState.pxDraftDirty = true;
      if (typeof window.wbCompositeLayers === "function") window.wbCompositeLayers();
      drawWorkbenchCanvas();
    } else if (wbState.painting && wbState.tool === "pixel_marquee" && wbState.hadMarqueeBeforeDown && wbState.pxMarquee) {
      const m = wbState.pxMarquee;
      if (m.x0 === m.x1 && m.y0 === m.y1) {
        wbState.pxMarquee = null;
        drawWorkbenchCanvas();
      }
    }
    wbState.painting = false;
    wbState.hadMarqueeBeforeDown = false;
    wbState.pxLastPt = null;
    wbState.pxStrokePts = [];
    wbState.pxPreStrokeImgData = null;
    wbState.pxMarqueeStart = null;
    wbState.lastStrokeNorm = null;
  });
})();

document.getElementById("wbPxGridChk").onchange = drawWorkbenchCanvas;
["wbPxSymXChk", "wbPxSymYChk", "wbOnionSkinChk", "wbPxTileModeChk"].forEach((elId) => {
  const el = document.getElementById(elId);
  if (el) el.onchange = drawWorkbenchCanvas;
});
document.getElementById("wbPxSwapColorBtn")?.addEventListener("click", () => {
  const fg = document.getElementById("wbPxColor");
  const bg = document.getElementById("wbPxBgColor");
  if (!fg || !bg) return;
  const tmp = fg.value;
  fg.value = bg.value;
  bg.value = tmp;
});
function _flipActivePixelLayer(axis) {
  if (!wbState.pxCanvas) { showToast("Load an asset or start a blank canvas first", "warn"); return; }
  if (typeof window.wbPushClientStrokeUndo === "function") window.wbPushClientStrokeUndo();
  const pctx = (typeof window.wbGetActivePixelCtx === "function" && window.wbGetActivePixelCtx()) || wbState.pxCanvas.getContext("2d");
  const layerCv = pctx.canvas;
  const m = wbState.pxMarquee;
  const x0 = m ? Math.max(0, m.x0) : 0;
  const y0 = m ? Math.max(0, m.y0) : 0;
  const rw = m ? Math.max(1, Math.min(layerCv.width - x0, m.x1 - m.x0 + 1)) : layerCv.width;
  const rh = m ? Math.max(1, Math.min(layerCv.height - y0, m.y1 - m.y0 + 1)) : layerCv.height;
  const tmp = document.createElement("canvas");
  tmp.width = rw;
  tmp.height = rh;
  const tctx = tmp.getContext("2d");
  tctx.imageSmoothingEnabled = false;
  tctx.save();
  if (axis === "h") {
    tctx.translate(rw, 0);
    tctx.scale(-1, 1);
  } else {
    tctx.translate(0, rh);
    tctx.scale(1, -1);
  }
  tctx.drawImage(layerCv, x0, y0, rw, rh, 0, 0, rw, rh);
  tctx.restore();
  pctx.clearRect(x0, y0, rw, rh);
  pctx.drawImage(tmp, x0, y0);
  wbState.pxDraftDirty = true;
  if (typeof window.wbCompositeLayers === "function") window.wbCompositeLayers();
  drawWorkbenchCanvas();
}
document.getElementById("wbPxFlipHBtn")?.addEventListener("click", () => _flipActivePixelLayer("h"));
document.getElementById("wbPxFlipVBtn")?.addEventListener("click", () => _flipActivePixelLayer("v"));
document.getElementById("wbNewBlankBtn")?.addEventListener("click", () => {
  const size = Math.max(16, Math.min(512, Number(document.getElementById("wbNewCanvasSizeSel")?.value || 64)));
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  wbState.target = null;
  wbState.info = { label: "Blank Canvas", width: size, height: size, is_sequence: false, can_revert: false, can_undo: false, can_redo: false };
  wbState.origImg = null;
  wbState.prevImg = null;
  wbState.pxCanvas = off;
  wbState.pxDraftDirty = true;
  wbState.pxMarquee = null;
  wbState.panX = 0;
  wbState.panY = 0;
  if (typeof window.wbInitLayersFromCanvas === "function") window.wbInitLayersFromCanvas(off);
  const badge = document.getElementById("wbTargetBadge");
  if (badge) badge.textContent = `Blank Canvas (${size}×${size})`;
  document.getElementById("wbQaDelta").textContent = `Blank pixel canvas ${size}×${size} · Use Pencil / Dither / Fill / Symmetry, then Save to Project`;
  const drawBtn = document.querySelector('#wbToolSeg [data-wbtool="pixel_draw"]');
  if (drawBtn) drawBtn.click();
  else drawWorkbenchCanvas();
  showToast(`Started ${size}×${size} blank pixel canvas`, "ok");
});
document.getElementById("wbSaveNewAssetBtn")?.addEventListener("click", async () => {
  const srcCv = wbState.pxCanvas;
  if (!srcCv) { showToast("Nothing on the pixel canvas to save yet", "warn"); return; }
  const proj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const name = `pixel_art_${Date.now().toString().slice(-5)}`;
  const r = await fetch("/api/jobs/import_image", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      imageB64: srcCv.toDataURL("image/png"),
      assetName: name,
      projectId: proj ? proj.id : "",
      runCutout: false,
      exportSize: 0,
      pixelArtGrid: 0,
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  if (typeof refreshActiveAssets === "function") await refreshActiveAssets();
  showToast(`Saved ${name} (${srcCv.width}×${srcCv.height}) to ${proj ? proj.name : "Library"} (${d.job_id || "imported"})`, "ok");
});
const _wbSymAxisXEl = document.getElementById("wbPxSymAxisX");
if (_wbSymAxisXEl) _wbSymAxisXEl.oninput = drawWorkbenchCanvas;
document.getElementById("wbPxDiscardBtn").onclick = () => {
  wbState.pxMarquee = null;
  wbState.pxMarqueeFloat = null;
  _resetPxCanvasFromImg(wbState.prevImg || wbState.origImg);
  drawWorkbenchCanvas();
};
document.getElementById("wbPxCommitBtn").onclick = async () => {
  if (!wbState.target || !wbState.pxCanvas) return;
  const r = await fetch("/api/workbench/pixel_edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target: wbState.target,
      frameIndex: wbState.frameIdx || 0,
      applyAllFrames: !!document.getElementById("wbPxAllFramesChk")?.checked,
      canvasPngB64: wbState.pxCanvas.toDataURL("image/png"),
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  await applyWbVersionState(info, `Committed pixel edit (${info.current_version_id || "saved"})`);
};

document.getElementById("wbPaletteSwatches").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-swatch-hex]");
  if (!btn) return;
  const hx = btn.dataset.swatchHex;
  document.getElementById("wbPxColor").value = hx.toLowerCase();
  document.getElementById("wbPaletteSwapFrom").value = hx.toUpperCase();
});

document.getElementById("wbPaletteSwapBtn").onclick = async () => {
  if (!wbState.target) return;
  const srcHex = document.getElementById("wbPaletteSwapFrom").value.trim();
  const dstHex = document.getElementById("wbPaletteSwapTo").value.trim();
  if (!srcHex) { showToast("Click a palette swatch or enter Source Hex first", "err"); return; }
  const applyAll = !!document.getElementById("wbPxAllFramesChk")?.checked;
  const r = await fetch("/api/workbench/pixel_edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target: wbState.target,
      frameIndex: wbState.frameIdx || 0,
      applyAllFrames: applyAll,
      ops: { palette_remap: { [srcHex]: dstHex }, remap_tolerance: 4 },
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  await applyWbVersionState(info, `Swapped ${srcHex} → ${dstHex}`);
};

document.getElementById("wbApplyProjPaletteBtn").onclick = async () => {
  if (!wbState.target) return;
  const proj = getActiveProject();
  const pal = (proj && proj.palette && proj.palette.length)
    ? proj.palette
    : (wbState.paletteColors || []).slice(0, 8).map(c => c.hex);
  if (!pal.length) { showToast("No project palette or swatches available", "err"); return; }
  const mode = document.getElementById("wbDitherModeSel").value;
  const applyAll = !!document.getElementById("wbPxAllFramesChk")?.checked;
  const r = await fetch("/api/workbench/pixel_edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target: wbState.target,
      frameIndex: wbState.frameIdx || 0,
      applyAllFrames: applyAll,
      ops: { dither_palette: pal, dither_mode: mode, dither_strength: 1.0 },
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const info = await r.json();
  await applyWbVersionState(info, `Applied ${mode} palette lock (${pal.length} colors)`);
};

const _wbPxOutlineApplyBtn = document.getElementById("wbPxOutlineApplyBtn");
if (_wbPxOutlineApplyBtn) {
  _wbPxOutlineApplyBtn.onclick = async () => {
    if (!wbState.target) return;
    const mode = document.getElementById("wbPxOutlineModeSel")?.value || "4neighbor";
    const color = document.getElementById("wbOutlineColor")?.value || "#141820";
    const applyAll = !!document.getElementById("wbPxAllFramesChk")?.checked;
    const r = await fetch("/api/workbench/pixel_edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target: wbState.target,
        frameIndex: wbState.frameIdx || 0,
        applyAllFrames: applyAll,
        ops: { pixel_outline: { enabled: true, mode, color } },
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const info = await r.json();
    await applyWbVersionState(info, `Applied 1px pixel outline (${mode})`);
  };
}

async function _stageWorkbenchPreviewResult(d, msgLabel) {
  wbState.stagedEdit = d;
  document.getElementById("wbStagedBeforeImg").src = `data:image/png;base64,${d.before_png_b64}`;
  document.getElementById("wbStagedAfterImg").src = `data:image/png;base64,${d.after_png_b64}`;
  document.getElementById("wbStagedMetrics").textContent = msgLabel;
  document.getElementById("wbStagedBox").style.display = "";
  wbState.prevImg = await _loadB64Image(d.after_png_b64);
  _resetPxCanvasFromImg(wbState.prevImg);
  drawWorkbenchCanvas();
}

document.getElementById("wbOutpaintPreviewBtn").onclick = async () => {
  if (!wbState.target) { showToast("Load an asset first", "err"); return; }
  const statusEl = document.getElementById("wbInpaintStatus");
  statusEl.textContent = "Running local Qwen-Image-Edit AI Outpaint on GPU...";
  const payload = {
    target: wbState.target,
    expandTop: Number(document.getElementById("wbOutpaintTop").value || 0),
    expandBottom: Number(document.getElementById("wbOutpaintBottom").value || 0),
    expandLeft: Number(document.getElementById("wbOutpaintLeft").value || 0),
    expandRight: Number(document.getElementById("wbOutpaintRight").value || 0),
    featherPx: Number(document.getElementById("wbOutpaintFeather")?.value || 0),
    prompt: document.getElementById("wbOutpaintPrompt").value.trim(),
    preserveAlphaCutout: document.getElementById("wbOutpaintCutoutChk").checked,
    frameIndex: wbState.frameIdx || 0,
    waitForGpuS: 30,
  };
  const r = await fetch("/api/workbench/outpaint/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { const t = await r.text(); statusEl.textContent = t; showToast(t, "err"); return; }
  const d = await r.json();
  const pm = d.preservation_metrics || {};
  const warnTxt = Array.isArray(d.qa_warnings) && d.qa_warnings.length ? ` · Warnings: ${d.qa_warnings.join(", ")}` : "";
  await _stageWorkbenchPreviewResult(d, `Outpaint ${d.width}×${d.height} (${d.wall_s}s) · Inner pixels changed: ${pm.inner_pixels_changed ?? 0} (bit-exact)${warnTxt}`);
  statusEl.textContent = `AI Outpaint preview staged${warnTxt} — inspect Before/After then Approve or Discard.`;
};

document.getElementById("wbUpscalePreviewBtn").onclick = async () => {
  if (!wbState.target) { showToast("Load an asset first", "err"); return; }
  const statusEl = document.getElementById("wbInpaintStatus");
  statusEl.textContent = "Staging local AI / Pixel Upscale preview...";
  const payload = {
    target: wbState.target,
    scaleFactor: Number(document.getElementById("wbUpscaleFactorSel").value || 2),
    mode: document.getElementById("wbUpscaleModeSel").value,
    denoise: Number(document.getElementById("wbUpscaleDenoise").value || 0.32),
    frameIndex: wbState.frameIdx || 0,
    waitForGpuS: 30,
  };
  const r = await fetch("/api/workbench/upscale/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { const t = await r.text(); statusEl.textContent = t; showToast(t, "err"); return; }
  const d = await r.json();
  await _stageWorkbenchPreviewResult(d, `Upscale ${d.orig_width}×${d.orig_height} → ${d.width}×${d.height} (${d.upscale_mode}, ${d.wall_s}s)`);
  statusEl.textContent = "Upscale preview staged — inspect Before/After then Approve or Discard.";
};


// =========================================================================
// SLICE 15: 2D LIGHTING & MATERIAL MAPS (LIVE POINT LIGHT PREVIEW)
// =========================================================================
function _matHexToRgb01(hex) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})/i.exec(String(hex || ""));
  if (!m) return [1, 0.85, 0.6];
  return [parseInt(m[1], 16) / 255, parseInt(m[2], 16) / 255, parseInt(m[3], 16) / 255];
}

function _ensureWbLights() {
  if (!Array.isArray(state.wbMat.lights) || !state.wbMat.lights.length) {
    state.wbMat.lights = [{
      x: (state.wbMat.light && state.wbMat.light.x) || 0.28,
      y: (state.wbMat.light && state.wbMat.light.y) || 0.28,
      color: (document.getElementById("wbLightColor") && document.getElementById("wbLightColor").value) || "#FFD494",
      intensity: (document.getElementById("wbLightIntensity") && Number(document.getElementById("wbLightIntensity").value)) || 2.2,
    }];
    state.wbMat.activeLightIdx = 0;
  }
  const idx = Math.max(0, Math.min(state.wbMat.lights.length - 1, Number(state.wbMat.activeLightIdx || 0)));
  state.wbMat.activeLightIdx = idx;
  state.wbMat.lights[0].x = state.wbMat.light.x;
  state.wbMat.lights[0].y = state.wbMat.light.y;
  return state.wbMat.lights;
}

function _syncWbLightSlotUi() {
  const lights = _ensureWbLights();
  const sel = document.getElementById("wbLightSlotSel");
  if (sel) {
    sel.innerHTML = lights.map((l, i) => `<option value="${i}">Light #${i + 1}</option>`).join("");
    sel.value = String(state.wbMat.activeLightIdx || 0);
  }
  const cur = lights[state.wbMat.activeLightIdx || 0];
  const colEl = document.getElementById("wbLightColor");
  if (colEl && cur && cur.color) colEl.value = cur.color;
  const intEl = document.getElementById("wbLightIntensity");
  const intValEl = document.getElementById("wbLightIntVal");
  if (intEl && cur && cur.intensity != null) {
    intEl.value = String(cur.intensity);
    if (intValEl) intValEl.textContent = Number(cur.intensity).toFixed(1);
  }
}

function _buildWbMatBuffers() {
  const albImg = wbState.prevImg || wbState.origImg;
  const normImg = state.wbMat.imgs.normal;
  if (!albImg || !albImg.complete || !albImg.naturalWidth || !normImg || !normImg.complete || !normImg.naturalWidth) {
    state.wbMat.litCache = null;
    return;
  }
  const sz = Math.min(512, Math.max(256, Math.max(albImg.naturalWidth || 256, albImg.naturalHeight || 256)));
  const readBuf = (img) => {
    const oc = document.createElement("canvas");
    oc.width = sz; oc.height = sz;
    const octx = oc.getContext("2d");
    octx.clearRect(0, 0, sz, sz);
    octx.drawImage(img, 0, 0, sz, sz);
    return octx.getImageData(0, 0, sz, sz).data;
  };
  const alb = readBuf(albImg);
  const norm = readBuf(normImg);
  const em = state.wbMat.imgs.emissive && state.wbMat.imgs.emissive.complete ? readBuf(state.wbMat.imgs.emissive) : null;
  const rough = state.wbMat.imgs.roughness && state.wbMat.imgs.roughness.complete ? readBuf(state.wbMat.imgs.roughness) : null;
  state.wbMat.litCache = { sz, alb, norm, em, rough, out: new ImageData(sz, sz) };
}

function renderWbLightCanvas() {
  const cv = document.getElementById("wbLightCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#090d14";
  ctx.fillRect(0, 0, w, h);

  const ch = state.wbMat.channel || "lit";
  if (ch !== "lit") {
    const im = state.wbMat.imgs[ch];
    if (im && im.complete && im.naturalWidth) {
      ctx.drawImage(im, 0, 0, w, h);
    } else {
      ctx.fillStyle = "#94a3b8"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
      ctx.fillText(`Generate Material Maps to inspect ${ch}`, w / 2, h / 2);
    }
    return;
  }

  const c = state.wbMat.litCache;
  if (!c) {
    const fallback = wbState.prevImg || wbState.origImg;
    if (fallback && fallback.complete && fallback.naturalWidth) ctx.drawImage(fallback, 0, 0, w, h);
    return;
  }

  const { sz, alb, norm, em, rough, out } = c;
  const dst = out.data;
  const lights = _ensureWbLights();
  const prepLights = lights.slice(0, 4).map(l => {
    const [lr, lg, lb] = _matHexToRgb01(l.color || "#FFD494");
    return { x: Number(l.x ?? 0.3), y: Number(l.y ?? 0.3), r: lr, g: lg, b: lb, intensity: Number(l.intensity ?? 2.2) };
  });
  const lz = Math.max(0.06, Number(document.getElementById("wbLightZ").value || 0.34));
  const ambInt = Number(document.getElementById("wbAmbientInt").value || 0.26);
  const specStr = Number(document.getElementById("wbSpecularStr").value || 0.55);
  const emStr = Number(document.getElementById("wbEmissiveStr").value || 1.35);
  const useRim = document.getElementById("wbLightRimChk").checked;
  const invertY = Boolean(state.wbMat.meta && state.wbMat.meta.params && state.wbMat.meta.params.invert_y);
  const lx = prepLights[0].x, ly = prepLights[0].y;

  const ar = 0.15 * ambInt, ag = 0.20 * ambInt, ab = 0.30 * ambInt;
  const invSz = 1 / sz;
  for (let py = 0; py < sz; py++) {
    const gy = (py + 0.5) * invSz;
    for (let px = 0; px < sz; px++) {
      const i = (py * sz + px) * 4;
      const a = alb[i + 3];
      if (a < 6) {
        dst[i] = 9; dst[i + 1] = 13; dst[i + 2] = 20; dst[i + 3] = 255;
        continue;
      }
      const gx = (px + 0.5) * invSz;
      const rr = alb[i] / 255, rg = alb[i + 1] / 255, rb = alb[i + 2] / 255;
      let nx = (norm[i] / 255) * 2 - 1;
      let ny = (norm[i + 1] / 255) * 2 - 1;
      if (invertY) ny = -ny;
      let nz = (norm[i + 2] / 255) * 2 - 1;
      const nlen = Math.hypot(nx, ny, nz) || 1;
      nx /= nlen; ny /= nlen; nz /= nlen;

      const rgh = rough ? Math.max(0.05, rough[i] / 255) : 0.58;
      const shine = 2 + (1 - rgh) * (1 - rgh) * 80;

      let fr = rr * ar, fg = rg * ag, fb = rb * ab;
      for (let li = 0; li < prepLights.length; li++) {
        const lgt = prepLights[li];
        const vx = lgt.x - gx, vy = -(lgt.y - gy);
        const d2 = vx * vx + vy * vy;
        const dist = Math.sqrt(d2 + lz * lz) || 1e-4;
        const ldx = vx / dist, ldy = vy / dist, ldz = lz / dist;
        const att = Math.pow(Math.max(0, 1 - (Math.sqrt(d2 + 0.04) / 1.35) ** 2), 1.5);
        const ndl = Math.max(0, nx * ldx + ny * ldy + nz * ldz);
        const hz = ldz + 1, hlen = Math.hypot(ldx, ldy, hz) || 1;
        const ndh = Math.max(0, (nx * ldx + ny * ldy + nz * hz) / hlen);
        const sp = Math.pow(ndh, shine) * specStr * (1 - 0.75 * rgh);
        fr += (rr * ndl + sp) * lgt.intensity * att * lgt.r;
        fg += (rg * ndl + sp) * lgt.intensity * att * lgt.g;
        fb += (rb * ndl + sp) * lgt.intensity * att * lgt.b;
      }

      if (useRim) {
        const rx2 = (1 - lx) - gx, ry2 = -((1 - ly) - gy);
        const rdist = Math.sqrt(rx2 * rx2 + ry2 * ry2 + 0.09) || 1;
        const rndl = Math.max(0, (nx * rx2 + ny * ry2 + nz * 0.3) / rdist);
        const rint = 0.65 * Math.max(0, 1 - (rx2 * rx2 + ry2 * ry2) * 0.5);
        fr += rr * rndl * rint * 0.45;
        fg += rg * rndl * rint * 0.75;
        fb += rb * rndl * rint * 1.0;
      }
      if (em) {
        fr += (em[i] / 255) * emStr;
        fg += (em[i + 1] / 255) * emStr;
        fb += (em[i + 2] / 255) * emStr;
      }
      dst[i] = Math.min(255, Math.max(0, Math.round(fr * 255)));
      dst[i + 1] = Math.min(255, Math.max(0, Math.round(fg * 255)));
      dst[i + 2] = Math.min(255, Math.max(0, Math.round(fb * 255)));
      dst[i + 3] = 255;
    }
  }
  let off = state.wbMat.offCanvas;
  if (!off || off.width !== sz || off.height !== sz) {
    off = document.createElement("canvas");
    off.width = sz; off.height = sz;
    state.wbMat.offCanvas = off;
  }
  off.getContext("2d").putImageData(out, 0, 0);
  ctx.drawImage(off, 0, 0, w, h);

  // Light gizmo handles (1..4)
  prepLights.forEach((lgt, idx) => {
    const gxPx = lgt.x * w, gyPx = lgt.y * h;
    const active = idx === (state.wbMat.activeLightIdx || 0);
    ctx.strokeStyle = active ? "#fde68a" : "#94a3b8";
    ctx.lineWidth = active ? 2.2 : 1.4;
    ctx.beginPath(); ctx.arc(gxPx, gyPx, active ? 10 : 7, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = (lights[idx] && lights[idx].color) || "#ffd494";
    ctx.beginPath(); ctx.arc(gxPx, gyPx, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(String(idx + 1), gxPx + 10, gyPx + 4);
  });

  // Live Material Brush preview strokes + cursor ring
  const liveStrokes = state.wbMat.liveBrushStrokes || [];
  if (liveStrokes.length) {
    ctx.save();
    for (const st of liveStrokes) {
      const rPx = Math.max(4, Number(st.radius || 0.08) * w);
      ctx.beginPath();
      ctx.arc(st.x * w, st.y * h, rPx, 0, Math.PI * 2);
      ctx.fillStyle = st.mode === "erase"
        ? "rgba(248, 113, 113, 0.28)"
        : (st.channel === "emissive" ? "rgba(56, 189, 248, 0.34)" : "rgba(250, 204, 21, 0.28)");
      ctx.fill();
    }
    ctx.restore();
  }
  if (state.wbMat.brushHover && (document.getElementById("wbMatBrushModeSel")?.value || "").startsWith("paint_")) {
    const bh = state.wbMat.brushHover;
    const rad = Number(document.getElementById("wbMatBrushRadius")?.value || 0.08) * w;
    ctx.save();
    ctx.strokeStyle = "#38BDF8";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(bh.x * w, bh.y * h, Math.max(4, rad), 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
}

function _applyWbMatMeta(data) {
  const badge = document.getElementById("wbMatStatusBadge");
  const qaLine = document.getElementById("wbMatQaLine");
  if (!data || data.exists === false) {
    state.wbMat.meta = null;
    state.wbMat.imgs = {};
    state.wbMat.litCache = null;
    if (badge) { badge.textContent = "No Maps Yet"; badge.className = "pill"; }
    ["Normal", "Height", "Emissive", "Roughness"].forEach(k => {
      const img = document.getElementById(`wbMatThumb${k}`);
      if (img) img.removeAttribute("src");
    });
    if (qaLine) qaLine.textContent = "Click Generate Material Maps on any loaded sprite, prop, or tile.";
    renderWbLightCanvas();
    return;
  }
  state.wbMat.meta = data;
  if (badge) {
    badge.textContent = data.stale ? "Stale (Regenerate)" : "Maps Ready";
    badge.className = `pill ${data.stale ? "amber" : "teal"}`;
  }
  const qa = data.qa || {};
  if (qaLine) {
    qaLine.textContent = `${qa.width || "?"}×${qa.height || "?"} · ${qa.y_convention || "opengl_+y"} · Tile: ${qa.tile_mode ? "Wrap" : "Bevel"} · Mean Nz: ${qa.mean_normal_z ?? "?"} · Emissive: ${qa.emissive_coverage_pct ?? 0}%`;
  }
  const urls = data.map_urls || {};
  [["normal", "Normal"], ["height", "Height"], ["emissive", "Emissive"], ["roughness", "Roughness"]].forEach(([key, cap]) => {
    const thumb = document.getElementById(`wbMatThumb${cap}`);
    if (thumb && urls[key]) thumb.src = urls[key];
    if (urls[key]) {
      const im = new Image();
      im.onload = () => { if (key === "normal" || key === "emissive" || key === "roughness") _buildWbMatBuffers(); renderWbLightCanvas(); };
      im.src = urls[key];
      state.wbMat.imgs[key] = im;
    }
  });
}

async function loadWbMaterials() {
  if (!wbState.target) { _applyWbMatMeta(null); return; }
  try {
    const r = await fetch("/api/workbench/materials/get", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target: wbState.target }),
    });
    if (!r.ok) { _applyWbMatMeta(null); return; }
    _applyWbMatMeta(await r.json());
  } catch (_) {
    _applyWbMatMeta(null);
  }
}

async function generateWbMaterials() {
  if (!wbState.target) { showToast("Load a sprite, prop, or tile in Refine first", "err"); return; }
  const params = {
    normal_strength: Number(document.getElementById("wbMatStrength").value || 2.5),
    bevel_weight: Number(document.getElementById("wbMatBevel").value || 0.55),
    emissive_mode: document.getElementById("wbMatEmissiveMode").value || "auto_glow",
    emissive_threshold: Number(document.getElementById("wbMatEmissiveThresh").value || 0.72),
    tile_mode: document.getElementById("wbMatTileChk").checked,
    invert_y: document.getElementById("wbMatInvertYChk").checked,
  };
  const r = await fetch("/api/workbench/materials/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target, params }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const data = await r.json();
  _applyWbMatMeta({ exists: true, ...data });
  showToast("Generated 2D Normal, Height, Emissive & Roughness maps", "ok");
}

document.getElementById("wbMatGenerateBtn").onclick = generateWbMaterials;
document.getElementById("wbMatChannelSeg").addEventListener("click", (e) => {
  const b = e.target.closest("[data-matview]");
  if (!b) return;
  state.wbMat.channel = b.dataset.matview;
  document.querySelectorAll("#wbMatChannelSeg button").forEach(x => x.classList.toggle("active", x === b));
  renderWbLightCanvas();
});
document.getElementById("wbMatThumbsGrid").addEventListener("click", (e) => {
  const c = e.target.closest("[data-matcard]");
  if (!c) return;
  state.wbMat.channel = c.dataset.matcard;
  document.querySelectorAll("#wbMatChannelSeg button").forEach(x => x.classList.toggle("active", x.dataset.matview === state.wbMat.channel));
  renderWbLightCanvas();
});
[
  ["wbLightIntensity", "wbLightIntVal", 1],
  ["wbLightZ", "wbLightZVal", 2],
  ["wbAmbientInt", "wbAmbientVal", 2],
  ["wbSpecularStr", "wbSpecularVal", 2],
  ["wbEmissiveStr", "wbEmissiveVal", 2],
].forEach(([sid, vid, dec]) => {
  const s = document.getElementById(sid);
  if (!s) return;
  s.oninput = () => {
    const v = document.getElementById(vid);
    if (v) v.textContent = Number(s.value).toFixed(dec);
    if (sid === "wbLightIntensity") {
      const lights = _ensureWbLights();
      const idx = state.wbMat.activeLightIdx || 0;
      if (lights[idx]) lights[idx].intensity = Number(s.value);
    }
    renderWbLightCanvas();
  };
});
document.getElementById("wbLightColor").oninput = (e) => {
  const lights = _ensureWbLights();
  const idx = state.wbMat.activeLightIdx || 0;
  if (lights[idx]) lights[idx].color = e.target.value;
  renderWbLightCanvas();
};
const _lSlotSel = document.getElementById("wbLightSlotSel");
if (_lSlotSel) {
  _lSlotSel.onchange = (e) => {
    state.wbMat.activeLightIdx = Math.max(0, Number(e.target.value || 0));
    _syncWbLightSlotUi();
    renderWbLightCanvas();
  };
}
const _lAddBtn = document.getElementById("wbLightAddBtn");
if (_lAddBtn) {
  _lAddBtn.onclick = () => {
    const lights = _ensureWbLights();
    if (lights.length >= 4) { showToast("Maximum 4 point lights in preview rig", "err"); return; }
    const presets = ["#FFD494", "#7DD3FC", "#F472B6", "#86EFAC"];
    const idx = lights.length;
    lights.push({ x: 0.72, y: 0.30 + idx * 0.14, color: presets[idx % presets.length], intensity: 1.8 });
    state.wbMat.activeLightIdx = idx;
    _syncWbLightSlotUi();
    renderWbLightCanvas();
  };
}
const _lRemBtn = document.getElementById("wbLightRemBtn");
if (_lRemBtn) {
  _lRemBtn.onclick = () => {
    const lights = _ensureWbLights();
    if (lights.length <= 1) { showToast("Keep at least 1 primary light", "err"); return; }
    const idx = state.wbMat.activeLightIdx || 0;
    if (idx === 0) { showToast("Primary Light #1 cannot be removed", "err"); return; }
    lights.splice(idx, 1);
    state.wbMat.activeLightIdx = Math.max(0, idx - 1);
    _syncWbLightSlotUi();
    renderWbLightCanvas();
  };
}
document.getElementById("wbLightRimChk").onchange = () => renderWbLightCanvas();
function startWbOrbitLoop() {
  if (!state.wbMat.light.orbit || state.wbMat.orbitHandle || document.hidden || state.activeView !== "workbench") return;
  const tick = () => {
    if (!state.wbMat.light.orbit || document.hidden || state.activeView !== "workbench") {
      state.wbMat.orbitHandle = null;
      return;
    }
    state.wbMat.orbitAngle += 0.04;
    state.wbMat.light.x = 0.5 + Math.cos(state.wbMat.orbitAngle) * 0.34;
    state.wbMat.light.y = 0.5 + Math.sin(state.wbMat.orbitAngle) * 0.34;
    renderWbLightCanvas();
    state.wbMat.orbitHandle = requestAnimationFrame(tick);
  };
  state.wbMat.orbitHandle = requestAnimationFrame(tick);
}

document.getElementById("wbLightOrbitChk").onchange = (e) => {
  state.wbMat.light.orbit = e.target.checked;
  if (state.wbMat.light.orbit) startWbOrbitLoop();
};
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && state.wbMat.light.orbit && state.activeView === "workbench") startWbOrbitLoop();
});
(() => {
  const cv = document.getElementById("wbLightCanvas");
  if (!cv) return;
  let lightRafPending = false;
  let lastEv = null;
  let paintStrokes = [];
  const normPos = (ev) => {
    const rect = cv.getBoundingClientRect();
    return {
      x: Math.max(0.01, Math.min(0.99, (ev.clientX - rect.left) / Math.max(1, rect.width))),
      y: Math.max(0.01, Math.min(0.99, (ev.clientY - rect.top) / Math.max(1, rect.height))),
    };
  };
  const applyLight = (ev) => {
    const { x, y } = normPos(ev);
    const lights = _ensureWbLights();
    const idx = state.wbMat.activeLightIdx || 0;
    if (lights[idx]) { lights[idx].x = x; lights[idx].y = y; }
    if (idx === 0) { state.wbMat.light.x = x; state.wbMat.light.y = y; }
    renderWbLightCanvas();
  };
  const scheduleLight = (ev) => {
    lastEv = ev;
    if (lightRafPending) return;
    lightRafPending = true;
    requestAnimationFrame(() => {
      lightRafPending = false;
      if (lastEv) applyLight(lastEv);
    });
  };
  const brushMode = () => {
    const sel = document.getElementById("wbMatBrushModeSel");
    return sel ? sel.value : "relight";
  };
  const flushBrush = async () => {
    const modeVal = brushMode();
    if (!paintStrokes.length || !wbState.target || !modeVal.startsWith("paint_")) { paintStrokes = []; return; }
    const channel = modeVal.replace("paint_", "");
    const toSend = paintStrokes;
    paintStrokes = [];
    const r = await fetch("/api/workbench/materials/paint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target: wbState.target,
        channel,
        strokes: toSend,
        frameIndex: Number(wbState.frameIdx || 0),
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    _applyWbMatMeta({ exists: true, ...d });
    showToast(`Updated ${channel} material map`, "ok");
  };
  const recordStrokePt = (ev) => {
    const { x, y } = normPos(ev);
    const modeVal = brushMode();
    const channel = modeVal.replace("paint_", "");
    const rad = Number((document.getElementById("wbMatBrushRadius") && document.getElementById("wbMatBrushRadius").value) || 0.08);
    const val = Number((document.getElementById("wbMatBrushVal") && document.getElementById("wbMatBrushVal").value) || 0.9);
    const erase = Boolean(document.getElementById("wbMatBrushEraseChk") && document.getElementById("wbMatBrushEraseChk").checked);
    const pt = { x, y, radius: rad, value: val, mode: erase ? "erase" : "paint" };
    paintStrokes.push(pt);
    state.wbMat.liveBrushStrokes = [...(state.wbMat.liveBrushStrokes || []), { ...pt, channel }];
    renderWbLightCanvas();
  };
  let dragging = false;
  cv.addEventListener("pointerdown", (ev) => {
    dragging = true;
    if (brushMode().startsWith("paint_")) {
      paintStrokes = [];
      state.wbMat.liveBrushStrokes = [];
      recordStrokePt(ev);
    } else {
      applyLight(ev);
    }
  });
  cv.addEventListener("pointermove", (ev) => {
    if (brushMode().startsWith("paint_")) {
      state.wbMat.brushHover = normPos(ev);
      if (dragging) recordStrokePt(ev);
      else renderWbLightCanvas();
    } else if (dragging && !state.wbMat.light.orbit) {
      scheduleLight(ev);
    }
  });
  cv.addEventListener("pointerleave", () => {
    if (state.wbMat.brushHover) {
      state.wbMat.brushHover = null;
      renderWbLightCanvas();
    }
  });
  window.addEventListener("pointerup", () => {
    if (!dragging) return;
    dragging = false;
    state.wbMat.liveBrushStrokes = [];
    if (paintStrokes.length) flushBrush();
  });
})();

document.getElementById("wbMatExportBtn").onclick = async () => {
  if (!wbState.target) { showToast("Load a target asset first", "err"); return; }
  const engine = document.getElementById("wbMatExportEngine").value || "godot4";
  const r = await fetch("/api/workbench/materials/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: wbState.target, targetEngine: engine }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  document.getElementById("wbMatExportResult").innerHTML =
    `Exported (${esc(engine)}, ${res.files_count} files) → <a href="${esc(res.download_url)}" target="_blank" style="color:var(--accent)">Download ZIP</a>`;
  if (typeof openKitExportBanner === "function") {
    openKitExportBanner(`Exported 2D material bundle (${engine}: ${res.files_count} files) → ${res.pack_dir}`, res);
  }
  showToast(`Exported 2D material bundle (${engine})`, "ok");
};

// =========================================================================
// SLICE 18: CREATE HUB VS DEDICATED STUDIO PAGES, HASH ROUTING & KPI BAR
// (Loaded after app_core.js and app_studios.js so all studio helpers exist)
// =========================================================================
state.createMode = state.createMode || "hub";
let _ignoreHashTarget = null;
let _suppressHashPush = false;

const STUDIO_META = {
  characters: {
    title: "Characters & Creatures",
    desc: "Design hero sprites, pose kits, 4/8-direction turnarounds, and modular rigs aligned with your project style.",
    subs: {
      hero: { title: "Hero Sprites Studio", desc: "Design consistent primary game characters and creature sprites with cutout QA." },
      kit: { title: "Character Pose Kit Studio", desc: "Generate Front / Back / Attack reference pose sheets from an approved hero." },
      dir: { title: "4/8-Direction Turnaround Studio", desc: "Synthesize directional turnarounds, idle/walk/attack clips, compass previews, and engine packs." },
      mod: { title: "Modular Layered Character & Rig Studio", desc: "Bind swappable equipment slots onto reusable skeletal hierarchies with clean transition clips." },
    },
  },
  tilesets: {
    title: "Tilesets & Worlds Studio",
    desc: "Generate seamless 47-tile blob terrains, isometric diamonds, interactive autotile islands, and multi-engine maps.",
  },
  ui_kits: {
    title: "UI Kit Studio",
    desc: "Create cohesive panels, frames, 5-state buttons, slots, custom icons, and interactive HUD screens.",
    subs: {
      kit: { title: "UI Kit Studio", desc: "Generate coordinated 9-slice frames, slots, bars, buttons, and icon packs in one unified theme." },
      builder: { title: "Visual UI Layout Builder", desc: "Compose responsive HUD, inventory, shop, and dialogue screens with engine export." },
    },
  },
  vfx: {
    title: "VFX Flipbooks Studio",
    desc: "Produce Wan 2.2 spell bursts, slashes, auras, and seamless loop flipbook spritesheets.",
  },
  audio: {
    title: "Audio Lab",
    desc: "Self-contained game SFX generation, LUFS/peak mastering, Audio QA, and Godot 4 audio pack export.",
  },
  items: {
    title: "Items & Icons Studio",
    desc: "Generate crisp weapons, potions, relics, armor, and loot icons on clean transparent backgrounds.",
  },
  animations: {
    title: "Animations Studio",
    desc: "Turn still sprites or dual keyframes into clean idle, walk, attack, hurt, and jump spritesheets.",
  },
  environments: {
    title: "Environments & Props Studio",
    desc: "Build depth-layered parallax backdrops alongside isolated gameplay environment props.",
  },
};

function _pushRouteHash(target) {
  if (_suppressHashPush) return;
  const want = "#" + String(target || "create").replace(/^#/, "");
  if (window.location.hash === want) return;
  _ignoreHashTarget = want;
  window.location.hash = want;
}

function updateStudioPageHeader() {
  const titleEl = document.getElementById("studioPageTitle");
  const descEl = document.getElementById("studioPageDesc");
  if (!titleEl || !descEl) return;
  const meta = STUDIO_META[state.activeCategory] || STUDIO_META.characters;
  let title = meta.title;
  let desc = meta.desc;
  if (state.activeCategory === "characters" && meta.subs && meta.subs[state.charSubMode]) {
    title = meta.subs[state.charSubMode].title;
    desc = meta.subs[state.charSubMode].desc;
  } else if (state.activeCategory === "ui_kits" && meta.subs && meta.subs[state.uikSubMode]) {
    title = meta.subs[state.uikSubMode].title;
    desc = meta.subs[state.uikSubMode].desc;
  }
  titleEl.textContent = title;
  descEl.textContent = desc;
}

function updateStudioStageMode() {
  const liveStageEl = document.getElementById("studioLiveStage");
  if (!liveStageEl) return;
  const isStudio = state.createMode === "studio";
  const hasStage = isStudio;
  liveStageEl.classList.toggle("has-dedicated-stage", !!hasStage);
  if (typeof window.syncSlice41Stages === "function") window.syncSlice41Stages();
}

function updateActivityDrawerState(forceOpen) {
  const card = document.getElementById("studioStatusCard");
  const auxRow = document.getElementById("createHubAuxRow");
  const toggleBtn = document.getElementById("activityToggleBtn");
  const toggleText = document.getElementById("activityToggleText");
  const toggleDot = document.getElementById("activityDot");
  const badge = document.getElementById("jobBadge");
  const stepEl = document.getElementById("stepText");
  if (!card || !toggleBtn) return;

  const badgeTxt = badge ? badge.textContent.trim() : "IDLE";
  const stepTxt = stepEl ? stepEl.textContent.trim() : "Idle";
  const low = badgeTxt.toLowerCase();
  const busyTerms = ["run", "queue", "generat", "encode", "sample", "wan_high", "wan_low", "cutout", "pack", "reroll", "render", "export"];
  const isBusy = Boolean(state.job && state.job.running) || busyTerms.some(k => low.includes(k));
  if (!isBusy) state._drawerUserClosedWhileBusy = false;

  const queuePill = document.getElementById("topQueuePill");
  if (queuePill) {
    const qCount = state.queue ? (state.queue.queued_count || 0) : 0;
    queuePill.classList.toggle("has-active", isBusy || qCount > 0);
  }

  if (toggleText) {
    const prog = state._lastProgressSummary || null;
    toggleText.textContent = isBusy
      ? `Activity: ${prog && prog.shortTopbar ? prog.shortTopbar : (stepTxt && stepTxt !== "Idle" ? stepTxt : badgeTxt)}`
      : (prog && prog.tone === "done" ? `Activity: ${prog.shortTopbar}` : "Activity: Idle");
  }
  toggleBtn.classList.toggle("is-busy", isBusy);
  if (toggleDot) toggleDot.className = `dot ${isBusy ? "" : "ok"}`;

  const onHub = state.activeView === "create" && state.createMode !== "studio";
  if (onHub && auxRow) {
    if (card.parentElement !== auxRow) auxRow.prepend(card);
    card.classList.remove("drawer-floating", "drawer-open");
    if (state._logsDirty && typeof flushLogsToDom === "function") flushLogsToDom();
    return;
  }

  if (card.parentElement !== document.body) document.body.appendChild(card);
  card.classList.add("drawer-floating");
  if (typeof forceOpen === "boolean") {
    state.activityDrawerOpen = forceOpen;
    if (!forceOpen && isBusy) state._drawerUserClosedWhileBusy = true;
  } else if (isBusy && !state._drawerUserClosedWhileBusy) {
    state.activityDrawerOpen = true;
  }
  card.classList.toggle("drawer-open", !!state.activityDrawerOpen);
  if (state.activityDrawerOpen && state._logsDirty && typeof flushLogsToDom === "function") {
    flushLogsToDom();
  }
}

function syncCreatePageMode(opts = {}) {
  const viewCreate = document.getElementById("viewCreate");
  const isStudio = state.createMode === "studio";
  if (viewCreate) viewCreate.classList.toggle("studio-open", isStudio);
  if (state.activeView !== "create" || !isStudio) {
    document.querySelectorAll(".hub-cat-grid .cat-card.active, .studio-rail-btn.active").forEach(el => el.classList.remove("active"));
  }
  updateStudioStageMode();
  if (isStudio) updateStudioPageHeader();

  if (state.activeView === "create" && opts.pushHash !== false) {
    if (!isStudio) {
      _pushRouteHash("create");
    } else {
      let route = `studio/${state.activeCategory}`;
      if (state.activeCategory === "characters" && state.charSubMode) {
        route += `/${state.charSubMode}`;
      } else if (state.activeCategory === "ui_kits" && state.uikSubMode) {
        route += `/${state.uikSubMode}`;
      }
      _pushRouteHash(route);
    }
  }
  if (opts.scrollTop) {
    window.scrollTo({ top: 0, behavior: "instant" });
  }
  updateTopbarBreadcrumb();
  updateActivityDrawerState();
}

function openCreateHub(opts = {}) {
  if (document.activeElement && document.activeElement.closest(".sidebar, .hub-cat-grid")) {
    document.activeElement.blur();
  }
  state.createMode = "hub";
  _suppressHashPush = true;
  try {
    setActiveView("create");
  } finally {
    _suppressHashPush = false;
  }
  syncCreatePageMode({ scrollTop: opts.scrollTop !== false, pushHash: opts.pushHash !== false });
}

function openStudioPage(cat, sub = "", opts = {}) {
  if (document.activeElement && document.activeElement.closest(".sidebar, .hub-cat-grid")) {
    document.activeElement.blur();
  }
  const targetCat = STUDIO_META[cat] ? cat : "characters";
  state.createMode = "studio";
  if (targetCat === "characters" && sub) state.charSubMode = sub;
  if (targetCat === "ui_kits" && sub) state.uikSubMode = sub;
  _suppressHashPush = true;
  try {
    setActiveView("create");
    setActiveCategory(targetCat);
    if (targetCat === "characters" && sub && typeof setCharSubMode === "function") setCharSubMode(sub);
    if (targetCat === "ui_kits" && sub && typeof setUikSubMode === "function") setUikSubMode(sub);
  } finally {
    _suppressHashPush = false;
  }
  syncCreatePageMode({ scrollTop: opts.scrollTop !== false, pushHash: opts.pushHash !== false });
}

function updateTopbarBreadcrumb() {
  const bc = document.getElementById("topbarBreadcrumb");
  if (!bc) return;
  const activeProj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const viewLabels = {
    create: "Create Hub",
    library: "Asset Library",
    compare: "Compare Versions",
    workbench: "Refinement Workbench",
    scenes: "2D Scene Assembler",
    projects: "Projects & Style Bible",
  };
  const catLabels = {
    characters: "Characters & Creatures",
    items: "Items & Icons",
    animations: "Animations",
    ui_kits: state.uikSubMode === "builder" ? "UI Layout Builder" : "UI Kit Studio",
    tilesets: "World Tilesets",
    environments: "Environments & Props",
    vfx: "VFX Flipbooks",
    audio: "Audio Lab",
  };

  const segments = [];
  if (activeProj) segments.push({ label: activeProj.name, action: "proj" });
  if (state.activeView === "create") {
    if (state.createMode === "studio") {
      segments.push({ label: "Create Hub", action: "hub" });
      segments.push({ label: catLabels[state.activeCategory] || state.activeCategory });
      if (state.activeCategory === "characters") {
        const subMap = { hero: "Hero Sprites", kit: "Pose Kit", dir: "4/8-Dir Studio", mod: "Modular Rig" };
        if (subMap[state.charSubMode]) segments.push({ label: subMap[state.charSubMode] });
      }
    } else {
      segments.push({ label: "Create Hub" });
    }
  } else {
    segments.push({ label: viewLabels[state.activeView] || "Workspace" });
  }

  bc.innerHTML = segments
    .map((seg, idx) => {
      if (idx === segments.length - 1) return `<strong>${esc(seg.label)}</strong>`;
      if (seg.action === "hub") {
        return `<button type="button" class="bc-link" id="bcCreateHubBtn">${esc(seg.label)}</button><span class="bc-sep">›</span>`;
      }
      return `<span>${esc(seg.label)}</span><span class="bc-sep">›</span>`;
    })
    .join(" ");

  const hubBc = document.getElementById("bcCreateHubBtn");
  if (hubBc) hubBc.addEventListener("click", () => openCreateHub({ scrollTop: true }));

  document.querySelectorAll(".studio-rail-btn").forEach(btn => {
    const c = btn.dataset.railCat || "";
    const sm = btn.dataset.railSub || "";
    const subOk = !sm || (c === "characters" ? state.charSubMode === sm : (c === "ui_kits" ? state.uikSubMode === sm : true));
    const match = (
      state.activeView === "create"
      && state.createMode === "studio"
      && state.activeCategory === c
      && subOk
    );
    btn.classList.toggle("active", !!match);
  });
}

if (typeof setActiveView === "function") {
  const _origSetActiveView = setActiveView;
  setActiveView = function(view) {
    _origSetActiveView(view);
    if (view !== "create") {
      _pushRouteHash(view);
    }
    syncCreatePageMode({ pushHash: view === "create" });
  };
}
if (typeof setActiveCategory === "function") {
  const _origSetActiveCategory = setActiveCategory;
  setActiveCategory = function(cat) {
    _origSetActiveCategory(cat);
    state.createMode = "studio";
    syncCreatePageMode({ scrollTop: !_suppressHashPush });
  };
}
if (typeof setCharSubMode === "function") {
  const _origSetCharSubMode = setCharSubMode;
  setCharSubMode = function(sub) {
    _origSetCharSubMode(sub);
    syncCreatePageMode({});
  };
}
if (typeof setUikSubMode === "function") {
  const _origSetUikSubMode = setUikSubMode;
  setUikSubMode = function(sub) {
    _origSetUikSubMode(sub);
    syncCreatePageMode({});
  };
}
if (typeof updateProjectSwitcherAndBanner === "function") {
  const _origUpdateProjectSwitcherAndBanner = updateProjectSwitcherAndBanner;
  updateProjectSwitcherAndBanner = function() {
    _origUpdateProjectSwitcherAndBanner();
    updateTopbarBreadcrumb();
    if (typeof renderUnifiedLibrary === "function") renderUnifiedLibrary();
  };
}

// =========================================================================
// SLICE 19: UNIFIED MULTI-ASSET LIBRARY + 1-CLICK PIPELINE HANDOFFS
// =========================================================================
state.libUnifiedTab = state.libUnifiedTab || "all";

function _kitMatchesActiveProject(k, proj, listProp) {
  if (!proj) return true;
  if (k.project_id === proj.id) return true;
  if (listProp && Array.isArray(proj[listProp]) && proj[listProp].includes(k.id)) return true;
  return false;
}

function _kitNormalizedReview(k) {
  const rc = k && k.review_counts;
  if (rc && typeof rc === "object") {
    if ((rc.pending || 0) > 0) return "pending";
    if ((rc.approved || 0) > 0) return "approved";
    if ((rc.rejected || 0) > 0) return "rejected";
  }
  const rs = String((k && k.review_state) || "pending").toLowerCase();
  return (rs === "approved" || rs === "rejected") ? rs : "pending";
}

function _collectUnifiedKits(opts = {}) {
  const proj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const searchEl = document.getElementById("searchInput");
  const q = (!opts.ignoreFilter && searchEl) ? searchEl.value.trim().toLowerCase() : "";
  const flt = opts.ignoreFilter ? "all" : (state.filter || "all");
  const items = [];

  (state.directionalKits || []).forEach(k => {
    if (!_kitMatchesActiveProject(k, proj, "linked_directional_kits")) return;
    items.push({
      id: k.id,
      tab: "directional",
      openKind: "directional",
      badge: "4/8-Dir",
      title: k.name || k.id,
      preview: k.turnaround_sheet_url || "",
      meta: `${k.direction_mode || "4dir"} · ${(k.clips || []).length} clips`,
      review: k.review_state || "pending",
      _normReview: _kitNormalizedReview(k),
    });
  });

  (state.modularCharacters || []).forEach(k => {
    if (!_kitMatchesActiveProject(k, proj, "linked_modular_characters")) return;
    const loadCnt = k.loadouts ? Object.keys(k.loadouts).length : 0;
    items.push({
      id: k.id,
      tab: "modular",
      openKind: "modular",
      badge: "Modular Rig",
      title: k.name || k.id,
      preview: k.contact_sheet_url || "",
      meta: `${k.archetype || "humanoid"} · ${loadCnt} loadouts`,
      review: k.review_state || "pending",
      _normReview: _kitNormalizedReview(k),
    });
  });

  (state.worldKits || []).forEach(k => {
    if (!_kitMatchesActiveProject(k, proj, "linked_world_kits")) return;
    const compImg = ((k.components || []).find(c => c.preview_url) || {}).preview_url || "";
    items.push({
      id: k.id,
      tab: "worlds",
      openKind: "worlds",
      badge: "World Kit",
      title: k.name || k.id,
      preview: k.blob_atlas_url || k.iso_atlas_url || compImg,
      meta: `${k.perspective || "top_down"} · ${(k.components || []).length} parts`,
      review: k.review_state || `${k.review_counts ? `${k.review_counts.approved || 0} app` : "ready"}`,
      _normReview: _kitNormalizedReview(k),
    });
  });

  (state.uiKits || []).forEach(k => {
    if (!_kitMatchesActiveProject(k, proj, "linked_ui_kits")) return;
    const compImg = ((k.components || []).find(c => c.preview_url) || {}).preview_url || "";
    items.push({
      id: k.id,
      tab: "ui",
      openKind: "ui_kit",
      badge: "UI Kit",
      title: k.name || k.id,
      preview: compImg,
      meta: `${k.preset || "custom"} · ${(k.components || []).length} components`,
      review: `${(k.review_counts && k.review_counts.approved) || 0} app`,
      _normReview: _kitNormalizedReview(k),
    });
  });

  (state.uiLayouts || []).forEach(k => {
    if (!_kitMatchesActiveProject(k, proj, "linked_ui_layouts")) return;
    items.push({
      id: k.id,
      tab: "ui",
      openKind: "ui_layout",
      badge: "HUD Layout",
      title: k.name || k.id,
      preview: `/api/ui_layouts/${encodeURIComponent(k.id)}/preview.png`,
      meta: `${k.canvas_width || 1280}×${k.canvas_height || 720} · ${(k.elements || []).length} widgets`,
      review: k.qa && k.qa.grade ? `QA ${k.qa.grade}` : "ready",
      _normReview: "approved",
    });
  });

  (state.vfxKits || []).forEach(k => {
    if (!_kitMatchesActiveProject(k, proj, "linked_vfx_kits")) return;
    items.push({
      id: k.id,
      tab: "vfx",
      openKind: "vfx",
      badge: "VFX Flipbook",
      title: k.name || k.id,
      preview: k.gif_url || k.sheet_url || "",
      meta: `${k.effect_type || "burst"} · ${k.frame_count || 8}f`,
      review: k.review_state || "pending",
      _normReview: _kitNormalizedReview(k),
    });
  });

  return items.filter(it => {
    if (q && !`${it.title} ${it.badge} ${it.meta} ${it.id}`.toLowerCase().includes(q)) return false;
    if (flt === "approved" || flt === "pending" || flt === "rejected") {
      if (it._normReview !== flt) return false;
    } else if (flt === "still" || flt === "animation" || flt === "clipped" || flt === "flagged") {
      return false;
    }
    return true;
  });
}

function renderUnifiedLibrary() {
  const kitGrid = document.getElementById("unifiedKitGrid");
  const assetGrid = document.getElementById("assetGrid");
  if (!kitGrid || !assetGrid) return;

  const kits = _collectUnifiedKits();
  const spriteCount = typeof getVisibleAssets === "function" ? getVisibleAssets().length : state.assets.length;
  const counts = {
    all: spriteCount + kits.length,
    sprites: spriteCount,
    directional: kits.filter(x => x.tab === "directional").length,
    modular: kits.filter(x => x.tab === "modular").length,
    worlds: kits.filter(x => x.tab === "worlds").length,
    ui: kits.filter(x => x.tab === "ui").length,
    vfx: kits.filter(x => x.tab === "vfx").length,
  };

  const tabIdMap = {
    all: "libTabCntAll",
    sprites: "libTabCntSprites",
    directional: "libTabCntDir",
    modular: "libTabCntMod",
    worlds: "libTabCntWorlds",
    ui: "libTabCntUi",
    vfx: "libTabCntVfx",
  };
  Object.entries(tabIdMap).forEach(([k, domId]) => {
    const el = document.getElementById(domId);
    if (el) el.textContent = String(counts[k] || 0);
  });

  const tEl = document.getElementById("libStatTotal");
  if (tEl) {
    tEl.textContent = kits.length
      ? `${counts.all} (${spriteCount}s · ${kits.length}k)`
      : String(spriteCount);
  }

  document.querySelectorAll("#libUnifiedTabs [data-libtab]").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.libtab === state.libUnifiedTab);
  });

  const tab = state.libUnifiedTab || "all";
  const showKits = tab !== "sprites";
  const showSprites = tab === "all" || tab === "sprites";
  assetGrid.style.display = showSprites ? "" : "none";

  const visibleKits = tab === "all" ? kits : kits.filter(x => x.tab === tab);
  if (!showKits || (!visibleKits.length && tab === "all")) {
    kitGrid.innerHTML = "";
    return;
  }
  if (!visibleKits.length) {
    kitGrid.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--muted);padding:26px">No ${esc(tab)} creations match the active workspace or search filter.</div>`;
    return;
  }

  kitGrid.innerHTML = visibleKits.map(it => {
    const imgHtml = it.preview
      ? `<img src="${esc(it.preview)}" alt="${esc(it.title)}" loading="lazy">`
      : `<span class="field-hint">Preview ready in Studio</span>`;
    return `
      <article class="kit-lib-card">
        <div class="kit-lib-thumb">
          <span class="kit-lib-type">${esc(it.badge)}</span>
          ${imgHtml}
        </div>
        <div class="kit-lib-title" title="${esc(it.title)}">${esc(it.title)}</div>
        <div class="kit-lib-meta">${esc(it.meta)}</div>
        <div class="kit-lib-actions">
          <span class="pill">${esc(it.review)}</span>
          <button type="button" class="btn btn-primary btn-sm" style="margin-left:auto" data-open-kit-kind="${esc(it.openKind)}" data-open-kit-id="${esc(it.id)}">Open in Studio</button>
        </div>
      </article>
    `;
  }).join("");
}

if (typeof renderAssets === "function") {
  const _origRenderAssets = renderAssets;
  renderAssets = function() {
    _origRenderAssets();
    const kitsAll = _collectUnifiedKits({ ignoreFilter: true });
    const total = state.assets.length + kitsAll.length;
    const app = state.assets.filter(a => a.review_state === "approved").length
      + kitsAll.filter(k => k._normReview === "approved").length;
    const pend = state.assets.filter(a => !a.review_state || a.review_state === "pending").length
      + kitsAll.filter(k => k._normReview === "pending").length;
    const pct = total ? Math.round((app / total) * 100) : 0;
    const aEl = document.getElementById("libStatAppRate");
    const pEl = document.getElementById("libStatPending");
    const prEl = document.getElementById("libStatProj");
    if (aEl) aEl.textContent = `${pct}% (${app})`;
    if (pEl) pEl.textContent = String(pend);
    if (prEl) {
      const p = typeof getActiveProject === "function" ? getActiveProject() : null;
      prEl.textContent = p ? p.name : "All Jobs";
    }
    renderUnifiedLibrary();
  };
}

const _libTabsEl = document.getElementById("libUnifiedTabs");
if (_libTabsEl) {
  _libTabsEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-libtab]");
    if (!btn) return;
    state.libUnifiedTab = btn.dataset.libtab || "all";
    renderUnifiedLibrary();
  });
}

const _unifiedGridEl = document.getElementById("unifiedKitGrid");
if (_unifiedGridEl) {
  _unifiedGridEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-open-kit-kind]");
    if (!btn) return;
    const kind = btn.dataset.openKitKind;
    const id = btn.dataset.openKitId;
    if (kind === "directional") {
      state.selectedDirKitId = id;
      openStudioPage("characters", "dir", { scrollTop: true });
      if (typeof renderDirCharSelector === "function") renderDirCharSelector();
      if (typeof renderDirCharEditor === "function") renderDirCharEditor();
    } else if (kind === "modular") {
      state.selectedModCharId = id;
      openStudioPage("characters", "mod", { scrollTop: true });
      if (typeof renderModCharSelector === "function") renderModCharSelector();
      if (typeof renderModCharEditor === "function") renderModCharEditor();
    } else if (kind === "worlds") {
      state.selectedWorldKitId = id;
      openStudioPage("tilesets", "", { scrollTop: true });
      if (typeof renderWorldKitSelector === "function") renderWorldKitSelector();
      if (typeof renderWorldKitEditor === "function") renderWorldKitEditor();
    } else if (kind === "ui_kit") {
      state.selectedUiKitId = id;
      openStudioPage("ui_kits", "kit", { scrollTop: true });
      if (typeof renderUiKitSelector === "function") renderUiKitSelector();
      if (typeof renderUiKitEditor === "function") renderUiKitEditor();
    } else if (kind === "ui_layout") {
      state.selectedUiLayoutId = id;
      openStudioPage("ui_kits", "builder", { scrollTop: true });
      if (typeof renderUiLayoutSelectors === "function") renderUiLayoutSelectors();
      if (typeof renderUiLayoutBuilder === "function") renderUiLayoutBuilder();
    } else if (kind === "vfx") {
      state.selectedVfxKitId = id;
      openStudioPage("vfx", "", { scrollTop: true });
      if (typeof renderVfxKitSelector === "function") renderVfxKitSelector();
      if (typeof renderVfxKitEditor === "function") renderVfxKitEditor();
    }
  });
}

function _handoffAssetToDirStudio(key) {
  const asset = state.assets.find(a => assetKey(a) === key);
  if (!asset) return;
  openStudioPage("characters", "dir", { scrollTop: true });
  const val = `${asset.job_id || state.selectedJobId}||${asset.file}`;
  const sel = document.getElementById("dirSpriteSel");
  if (sel && [...sel.options].some(o => o.value === val)) sel.value = val;
  if (typeof updateSourceThumb === "function") updateSourceThumb("dirSpriteSel", "dirSrcPreview", "Hero");
  showToast(`Loaded "${asset.name}" into 4/8-Dir Studio`, "ok");
}

async function _handoffTargetToLighting(targetType, sourceId, itemId) {
  await openWorkbenchTarget({
    target_type: targetType || "job_still",
    source_id: sourceId || "",
    item_id: itemId || "",
  });
  setWbInspectorTab("lighting");
}

document.addEventListener("click", (e) => {
  const dirBtn = e.target.closest(".use-dir-btn, .strip-dir-btn");
  if (dirBtn) {
    e.stopPropagation();
    _handoffAssetToDirStudio(dirBtn.dataset.key);
    return;
  }
  const lightBtn = e.target.closest(".handoff-light-btn, .strip-light-btn");
  if (lightBtn) {
    e.stopPropagation();
    _handoffTargetToLighting(lightBtn.dataset.lightType, lightBtn.dataset.lightSource, lightBtn.dataset.lightItem);
  }
});

// =========================================================================
// SLICE 19: TABBED REFINE WORKBENCH, HOTKEYS, WHEEL ZOOM & ACTIVITY DRAWER
// =========================================================================
state.wbInspectorTab = state.wbInspectorTab || "cleanup";

function setWbInspectorTab(tab) {
  const next = ["cleanup", "pixel", "ai", "lighting", "all"].includes(tab) ? tab : "cleanup";
  state.wbInspectorTab = next;
  document.querySelectorAll("#wbInspectorTabs [data-wbtab-btn]").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.wbtabBtn === next);
  });
  document.querySelectorAll("#viewWorkbench [data-wbtab-panel]").forEach(card => {
    const panel = card.dataset.wbtabPanel || "always";
    const visible = next === "all" || panel === "always" || panel === next;
    card.classList.toggle("wb-tab-hidden", !visible);
  });
}

const _wbTabsEl = document.getElementById("wbInspectorTabs");
if (_wbTabsEl) {
  _wbTabsEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-wbtab-btn]");
    if (btn) setWbInspectorTab(btn.dataset.wbtabBtn);
  });
}

const _wbToolSegEl = document.getElementById("wbToolSeg");
if (_wbToolSegEl) {
  _wbToolSegEl.addEventListener("click", (e) => {
    const b = e.target.closest("[data-wbtool]");
    if (!b) return;
    const t = b.dataset.wbtool || "";
    if (t === "ai_mask") setWbInspectorTab("ai");
    else if (t.startsWith("pixel_")) setWbInspectorTab("pixel");
    else if (t === "erase" || t === "pivot") setWbInspectorTab("cleanup");
  });
}

const _wbShortBtn = document.getElementById("wbShortcutsBtn");
const _wbShortPop = document.getElementById("wbShortcutsPop");
if (_wbShortBtn && _wbShortPop) {
  _wbShortBtn.addEventListener("click", () => {
    const show = _wbShortPop.style.display === "none";
    _wbShortPop.style.display = show ? "flex" : "none";
  });
}

const _wbCanvasEl = document.getElementById("wbCanvas");
if (_wbCanvasEl) {
  _wbCanvasEl.addEventListener("wheel", (ev) => {
    const zoomSel = document.getElementById("wbZoomSel");
    if (!zoomSel || state.activeView !== "workbench") return;
    ev.preventDefault();
    const vals = [...zoomSel.options].map(o => Number(o.value || 1));
    const curIdx = Math.max(0, vals.indexOf(Number(zoomSel.value || 1)));
    const nextIdx = ev.deltaY < 0
      ? Math.min(vals.length - 1, curIdx + 1)
      : Math.max(0, curIdx - 1);
    if (nextIdx !== curIdx) {
      zoomSel.value = String(vals[nextIdx]);
      wbState.zoom = vals[nextIdx];
      if (typeof drawWorkbenchCanvas === "function") drawWorkbenchCanvas();
    }
  }, { passive: false });
}

document.addEventListener("keydown", (ev) => {
  if (state.activeView !== "workbench") return;
  const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (ev.target && ev.target.isContentEditable)) return;

  if ((ev.ctrlKey || ev.metaKey) && !ev.altKey) {
    const lk = ev.key.toLowerCase();
    if (lk === "z" && !ev.shiftKey) {
      ev.preventDefault();
      if (typeof window.wbClientUndo === "function" && window.wbClientUndo()) return;
      const b = document.getElementById("wbUndoBtn");
      if (b && !b.disabled) b.click();
      return;
    }
    if (lk === "y" || (lk === "z" && ev.shiftKey)) {
      ev.preventDefault();
      if (typeof window.wbClientRedo === "function" && window.wbClientRedo()) return;
      const b = document.getElementById("wbRedoBtn");
      if (b && !b.disabled) b.click();
      return;
    }
  }
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;

  const selectTool = (toolName) => {
    const btn = document.querySelector(`#wbToolSeg [data-wbtool="${toolName}"]`);
    if (btn) btn.click();
  };
  const key = ev.key;
  if (key === "b" || key === "B") selectTool("pixel_draw");
  else if (key === "e" || key === "E") selectTool("pixel_erase");
  else if (key === "m" || key === "M") selectTool("ai_mask");
  else if (key === "g" || key === "G") selectTool("pixel_fill");
  else if (key === "i" || key === "I") selectTool("pixel_pick");
  else if (key === "x" || key === "X") {
    document.getElementById("wbPxSwapColorBtn")?.click();
  } else if (key === "v" || key === "V") {
    const sr = document.getElementById("wbSplitRange");
    const sl = document.getElementById("wbSplitLabel");
    if (sr) {
      wbState.splitPct = Number(sr.value) >= 95 ? 50 : 100;
      sr.value = String(wbState.splitPct);
      if (sl) sl.textContent = `${wbState.splitPct}%`;
      if (typeof drawWorkbenchCanvas === "function") drawWorkbenchCanvas();
    }
  } else if (key === "[" || key === "]" || ev.code === "BracketLeft" || ev.code === "BracketRight") {
    const isInc = key === "]" || ev.code === "BracketRight";
    const bs = document.getElementById("wbBrushSize");
    if (bs) {
      const nv = Math.max(1, Math.min(20, Number(bs.value || 5) + (isInc ? 1 : -1)));
      bs.value = String(nv);
      bs.dispatchEvent(new Event("input", { bubbles: true }));
    }
  } else if (key === "?") {
    if (typeof openStudioModal === "function") openStudioModal("shortcutsModal");
    else if (_wbShortBtn) _wbShortBtn.click();
  } else if (key === "Escape") {
    if (wbState.pxMarquee || wbState.pxMarqueeFloat) {
      if (wbState.pxMarqueeFloat && wbState.pxMarquee && wbState.pxCanvas) {
        const pctx = (typeof window.wbGetActivePixelCtx === "function" && window.wbGetActivePixelCtx()) || wbState.pxCanvas.getContext("2d");
        pctx.imageSmoothingEnabled = false;
        pctx.drawImage(wbState.pxMarqueeFloat.canvas, wbState.pxMarquee.x0, wbState.pxMarquee.y0);
        wbState.pxDraftDirty = true;
        if (typeof window.wbCompositeLayers === "function") window.wbCompositeLayers();
      }
      wbState.pxMarqueeFloat = null;
      wbState.pxMarquee = null;
      if (typeof drawWorkbenchCanvas === "function") drawWorkbenchCanvas();
    }
  }
});

const _actToggle = document.getElementById("activityToggleBtn");
if (_actToggle) {
  _actToggle.addEventListener("click", () => {
    const card = document.getElementById("studioStatusCard");
    if (state.activeView === "create" && state.createMode !== "studio") {
      if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      return;
    }
    updateActivityDrawerState(!state.activityDrawerOpen);
  });
}
const _actClose = document.getElementById("activityDrawerCloseBtn");
if (_actClose) {
  _actClose.addEventListener("click", () => updateActivityDrawerState(false));
}
const _jobViewBtn = document.getElementById("jobViewResultBtn");
if (_jobViewBtn) {
  _jobViewBtn.addEventListener("click", async () => {
    const jid = (state._jobProgress && state._jobProgress.lastCompletedJobId) || (state.job && state.job.job_id) || "";
    if (jid) {
      state.selectedJobId = jid;
      const sel = document.getElementById("jobSelect");
      if (sel && [...sel.options].some(o => o.value === jid)) sel.value = jid;
    }
    if (typeof setActiveView === "function") setActiveView("library");
    if (typeof refreshActiveAssets === "function") await refreshActiveAssets();
    updateActivityDrawerState(false);
  });
}
const _badgeObsTarget = document.getElementById("jobBadge");
if (_badgeObsTarget && typeof MutationObserver === "function") {
  new MutationObserver(() => updateActivityDrawerState()).observe(_badgeObsTarget, {
    childList: true,
    characterData: true,
    subtree: true,
  });
}

setWbInspectorTab(state.wbInspectorTab);
updateActivityDrawerState();

const _navCreateBtnEl = document.getElementById("navCreateBtn");
if (_navCreateBtnEl) _navCreateBtnEl.onclick = () => openCreateHub({ scrollTop: true });
const _studioBackBtnEl = document.getElementById("studioBackHubBtn");
if (_studioBackBtnEl) _studioBackBtnEl.addEventListener("click", () => openCreateHub({ scrollTop: true }));
const _studioOpenLibEl = document.getElementById("studioOpenLibBtn");
if (_studioOpenLibEl) _studioOpenLibEl.addEventListener("click", () => setActiveView("library"));

document.querySelectorAll(".studio-rail-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const cat = btn.dataset.railCat || "characters";
    const sub = btn.dataset.railSub || "";
    openStudioPage(cat, sub, { scrollTop: true });
  });
});

function routeHeroPromptToStudio() {
  const inp = document.getElementById("heroQuickPromptInput");
  const raw = inp ? inp.value.trim() : "";
  if (!raw) {
    showToast("Type what you want to create (e.g. desert mage sprite, stone tiles, fire slash VFX, RPG inventory UI)", "warn");
    if (inp) inp.focus();
    return;
  }
  const low = raw.toLowerCase();
  let targetCat = "characters";
  if (/\b(vfx|spell|slash|explosion|aura|fireball|smoke|laser|burst)\b/.test(low)) {
    targetCat = "vfx";
  } else if (/\b(ui|hud|menu|inventory|dialogue|panel|button|bar)\b/.test(low)) {
    targetCat = "ui_kits";
  } else if (/\b(tile|tileset|floor|ground|terrain|brick|dungeon|cobble)\b/.test(low)) {
    targetCat = "tilesets";
  } else if (/\b(backdrop|environment|parallax|skyline|ruins|horizon|world)\b/.test(low)) {
    targetCat = "environments";
  } else if (/\b(potion|sword|dagger|shield|relic|chest|gem|ring|scroll|item|icon)\b/.test(low)) {
    targetCat = "items";
  }
  openStudioPage(targetCat, targetCat === "characters" ? "hero" : "", { scrollTop: true });
  if (targetCat === "vfx") {
    const vb = document.getElementById("vfxBriefInput");
    const vp = document.getElementById("vfxPromptInput");
    if (vb) vb.value = raw;
    if (vp) vp.value = raw;
  } else if (targetCat === "ui_kits") {
    const ub = document.getElementById("uikBriefInput");
    if (ub) ub.value = raw;
  } else if (targetCat === "tilesets" || targetCat === "environments") {
    const wb = document.getElementById("wkBriefInput");
    const wp = document.getElementById("wkPrimaryPrompt");
    if (wb) wb.value = raw;
    if (wp && targetCat === "tilesets") wp.value = raw;
  } else {
    const pr = document.getElementById("promptsInput");
    if (pr) {
      const hasColon = /^([a-z0-9_-]+)\s*:/i.test(raw);
      const slug = raw.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 20) || "hero_asset";
      pr.value = hasColon ? raw : `${slug}: ${raw}`;
      pr.focus();
    }
  }
  showToast(`Opened ${targetCat.replace("_", " ")} studio with your prompt — review options and click Generate`, "ok");
}
const _heroGenBtn = document.getElementById("heroQuickGenBtn");
if (_heroGenBtn) _heroGenBtn.addEventListener("click", routeHeroPromptToStudio);
const _heroPromptInp = document.getElementById("heroQuickPromptInput");
if (_heroPromptInp) {
  _heroPromptInp.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") { ev.preventDefault(); routeHeroPromptToStudio(); }
  });
}

function applyHashRoute() {
  const raw = String(window.location.hash || "").replace(/^#/, "").trim();
  if (!raw || raw === "create" || raw === "hub") {
    openCreateHub({ pushHash: false, scrollTop: false });
    return;
  }
  if (raw.startsWith("studio/")) {
    const parts = raw.slice(7).split("/");
    openStudioPage(parts[0] || "characters", parts[1] || "", { pushHash: false, scrollTop: true });
    return;
  }
  if (["library", "compare", "workbench", "scenes", "projects"].includes(raw)) {
    _suppressHashPush = true;
    try {
      setActiveView(raw);
    } finally {
      _suppressHashPush = false;
    }
    return;
  }
  openCreateHub({ pushHash: false, scrollTop: false });
}

window.addEventListener("hashchange", () => {
  if (_ignoreHashTarget && window.location.hash === _ignoreHashTarget) {
    _ignoreHashTarget = null;
    return;
  }
  _ignoreHashTarget = null;
  applyHashRoute();
});

applyHashRoute();

connectWs();

// Global Escape closes open modals and floating Activity Drawer
document.addEventListener("keydown", (ev) => {
  if (ev.key !== "Escape") return;
  if (document.querySelector(".lightbox.open")) {
    if (typeof closeAllStudioModals === "function") closeAllStudioModals();
    else document.querySelectorAll(".lightbox.open").forEach(el => { el.classList.remove("open"); el.setAttribute("aria-hidden", "true"); });
    return;
  }
  const drawer = document.getElementById("studioStatusCard");
  if (drawer && drawer.classList.contains("drawer-floating") && drawer.classList.contains("drawer-open")) {
    updateActivityDrawerState(false);
  }
});