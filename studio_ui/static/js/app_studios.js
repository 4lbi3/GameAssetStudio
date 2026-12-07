// =========================================================================
// WORLD KITS (TILESETS & ENVIRONMENTS) STUDIO
// =========================================================================
const wkImageCache = new Map();
function getCachedImg(url, onLoad) {
  if (!url) return null;
  const rec = wkImageCache.get(url);
  if (rec) {
    if (rec.loaded) return rec.img;
    return null;
  }
  const img = new Image();
  const entry = { img, loaded: false };
  img.onload = () => {
    entry.loaded = true;
    if (onLoad) onLoad();
  };
  img.src = url;
  wkImageCache.set(url, entry);
  return null;
}

function getSelectedWorldKit() {
  if (!state.worldKits.length) return null;
  const byId = state.worldKits.find(k => k.id === state.selectedWorldKitId);
  if (byId) return byId;
  const proj = getActiveProject();
  if (proj) {
    const byProj = state.worldKits.find(k => k.project_id === proj.id || (proj.linked_world_kits || []).includes(k.id));
    if (byProj) return byProj;
  }
  return state.worldKits[0];
}

function renderWorldPropsEditor() {
  const host = document.getElementById("wkPropsList");
  document.getElementById("wkPropCount").textContent = String(state.wkDraftProps.length);
  if (!state.wkDraftProps.length) {
    host.innerHTML = `<div class="field-hint" style="margin:2px 0">No props configured — generates seamless ground tiles, 16-mask autotile atlas, and optional backdrop.</div>`;
    return;
  }
  host.innerHTML = state.wkDraftProps.map((p, idx) => `
    <div class="uik-custom-icon-row">
      <input class="input" data-wkprop="name" data-idx="${idx}" value="${esc(p.name)}" placeholder="Prop name">
      <select class="input" data-wkprop="shape" data-idx="${idx}">
        <option value="crate" ${p.shape === "crate" ? "selected" : ""}>Box / Barrel</option>
        <option value="lantern" ${p.shape === "lantern" ? "selected" : ""}>Lantern / Beacon</option>
        <option value="pillar" ${p.shape === "pillar" ? "selected" : ""}>Pillar / Monolith</option>
        <option value="tree" ${p.shape === "tree" ? "selected" : ""}>Flora / Tree</option>
        <option value="rock" ${p.shape === "rock" ? "selected" : ""}>Rock / Terminal</option>
      </select>
      <input class="input" data-wkprop="prompt" data-idx="${idx}" value="${esc(p.prompt)}" placeholder="Isolated prop prompt">
      <button type="button" class="btn btn-danger btn-sm" data-wkprop-del="${idx}">×</button>
    </div>
  `).join("");
}

function renderWorldKitSelector() {
  const sel = document.getElementById("wkSelect");
  if (!state.worldKits.length) {
    sel.innerHTML = `<option value="">No World Kits generated yet</option>`;
    return;
  }
  const active = getSelectedWorldKit();
  if (active) state.selectedWorldKitId = active.id;
  sel.innerHTML = state.worldKits.map(k =>
    `<option value="${esc(k.id)}">${esc(k.name)} (${esc(k.perspective)} · ${esc(k.tile_size)}px · ${esc(k.status)})</option>`
  ).join("");
  if (state.selectedWorldKitId) sel.value = state.selectedWorldKitId;
}

function renderWorldPainter(kit) {
  const canvas = document.getElementById("wkCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const cols = 10, rows = 7, cell = 56;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!kit) {
    ctx.fillStyle = "#101620";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#8a99ad";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Generate or select a World Kit to paint live autotiles", canvas.width / 2, canvas.height / 2);
    return;
  }
  const comps = kit.components || [];
  const modeSel = document.getElementById("wkAtlasModeSel")?.value || (kit.perspective === "isometric" ? "iso" : "blob47");
  const atlasComp = comps.find(c => c.id === "atlas_autotile");
  const secComp = comps.find(c => c.id === "tile_secondary");
  const verBuster = encodeURIComponent(kit.updated_at || "0");
  const atlasImg = atlasComp && atlasComp.preview_url ? getCachedImg(`${atlasComp.preview_url}?v=${verBuster}`, () => renderWorldPainter(getSelectedWorldKit())) : null;
  const secImg = secComp && secComp.preview_url ? getCachedImg(`${secComp.preview_url}?v=${verBuster}`, () => renderWorldPainter(getSelectedWorldKit())) : null;
  const blobImg = kit.blob_atlas_url ? getCachedImg(`${kit.blob_atlas_url}?v=${verBuster}`, () => renderWorldPainter(getSelectedWorldKit())) : null;
  const isoImg = kit.iso_atlas_url ? getCachedImg(`${kit.iso_atlas_url}?v=${verBuster}`, () => renderWorldPainter(getSelectedWorldKit())) : null;
  const ts = Number(kit.tile_size || 128);
  ctx.imageSmoothingEnabled = !kit.pixel_crisp;

  const isPrimAt = (x, y) => x >= 0 && x < cols && y >= 0 && y < rows && Number(state.wkGrid[y][x]) === 1;
  const blobMaskAt = (x, y) => {
    let m = 0;
    const n = isPrimAt(x, y - 1), e = isPrimAt(x + 1, y), s = isPrimAt(x, y + 1), w = isPrimAt(x - 1, y);
    if (n) m |= 1;
    if (n && e && isPrimAt(x + 1, y - 1)) m |= 2;
    if (e) m |= 4;
    if (s && e && isPrimAt(x + 1, y + 1)) m |= 8;
    if (s) m |= 16;
    if (s && w && isPrimAt(x - 1, y + 1)) m |= 32;
    if (w) m |= 64;
    if (n && w && isPrimAt(x - 1, y - 1)) m |= 128;
    return _SC_BLOB_COORDS.canon(m);
  };
  const cardMaskAt = (x, y) => {
    let m = 0;
    if (isPrimAt(x, y - 1)) m |= 1;
    if (isPrimAt(x + 1, y)) m |= 2;
    if (isPrimAt(x, y + 1)) m |= 4;
    if (isPrimAt(x - 1, y)) m |= 8;
    return m;
  };

  if (modeSel === "iso" && isoImg && isoImg.width >= 256) {
    const tw = 44, th = 22;
    const ox = canvas.width * 0.5, oy = 34;
    const cellW = isoImg.width / 4, cellH = isoImg.height / 4;
    const dh = tw * (cellH / cellW);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cx = ox + (c - r) * (tw * 0.5);
        const cy = oy + (c + r) * (th * 0.5);
        const cm = state.wkGrid[r][c] ? cardMaskAt(c, r) : 0;
        const ax = cm % 4, ay = Math.floor(cm / 4);
        ctx.drawImage(isoImg, ax * cellW, ay * cellH, cellW, cellH, cx - tw * 0.5, cy - th * 0.5, tw, dh);
      }
    }
  } else {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = c * cell, y = r * cell;
        if (state.wkGrid[r][c] === 0) {
          if (secImg) ctx.drawImage(secImg, x, y, cell, cell);
          else { ctx.fillStyle = "#1c2d24"; ctx.fillRect(x, y, cell, cell); }
        } else if (modeSel === "blob47" && blobImg && blobImg.width >= 8 * ts) {
          const bm = blobMaskAt(c, r);
          const [bx, by] = _SC_BLOB_COORDS.lut.get(bm) || [0, 0];
          ctx.drawImage(blobImg, bx * ts, by * ts, ts, ts, x, y, cell, cell);
        } else if (atlasImg) {
          const mask = cardMaskAt(c, r);
          ctx.drawImage(atlasImg, (mask % 4) * ts, Math.floor(mask / 4) * ts, ts, ts, x, y, cell, cell);
        } else {
          ctx.fillStyle = "#485463";
          ctx.fillRect(x, y, cell, cell);
        }
        ctx.strokeStyle = "rgba(255,255,255,0.06)";
        ctx.strokeRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
      }
    }
  }
  const propComps = comps.filter(c => c.kind === "prop" && c.preview_url);
  propComps.slice(0, 2).forEach((pc, idx) => {
    const pImg = getCachedImg(`${pc.preview_url}?v=${verBuster}`, () => renderWorldPainter(getSelectedWorldKit()));
    if (pImg) {
      const px = (idx === 0 ? 2 : 7) * cell + 4;
      const py = 2 * cell - 8;
      ctx.drawImage(pImg, px, py, cell - 8, cell - 8);
    }
  });
}

function renderWorldKitEditor() {
  const kit = getSelectedWorldKit();
  if (!kit) {
    document.getElementById("wkEditorTitle").textContent = "World Kit Preview & Autotile Painter";
    document.getElementById("wkEditorMeta").textContent = "Describe a biome/world above or click Generate World Kit to build seamless tiles and interactive autotiles.";
    document.getElementById("wkComponentsGrid").innerHTML = "";
    document.getElementById("wkTileWrapPreview").style.backgroundImage = "";
    document.getElementById("wkBackdropPreviewWrap").style.display = "none";
    renderWorldPainter(null);
    return;
  }
  const rc = kit.review_counts || { approved: 0 };
  const comps = kit.components || [];
  document.getElementById("wkEditorTitle").textContent = kit.name;
  const colTxt = kit.collision_enabled === false ? "No Collisions" : "Collisions";
  const autoTxt = kit.autotile_mode || (kit.perspective === "isometric" ? "isometric_diamond" : "blob47");
  document.getElementById("wkEditorPerspBadge").textContent = `${kit.perspective} · ${kit.tile_size}px · ${autoTxt} · ${colTxt}${kit.pixel_crisp ? " · Pixel" : ""}`;
  document.getElementById("wkEditorStatusBadge").textContent = kit.status;
  document.getElementById("wkEditorRevBadge").textContent = `${rc.approved || 0}/${comps.length} Approved`;
  document.getElementById("wkEditorMeta").textContent = kit.description || `${comps.length} components · Ready for autotile paint & engine export.`;

  const qa = kit.qa_summary || {};
  document.getElementById("wkQaSummary").textContent = qa.checked_at
    ? `QA Avg ${qa.avg_score}/100 · Max Wrap Seam Δ ${qa.max_seam_delta} (target ≤ 26) · Flagged ${qa.flagged_count || 0}`
    : "Generating / awaiting QA metrics.";

  const ver = encodeURIComponent(kit.updated_at || "0");
  const prim = comps.find(c => c.id === "tile_primary");
  document.getElementById("wkTileWrapPreview").style.backgroundImage = prim && prim.preview_url ? `url("${prim.preview_url}?v=${ver}")` : "";

  const bd = comps.find(c => c.kind === "backdrop");
  const bdWrap = document.getElementById("wkBackdropPreviewWrap");
  if (bd && bd.preview_url) {
    bdWrap.style.display = "";
    document.getElementById("wkBackdropPreviewImg").src = `${bd.preview_url}?v=${ver}`;
  } else {
    bdWrap.style.display = "none";
  }

  const compCardsHtml = comps.map(c => {
    const rev = c.review_state || "pending";
    const who = rev === "approved" && c.approval_source ? ` · ${c.approval_source === "human" ? "Human" : "Agent"}` : "";
    const qaLine = c.seam_delta != null
      ? `QA ${c.qa_score ?? "—"}/100 · Seam Δ ${c.seam_delta}`
      : (c.foreground_pct != null ? `QA ${c.qa_score ?? "—"}/100 · FG ${c.foreground_pct}%` : `QA ${c.qa_score ?? "—"}/100`);
    const flagTxt = (c.qa_flags && c.qa_flags.length) ? ` · ${c.qa_flags.join(", ")}` : "";
    return `
      <div class="uik-comp-card">
        <div class="uik-comp-img">${c.preview_url ? `<img src="${esc(c.preview_url)}?v=${ver}" alt="${esc(c.name)}">` : `<span class="field-hint">${esc(c.status)}</span>`}</div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
          <strong style="font-size:12px">${esc(c.name)}</strong>
          <span class="pill ${rev === "approved" ? "teal" : (rev === "rejected" ? "err" : "")}">${esc(rev + who)}</span>
        </div>
        <div class="field-hint" style="margin:0;font-size:10.5px">${esc(c.kind)} · ${c.width || 0}×${c.height || 0} · ${esc(qaLine + flagTxt)}</div>
        <div style="display:flex;gap:5px;flex-wrap:wrap">
          <button type="button" class="btn btn-teal btn-sm" data-wkrev="approved" data-cid="${esc(c.id)}">Approve</button>
          <button type="button" class="btn btn-danger btn-sm" data-wkrev="rejected" data-cid="${esc(c.id)}">Reject</button>
          <button type="button" class="btn btn-sm" data-wkreroll="${esc(c.id)}">Reroll</button>
          <button type="button" class="btn btn-sm" data-wb-type="world_component" data-wb-source="${esc(kit.id)}" data-wb-item="${esc(c.id)}">Refine</button>
        </div>
      </div>
    `;
  }).join("");
  const derivedCards = [];
  if (kit.blob_atlas_url) {
    const u = `${kit.blob_atlas_url}?v=${ver}`;
    derivedCards.push(`
      <div class="uik-comp-card">
        <div class="uik-comp-img" style="cursor:pointer" data-wkpreview-url="${esc(u)}" data-wkpreview-title="${esc(kit.name)} · 47-Tile Blob Atlas"><img src="${esc(u)}" alt="47-Tile Blob Atlas"></div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
          <strong style="font-size:12px">47-Tile Wang Blob Atlas</strong>
          <span class="pill accent">blob47</span>
        </div>
        <div class="field-hint" style="margin:0;font-size:10.5px">Derived 8×6 atlas · Click Inspect to preview full-res</div>
        <div style="display:flex;gap:5px;flex-wrap:wrap">
          <button type="button" class="btn btn-sm" data-wkpreview-url="${esc(u)}" data-wkpreview-title="${esc(kit.name)} · 47-Tile Blob Atlas">Inspect</button>
        </div>
      </div>
    `);
  }
  if (kit.iso_atlas_url) {
    const u = `${kit.iso_atlas_url}?v=${ver}`;
    derivedCards.push(`
      <div class="uik-comp-card">
        <div class="uik-comp-img" style="cursor:pointer" data-wkpreview-url="${esc(u)}" data-wkpreview-title="${esc(kit.name)} · Isometric Atlas"><img src="${esc(u)}" alt="Isometric Diamond Atlas"></div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
          <strong style="font-size:12px">Isometric Diamond Atlas</strong>
          <span class="pill accent">iso</span>
        </div>
        <div class="field-hint" style="margin:0;font-size:10.5px">Derived 2:1 diamond atlas · Click Inspect to preview</div>
        <div style="display:flex;gap:5px;flex-wrap:wrap">
          <button type="button" class="btn btn-sm" data-wkpreview-url="${esc(u)}" data-wkpreview-title="${esc(kit.name)} · Isometric Atlas">Inspect</button>
        </div>
      </div>
    `);
  }
  document.getElementById("wkComponentsGrid").innerHTML = compCardsHtml + derivedCards.join("");
  renderWorldPainter(kit);
}

// =========================================================================
// VFX FLIPBOOK STUDIO
// =========================================================================
function getSelectedVfxKit() {
  if (!state.vfxKits.length) return null;
  const byId = state.vfxKits.find(k => k.id === state.selectedVfxKitId);
  if (byId) return byId;
  const proj = getActiveProject();
  if (proj) {
    const byProj = state.vfxKits.find(k => k.project_id === proj.id || (proj.linked_vfx_kits || []).includes(k.id));
    if (byProj) return byProj;
  }
  return state.vfxKits[0];
}

function renderVfxKitSelector() {
  const sel = document.getElementById("vfxSelect");
  if (!state.vfxKits.length) {
    sel.innerHTML = `<option value="">No VFX effects generated yet</option>`;
    return;
  }
  const active = getSelectedVfxKit();
  if (active) state.selectedVfxKitId = active.id;
  sel.innerHTML = state.vfxKits.map(k =>
    `<option value="${esc(k.id)}">${esc(k.name)} (${esc(k.effect_type)} · ${esc(k.frame_count)}f · ${esc(k.status)})</option>`
  ).join("");
  if (state.selectedVfxKitId) sel.value = state.selectedVfxKitId;
}

function drawVfxFrame() {
  const canvas = document.getElementById("vfxPlayerCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  if (state.vfxBg === "light") {
    ctx.fillStyle = "#e8eef5";
    ctx.fillRect(0, 0, W, H);
  } else if (state.vfxBg === "checker") {
    const sz = 20;
    for (let y = 0; y < H; y += sz) {
      for (let x = 0; x < W; x += sz) {
        ctx.fillStyle = ((x / sz + y / sz) % 2 === 0) ? "#232c3b" : "#161c27";
        ctx.fillRect(x, y, sz, sz);
      }
    }
  } else {
    ctx.fillStyle = "#0a0d12";
    ctx.fillRect(0, 0, W, H);
  }

  const kit = getSelectedVfxKit();
  if (!kit) return;
  const urls = kit.frame_urls || [];
  const total = urls.length || Number(kit.frame_count || 8);
  const idx = ((state.vfxFrameIdx % total) + total) % total;
  const rangeEl = document.getElementById("vfxFrameRange");
  rangeEl.max = String(Math.max(0, total - 1));
  rangeEl.value = String(idx);
  document.getElementById("vfxFrameLabel").textContent = `Frame ${idx + 1}/${total} · ${kit.fps || 16} FPS`;

  const url = urls[idx] ? `${urls[idx]}?v=${encodeURIComponent(kit.updated_at || "0")}` : "";
  const img = getCachedImg(url, () => drawVfxFrame());
  if (img) {
    ctx.save();
    ctx.imageSmoothingEnabled = !kit.pixel_crisp;
    ctx.globalCompositeOperation = (kit.blend_mode === "additive") ? "lighter" : "source-over";
    ctx.drawImage(img, 16, 16, W - 32, H - 32);
    ctx.restore();
  }
}

function ensureVfxLoop() {
  if (state.vfxAnimHandle !== null) return;
  const tick = (now) => {
    const isVfxView = state.activeView === "create" && state.activeCategory === "vfx";
    const kit = getSelectedVfxKit();
    if (!isVfxView || !state.vfxPlaying || document.hidden) {
      state.vfxAnimHandle = null;
      return;
    }
    if (kit) {
      const fps = Math.max(4, Math.min(60, Number(kit.fps || 16)));
      const interval = 1000 / fps;
      if (!state.vfxLastTickMs || (now - state.vfxLastTickMs) >= interval) {
        const total = (kit.frame_urls || []).length || Number(kit.frame_count || 8);
        state.vfxFrameIdx = (state.vfxFrameIdx + 1) % total;
        state.vfxLastTickMs = now;
        drawVfxFrame();
      }
    }
    state.vfxAnimHandle = requestAnimationFrame(tick);
  };
  state.vfxAnimHandle = requestAnimationFrame(tick);
}

function renderVfxKitEditor() {
  ensureVfxLoop();
  const kit = getSelectedVfxKit();
  if (!kit) {
    document.getElementById("vfxEditorTitle").textContent = "VFX Flipbook Studio & Preview";
    document.getElementById("vfxEditorMeta").textContent = "Describe an effect above or generate a VFX flipbook to preview animation frames and export SpriteFrames.";
    document.getElementById("vfxSheetImg").src = "";
    document.getElementById("vfxGifImg").src = "";
    document.getElementById("vfxQaMeta").textContent = "No VFX kit selected.";
    drawVfxFrame();
    return;
  }
  document.getElementById("vfxEditorTitle").textContent = kit.name;
  const srcLabel = kit.frame_source && kit.frame_source !== "procedural_kinematics" ? kit.frame_source : (kit.generation_mode || "kinematics");
  document.getElementById("vfxEditorTypeBadge").textContent = `${kit.effect_type} · ${kit.blend_mode} · ${srcLabel}${kit.loop ? " · loop" : ""}`;
  document.getElementById("vfxEditorStatusBadge").textContent = kit.status;
  const vWho = kit.review_state === "approved" && kit.approval_source ? ` · ${kit.approval_source === "human" ? "Human" : "Agent"}` : "";
  document.getElementById("vfxEditorRevBadge").textContent = (kit.review_state || "pending") + vWho;
  document.getElementById("vfxEditorRevBadge").className = `pill ${kit.review_state === "approved" ? "teal" : (kit.review_state === "rejected" ? "err" : "")}`;
  document.getElementById("vfxEditorMeta").textContent = kit.prompt || kit.description || `${kit.frame_count} frames @ ${kit.frame_size}px`;

  const ver = encodeURIComponent(kit.updated_at || "0");
  document.getElementById("vfxSheetImg").src = kit.sheet_url ? `${kit.sheet_url}?v=${ver}` : "";
  document.getElementById("vfxGifImg").src = kit.gif_url ? `${kit.gif_url}?v=${ver}` : "";

  const qa = kit.qa_summary || {};
  document.getElementById("vfxQaMeta").textContent = qa.checked_at
    ? `QA ${qa.score}/100 (${qa.grade}) · Motion Δ ${qa.motion_delta} · Shape Evo Δ ${qa.shape_evolution_delta ?? "—"} · Peak FG ${qa.peak_fg_pct}% · Tail FG ${qa.tail_fg_pct}%${kit.loop ? ` · Loop Seam Δ ${qa.loop_seam_delta}` : ""} · Clipped ${qa.clipped_frames || 0}${(qa.flags && qa.flags.length) ? ` · Flags: ${qa.flags.join(", ")}` : ""}`
    : "Generating / awaiting QA metrics.";
  (kit.frame_urls || []).forEach(u => getCachedImg(`${u}?v=${ver}`, () => drawVfxFrame()));
  drawVfxFrame();
}

// World Kit Form + Editor Events
document.getElementById("wkPropsList").addEventListener("input", (e) => {
  const el = e.target;
  const idx = Number(el.dataset.idx);
  const field = el.dataset.wkprop;
  if (!field || !state.wkDraftProps[idx]) return;
  state.wkDraftProps[idx][field] = el.value;
});
document.getElementById("wkPropsList").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-wkprop-del]");
  if (!btn) return;
  state.wkDraftProps.splice(Number(btn.dataset.wkpropDel), 1);
  renderWorldPropsEditor();
});
document.getElementById("wkAddPropBtn").onclick = () => {
  const n = state.wkDraftProps.length + 1;
  state.wkDraftProps.push({ id: `prop_custom_${n}`, name: `World Prop ${n}`, shape: "crate", prompt: "detailed 2D game world prop, isolated on white background" });
  renderWorldPropsEditor();
};
document.getElementById("wkClearPropsBtn").onclick = () => {
  state.wkDraftProps = [];
  renderWorldPropsEditor();
};
document.getElementById("wkSuggestBtn").onclick = async () => {
  const brief = document.getElementById("wkBriefInput").value.trim();
  const perspective = document.getElementById("wkPerspSel").value;
  if (!brief) { showToast("Describe your biome or environment first", "err"); return; }
  const r = await fetch("/api/world_kits/suggest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ brief, perspective }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const { suggestion } = await r.json();
  document.getElementById("wkNameInput").value = suggestion.name || "Custom World Kit";
  document.getElementById("wkPerspSel").value = suggestion.perspective || perspective;
  document.getElementById("wkTileSizeSel").value = String(suggestion.tile_size || 128);
  document.getElementById("wkPixelCrisp").checked = !!suggestion.pixel_crisp;
  document.getElementById("wkPrimaryPrompt").value = suggestion.primary_terrain_prompt || "";
  document.getElementById("wkSecondaryPrompt").value = suggestion.secondary_terrain_prompt || "";
  document.getElementById("wkBackdropPrompt").value = suggestion.backdrop_prompt || "";
  state.wkDraftProps = suggestion.props || [];
  renderWorldPropsEditor();
  showToast(`Applied open-ended world suggestion: ${suggestion.name}`, "ok");
};
document.getElementById("wkGenerateBtn").onclick = async () => {
  const proj = getActiveProject();
  const payload = {
    name: document.getElementById("wkNameInput").value.trim() || "Custom World Kit",
    description: document.getElementById("wkBriefInput").value.trim(),
    projectId: proj ? proj.id : "",
    perspective: document.getElementById("wkPerspSel").value,
    tileSize: Number(document.getElementById("wkTileSizeSel").value || 128),
    pixelCrisp: document.getElementById("wkPixelCrisp").checked,
    collisionEnabled: document.getElementById("wkCollisionEnabled").checked,
    primaryTerrainPrompt: document.getElementById("wkPrimaryPrompt").value.trim(),
    secondaryTerrainPrompt: document.getElementById("wkSecondaryPrompt").value.trim(),
    backdropPrompt: document.getElementById("wkBackdropPrompt").value.trim(),
    props: state.wkDraftProps,
    generateGpu: document.getElementById("wkGenModeSel").value !== "procedural",
    tier: state.tier,
    seed: Number(document.getElementById("wkSeedInput").value || 12101),
  };
  const r = await fetch("/api/world_kits/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedWorldKitId = res.world_kit.id;
  state.worldKits = [res.world_kit, ...state.worldKits.filter(k => k.id !== res.world_kit.id)];
  renderWorldKitSelector();
  renderWorldKitEditor();
  showToast(res.job_id ? `Queued GPU World Kit (${res.job_id})` : `Created World Kit ${res.world_kit.name}`, "ok");
};
document.getElementById("wkSelect").onchange = (e) => {
  state.selectedWorldKitId = e.target.value;
  renderWorldKitEditor();
};
const _wkAtlasModeEl = document.getElementById("wkAtlasModeSel");
if (_wkAtlasModeEl) _wkAtlasModeEl.onchange = () => renderWorldPainter(getSelectedWorldKit());
document.getElementById("wkResetGridBtn").onclick = () => {
  state.wkGrid = [
    [0,0,0,0,0,0,0,0,0,0],[0,1,1,1,1,0,0,1,1,0],[0,1,1,1,1,1,1,1,1,0],
    [0,1,1,1,1,1,1,1,0,0],[0,0,1,1,1,1,0,0,0,0],[0,0,0,1,1,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0]
  ];
  renderWorldPainter(getSelectedWorldKit());
};
document.getElementById("wkFillGridBtn").onclick = () => {
  state.wkGrid = Array.from({ length: 7 }, () => Array(10).fill(1));
  renderWorldPainter(getSelectedWorldKit());
};
(() => {
  const cv = document.getElementById("wkCanvas");
  const paintCell = (ev, setMode) => {
    const rect = cv.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    let c, r;
    const modeSel = document.getElementById("wkAtlasModeSel")?.value || "blob47";
    if (modeSel === "iso") {
      const px = (ev.clientX - rect.left) * (cv.width / rect.width);
      const py = (ev.clientY - rect.top) * (cv.height / rect.height);
      const tw = 44, th = 22;
      const ox = cv.width * 0.5, oy = 34;
      const dx = (px - ox) / (tw * 0.5);
      const dy = (py - oy) / (th * 0.5);
      c = Math.max(0, Math.min(9, Math.round((dx + dy) * 0.5)));
      r = Math.max(0, Math.min(6, Math.round((dy - dx) * 0.5)));
    } else {
      c = Math.max(0, Math.min(9, Math.floor(((ev.clientX - rect.left) / rect.width) * 10)));
      r = Math.max(0, Math.min(6, Math.floor(((ev.clientY - rect.top) / rect.height) * 7)));
    }
    if (setMode) state.wkPaintVal = state.wkGrid[r][c] ? 0 : 1;
    if (state.wkGrid[r][c] !== state.wkPaintVal) {
      state.wkGrid[r][c] = state.wkPaintVal;
      renderWorldPainter(getSelectedWorldKit());
    }
  };
  cv.addEventListener("pointerdown", (e) => { state.wkPainting = true; paintCell(e, true); });
  cv.addEventListener("pointermove", (e) => { if (state.wkPainting) paintCell(e, false); });
  window.addEventListener("pointerup", () => { state.wkPainting = false; });
})();
document.getElementById("wkComponentsGrid").addEventListener("click", async (e) => {
  const prevBtn = e.target.closest("[data-wkpreview-url]");
  if (prevBtn) {
    document.getElementById("lbTitle").textContent = prevBtn.dataset.wkpreviewTitle || "Atlas Preview";
    document.getElementById("lbImg").src = prevBtn.dataset.wkpreviewUrl;
    document.getElementById("lbLinks").innerHTML = "";
    document.getElementById("lbMeta").textContent = "Derived autotile / world kit atlas preview";
    document.getElementById("lightbox").classList.add("open");
    return;
  }
  const rerollBtn = e.target.closest("[data-wkreroll]");
  if (rerollBtn) {
    const kit = getSelectedWorldKit();
    if (!kit) return;
    const cid = rerollBtn.dataset.wkreroll;
    const r = await fetch(`/api/world_kits/${encodeURIComponent(kit.id)}/components/${encodeURIComponent(cid)}/reroll`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    state.worldKits = state.worldKits.map(k => k.id === kit.id ? d.world_kit : k);
    renderWorldKitEditor();
    showToast(`Rerolled ${cid} & rebuilt atlases`, "ok");
    return;
  }
  const btn = e.target.closest("[data-wkrev]");
  if (!btn) return;
  const kit = getSelectedWorldKit();
  if (!kit) return;
  const r = await fetch(`/api/world_kits/${encodeURIComponent(kit.id)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ componentIds: [btn.dataset.cid], state: btn.dataset.wkrev, updatedBy: "user" }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.worldKits = state.worldKits.map(k => k.id === kit.id ? d.world_kit : k);
  renderWorldKitEditor();
});
document.getElementById("wkApproveAllBtn").onclick = async () => {
  const kit = getSelectedWorldKit();
  if (!kit) return;
  const readyIds = (kit.components || []).filter(c => c.status === "ready").map(c => c.id);
  if (!readyIds.length) return;
  const r = await fetch(`/api/world_kits/${encodeURIComponent(kit.id)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ componentIds: readyIds, state: "approved", updatedBy: "user", note: "Approved via World Kit Editor" }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.worldKits = state.worldKits.map(k => k.id === kit.id ? d.world_kit : k);
  renderWorldKitEditor();
  showToast(`Approved all ${readyIds.length} ready world components`, "ok");
};
document.getElementById("wkExportBtn").onclick = async () => {
  const kit = getSelectedWorldKit();
  if (!kit) return;
  const engine = document.getElementById("wkExportEngine").value || "godot4";
  const approvedOnly = document.getElementById("wkExportApprovedOnly").checked;
  const r = await fetch(`/api/world_kits/${encodeURIComponent(kit.id)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ targetEngine: engine, approvedOnly }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  openKitExportBanner(`Exported ${kit.name} (${engine}: ${res.components_exported} assets) → ${res.pack_dir}`, res);
};

// VFX Studio Form + Player Events
document.getElementById("vfxSuggestBtn").onclick = async () => {
  const brief = document.getElementById("vfxBriefInput").value.trim();
  if (!brief) { showToast("Describe your spell, slash, or VFX effect first", "err"); return; }
  const r = await fetch("/api/vfx_kits/suggest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ brief }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const { suggestion } = await r.json();
  document.getElementById("vfxNameInput").value = suggestion.name || "Energy VFX";
  document.getElementById("vfxTypeSel").value = suggestion.effect_type || "burst";
  document.getElementById("vfxBlendSel").value = suggestion.blend_mode || "additive";
  document.getElementById("vfxFramesSel").value = String(suggestion.frame_count || 8);
  document.getElementById("vfxSizeSel").value = String(suggestion.frame_size || 256);
  document.getElementById("vfxFpsInput").value = String(suggestion.fps || 16);
  document.getElementById("vfxLoopChk").checked = !!suggestion.loop;
  document.getElementById("vfxPixelCrisp").checked = !!suggestion.pixel_crisp;
  document.getElementById("vfxColPrimary").value = suggestion.primary_color || "#38BDF8";
  document.getElementById("vfxColSecondary").value = suggestion.secondary_color || "#FDE68A";
  document.getElementById("vfxPromptInput").value = suggestion.prompt || "";
  showToast(`Applied VFX suggestion: ${suggestion.name}`, "ok");
};
document.getElementById("vfxGenerateBtn").onclick = async () => {
  const proj = getActiveProject();
  const vfxModeVal = document.getElementById("vfxGenModeSel").value || "auto";
  const payload = {
    name: document.getElementById("vfxNameInput").value.trim() || "Energy VFX",
    description: document.getElementById("vfxBriefInput").value.trim(),
    projectId: proj ? proj.id : "",
    effectType: document.getElementById("vfxTypeSel").value,
    blendMode: document.getElementById("vfxBlendSel").value,
    generationMode: vfxModeVal === "procedural" ? "fast_kinematics" : vfxModeVal,
    atlasLayout: (document.getElementById("vfxAtlasLayoutSel") || { value: "strip" }).value,
    frameCount: Number(document.getElementById("vfxFramesSel").value || 8),
    frameSize: Number(document.getElementById("vfxSizeSel").value || 256),
    fps: Number(document.getElementById("vfxFpsInput").value || 16),
    loop: document.getElementById("vfxLoopChk").checked,
    pixelCrisp: document.getElementById("vfxPixelCrisp").checked,
    primaryColor: document.getElementById("vfxColPrimary").value,
    secondaryColor: document.getElementById("vfxColSecondary").value,
    prompt: document.getElementById("vfxPromptInput").value.trim(),
    generateGpu: vfxModeVal !== "procedural",
    tier: state.tier,
    seed: Number(document.getElementById("vfxSeedInput").value || 13101),
  };
  const r = await fetch("/api/vfx_kits/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedVfxKitId = res.vfx_kit.id;
  state.vfxKits = [res.vfx_kit, ...state.vfxKits.filter(k => k.id !== res.vfx_kit.id)];
  state.vfxFrameIdx = 0;
  renderVfxKitSelector();
  renderVfxKitEditor();
  showToast(res.job_id ? `Queued GPU VFX Flipbook (${res.job_id})` : `Created VFX Kit ${res.vfx_kit.name}`, "ok");
};
document.getElementById("vfxSelect").onchange = (e) => {
  state.selectedVfxKitId = e.target.value;
  state.vfxFrameIdx = 0;
  renderVfxKitEditor();
};
document.getElementById("vfxBgSeg").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-vfxbg]");
  if (!btn) return;
  state.vfxBg = btn.dataset.vfxbg;
  document.querySelectorAll("#vfxBgSeg button").forEach(b => b.classList.toggle("active", b === btn));
  drawVfxFrame();
});
document.getElementById("vfxPlayBtn").onclick = () => {
  state.vfxPlaying = !state.vfxPlaying;
  document.getElementById("vfxPlayBtn").textContent = state.vfxPlaying ? "Pause" : "Play";
  if (state.vfxPlaying) ensureVfxLoop();
};
document.getElementById("vfxFrameRange").oninput = (e) => {
  state.vfxPlaying = false;
  document.getElementById("vfxPlayBtn").textContent = "Play";
  state.vfxFrameIdx = Number(e.target.value || 0);
  drawVfxFrame();
};
async function reviewSelectedVfx(nextState) {
  const kit = getSelectedVfxKit();
  if (!kit) return;
  const r = await fetch(`/api/vfx_kits/${encodeURIComponent(kit.id)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ state: nextState, updatedBy: "user" }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.vfxKits = state.vfxKits.map(k => k.id === kit.id ? d.vfx_kit : k);
  renderVfxKitEditor();
  showToast(`Marked VFX ${kit.name} as ${nextState}`, "ok");
}
document.getElementById("vfxApproveBtn").onclick = () => reviewSelectedVfx("approved");
document.getElementById("vfxRejectBtn").onclick = () => reviewSelectedVfx("rejected");
document.getElementById("vfxExportBtn").onclick = async () => {
  const kit = getSelectedVfxKit();
  if (!kit) return;
  const engine = document.getElementById("vfxExportEngine").value || "godot4";
  const approvedOnly = document.getElementById("vfxExportApprovedOnly").checked;
  const r = await fetch(`/api/vfx_kits/${encodeURIComponent(kit.id)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ targetEngine: engine, approvedOnly }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  openKitExportBanner(`Exported ${kit.name} (${engine}: ${res.frames_exported} frames @ ${kit.fps} FPS) → ${res.pack_dir}`, res);
};


// =========================================================================
// 2D SCENE ASSEMBLER & PLAYABLE PREVIEW
// =========================================================================
function getSelectedScene() {
  if (!state.scenes.length) return null;
  const byId = state.scenes.find(s => s.id === state.selectedSceneId);
  if (byId) return byId;
  const proj = getActiveProject();
  if (proj) {
    const byProj = state.scenes.find(s => s.project_id === proj.id || (proj.linked_scenes || []).includes(s.id));
    if (byProj) return byProj;
  }
  return state.scenes[0];
}

function renderScenesView() {
  const worldSel = document.getElementById("scWorldSel");
  const curW = worldSel.value;
  worldSel.innerHTML = state.worldKits.length
    ? state.worldKits.map(w => `<option value="${esc(w.id)}">${esc(w.name)} (${esc(w.perspective)} · ${w.tile_size}px)</option>`).join("")
    : `<option value="">No World Kits available</option>`;
  if (curW && state.worldKits.some(w => w.id === curW)) worldSel.value = curW;

  const charSel = document.getElementById("scCharSel");
  const curC = charSel.value;
  const dirOpts = (state.directionalKits || [])
    .filter(k => k.status === "ready")
    .map(k => `<option value="dir:${esc(k.id)}">Directional (${esc(k.direction_mode)}): ${esc(k.name)}</option>`);
  const legacyOpts = (state.characters || []).map(c => `<option value="${esc(c.character_id)}">${esc(c.display_name || c.character_id)}</option>`);
  const charOpts = [`<option value="">Procedural Explorer Token</option>`, ...dirOpts, ...legacyOpts];
  charSel.innerHTML = charOpts.join("");
  if (curC) charSel.value = curC;

  const vfxOpts = [`<option value="">None</option>`].concat(
    (state.vfxKits || []).map(v => `<option value="${esc(v.id)}">${esc(v.name)} (${esc(v.effect_type)})</option>`)
  );
  const actSel = document.getElementById("scActionVfxSel");
  const ambSel = document.getElementById("scAmbientVfxSel");
  const curAct = actSel.value, curAmb = ambSel.value;
  actSel.innerHTML = vfxOpts.join("");
  ambSel.innerHTML = vfxOpts.join("");
  if (curAct) actSel.value = curAct;
  else if (state.vfxKits.length) actSel.value = state.vfxKits[0].id;
  if (curAmb) ambSel.value = curAmb;

  const uiSel = document.getElementById("scUiHudSel");
  const curU = uiSel.value;
  uiSel.innerHTML = [`<option value="">Minimal Label Only</option>`]
    .concat((state.uiKits || []).map(u => `<option value="${esc(u.id)}">${esc(u.name)}</option>`)).join("");
  if (curU) uiSel.value = curU;

  const bgmSel = document.getElementById("scBgmKitSel");
  if (bgmSel) {
    const curB = bgmSel.value;
    const musics = (state.audioKits || []).filter(k => (k.category === "music" || k.category === "ambient") && (k.takes || []).length > 0);
    bgmSel.innerHTML = [`<option value="">No Stage BGM</option>`]
      .concat(musics.map(m => `<option value="${esc(m.id)}">${esc(m.name)} (${esc(m.bpm || 120)} BPM)</option>`)).join("");
    if (curB && musics.some(m => m.id === curB)) bgmSel.value = curB;
  }

  const savedSel = document.getElementById("scSavedSel");
  const active = getSelectedScene();
  if (active) state.selectedSceneId = active.id;
  savedSel.innerHTML = state.scenes.length
    ? state.scenes.map(s => `<option value="${esc(s.id)}">${esc(s.name)} (${esc(s.perspective)})</option>`).join("")
    : `<option value="">No scenes assembled yet</option>`;
  if (state.selectedSceneId) savedSel.value = state.selectedSceneId;

  document.getElementById("scSavedList").innerHTML = state.scenes.length
    ? state.scenes.map(s => `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:7px 9px;border:1px solid ${active && s.id === active.id ? "var(--accent)" : "var(--line)"};border-radius:8px;background:var(--bg-elev)">
        <div style="min-width:0">
          <div style="font-size:12.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(s.name)}</div>
          <div class="field-hint" style="margin:0;font-size:11px">${esc(s.perspective)} · World: ${esc(s.world_kit_id)}${s.vfx_bindings?.action ? ` · VFX: ${esc(s.vfx_bindings.action)}` : ""}</div>
        </div>
        <button type="button" class="btn btn-sm" data-sc-open="${esc(s.id)}">Open</button>
      </div>`).join("")
    : `<div class="field-hint" style="margin:0">No scenes assembled yet. Pick a World Kit &amp; Character on the left and click Assemble.</div>`;

  renderSceneDetails(active);
}

const _SC_BLOB_COORDS = (() => {
  const canon = (m) => {
    let out = m & 255;
    if (!((out & 1) && (out & 4))) out &= ~2;
    if (!((out & 16) && (out & 4))) out &= ~8;
    if (!((out & 16) && (out & 64))) out &= ~32;
    if (!((out & 1) && (out & 64))) out &= ~128;
    return out;
  };
  const masks = Array.from(new Set(Array.from({ length: 256 }, (_, i) => canon(i)))).sort((a, b) => a - b);
  const lut = new Map();
  masks.forEach((m, idx) => lut.set(m, [idx % 8, Math.floor(idx / 8)]));
  return { canon, lut };
})();

const _scUndoStack = [];
const _scRedoStack = [];
let _scDraftDirty = false;
window._isSceneDraftDirty = () => _scDraftDirty;
window._markSceneDraftDirty = () => { _scDraftDirty = true; };
function _pushSceneHistory(sc) {
  if (!sc || !sc.tile_grid) return;
  _scDraftDirty = true;
  _scUndoStack.push({
    sceneId: sc.id,
    grid: sc.tile_grid.map(r => r.slice()),
    player: sc.player ? { ...sc.player } : {},
    props: Array.isArray(sc.props) ? sc.props.map(p => ({ ...p })) : [],
    entities: Array.isArray(sc.entities) ? sc.entities.map(e => ({ ...e })) : [],
    collisions: Array.isArray(sc.collisions) ? sc.collisions.map(c => ({ ...c })) : [],
  });
  if (_scUndoStack.length > 50) _scUndoStack.shift();
  _scRedoStack.length = 0;
}

function renderSceneDetails(sc) {
  const qaPill = document.getElementById("scQaBadge");
  if (!sc) {
    document.getElementById("scTitle").textContent = "Assembled Scene Preview";
    document.getElementById("scMeta").textContent = "Assemble or select a scene to edit its tile grid, spawn point, and export to Godot 4.";
    document.getElementById("scPerspBadge").textContent = "—";
    document.getElementById("scColBadge").textContent = "—";
    if (qaPill) { qaPill.textContent = "QA —"; qaPill.className = "pill"; }
    renderSceneCanvas(null);
    return;
  }
  document.getElementById("scTitle").textContent = sc.name;
  const pl = sc.player || {};
  document.getElementById("scMeta").textContent = `World: ${sc.world_kit_id} · Player: ${pl.name || "Explorer"} (pivot ${pl.pivot_x}, ${pl.pivot_y}) · Action VFX: ${sc.vfx_bindings?.action || "none"}`;
  document.getElementById("scPerspBadge").textContent = `${sc.perspective} · ${sc.tile_size}px · ${sc.autotile_mode || "blob47"}`;
  document.getElementById("scColBadge").textContent = sc.collision_enabled !== false ? "Collisions ON" : "Collisions OFF";
  const wInp = document.getElementById("scMapWInput");
  const hInp = document.getElementById("scMapHInput");
  if (wInp && sc.tile_grid?.[0]) wInp.value = String(sc.tile_grid[0].length);
  if (hInp && sc.tile_grid) hInp.value = String(sc.tile_grid.length);
  const bgmSel = document.getElementById("scBgmKitSel");
  if (bgmSel) {
    const bId = (sc.audio && sc.audio.bgm_kit_id) || "";
    bgmSel.value = Array.from(bgmSel.options).some(o => o.value === bId) ? bId : "";
  }
  if (qaPill) {
    const q = sc.qa_summary;
    if (q && q.score != null) {
      qaPill.textContent = `QA ${q.score}/100 (${q.grade})${q.flags?.length ? " · " + q.flags[0] : ""}`;
      qaPill.className = "pill " + (q.score >= 85 ? "teal" : "accent");
    } else {
      qaPill.textContent = "QA —";
      qaPill.className = "pill";
    }
  }
  renderSceneCanvas(sc);
}

function renderSceneCanvas(sc) {
  const cv = document.getElementById("scPreviewCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const layersOn = window._scProState?.layers || null;
  if (!window._scProState) {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0e1520";
    ctx.fillRect(0, 0, W, H);
  }
  if (!sc || !sc.tile_grid || !sc.tile_grid.length) {
    ctx.fillStyle = "#8a99ad";
    ctx.font = "14px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Assemble a scene to preview playable terrain, collisions, props, and VFX", W / 2, H / 2);
    return;
  }

  const world = state.worldKits.find(w => w.id === sc.world_kit_id);
  const comps = world ? (world.components || []) : [];
  const prim = comps.find(c => c.id === "tile_primary");
  const sec = comps.find(c => c.id === "tile_secondary");
  const blobC = comps.find(c => c.id === "atlas_blob");
  const autoC = comps.find(c => c.id === "atlas_autotile");
  const isoC = comps.find(c => c.id === "atlas_iso");
  const bd = comps.find(c => c.id === "backdrop_parallax");
  const ver = world ? encodeURIComponent(world.updated_at || "0") : "0";
  const primImg = prim && prim.preview_url ? getCachedImg(`${prim.preview_url}?v=${ver}`, () => renderSceneCanvas(getSelectedScene())) : null;
  const secImg = sec && sec.preview_url ? getCachedImg(`${sec.preview_url}?v=${ver}`, () => renderSceneCanvas(getSelectedScene())) : null;
  const blobUrl = (world && world.blob_atlas_url) || (blobC && blobC.preview_url) || "";
  const autoUrl = (autoC && autoC.preview_url) || "";
  const isoUrl = (world && world.iso_atlas_url) || (isoC && isoC.preview_url) || "";
  const blobImg = blobUrl ? getCachedImg(`${blobUrl}?v=${ver}`, () => renderSceneCanvas(getSelectedScene())) : null;
  const autoImg = autoUrl ? getCachedImg(`${autoUrl}?v=${ver}`, () => renderSceneCanvas(getSelectedScene())) : null;
  const isoImg = isoUrl ? getCachedImg(`${isoUrl}?v=${ver}`, () => renderSceneCanvas(getSelectedScene())) : null;
  const bdImg = bd && bd.preview_url ? getCachedImg(`${bd.preview_url}?v=${ver}`, () => renderSceneCanvas(getSelectedScene())) : null;

  if (bdImg && (!layersOn || layersOn.backdrop !== false)) {
    ctx.save();
    ctx.globalAlpha = sc.perspective === "side_scroller" ? 0.65 : 0.25;
    ctx.drawImage(bdImg, 0, 0, W, H);
    ctx.restore();
  }

  const grid = sc.tile_grid;
  const rows = grid.length;
  const cols = grid[0].length;
  const persp = sc.perspective;
  const tsWorld = Number(sc.tile_size || world?.tile_size || 64);

  const cellCenter = (c, r) => {
    if (persp === "isometric") {
      const tw = Math.min(48, Math.max(18, Math.floor((W * 0.85) / Math.max(1, (cols + rows) * 0.5))));
      const th = Math.round(tw * 0.5);
      const ox = W * 0.5, oy = Math.max(36, Math.floor((H - (cols + rows) * th * 0.5) * 0.45));
      return { cx: ox + (c - r) * (tw * 0.5), cy: oy + (c + r) * (th * 0.5), cw: tw, ch: th };
    }
    const cw = Math.max(4, Math.floor(W / cols)), ch = Math.max(4, Math.floor(H / rows));
    const ox = Math.floor((W - cw * cols) * 0.5), oy = Math.floor((H - ch * rows) * 0.5);
    return { cx: ox + (c + 0.5) * cw, cy: oy + (r + 0.5) * ch, cw, ch };
  };

  const isPrimAt = (x, y) => x >= 0 && x < cols && y >= 0 && y < rows && Number(grid[y][x]) === 1;
  const blobMaskAt = (x, y) => {
    let m = 0;
    const n = isPrimAt(x, y - 1), e = isPrimAt(x + 1, y), s = isPrimAt(x, y + 1), w = isPrimAt(x - 1, y);
    if (n) m |= 1;
    if (n && e && isPrimAt(x + 1, y - 1)) m |= 2;
    if (e) m |= 4;
    if (s && e && isPrimAt(x + 1, y + 1)) m |= 8;
    if (s) m |= 16;
    if (s && w && isPrimAt(x - 1, y + 1)) m |= 32;
    if (w) m |= 64;
    if (n && w && isPrimAt(x - 1, y - 1)) m |= 128;
    return _SC_BLOB_COORDS.canon(m);
  };
  const cardMaskAt = (x, y) => {
    let m = 0;
    if (isPrimAt(x, y - 1)) m |= 1;
    if (isPrimAt(x + 1, y)) m |= 2;
    if (isPrimAt(x, y + 1)) m |= 4;
    if (isPrimAt(x - 1, y)) m |= 8;
    return m;
  };

  const showGround = !layersOn || layersOn.ground !== false;
  const showWall = !layersOn || layersOn.wall !== false;
  const showColliders = (!layersOn || layersOn.colliders !== false) && sc.collision_enabled !== false;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const val = Number(grid[r][c]);
      const { cx, cy, cw, ch } = cellCenter(c, r);
      if (val === 2 && !showWall && !showColliders) continue;
      if (val !== 2 && !showGround) continue;
      if (persp === "isometric") {
        if (isoImg && isoImg.width >= 256 && ((val === 2 && showWall) || (val !== 2 && showGround))) {
          const cm = val === 1 ? cardMaskAt(c, r) : 0;
          const ax = cm % 4, ay = Math.floor(cm / 4);
          const cellW = isoImg.width / 4, cellH = isoImg.height / 4;
          const dh = cw * (cellH / cellW);
          ctx.drawImage(isoImg, ax * cellW, ay * cellH, cellW, cellH, cx - cw * 0.5, cy - ch * 0.5, cw, dh);
          if (val === 2 && showColliders) {
            ctx.strokeStyle = "rgba(248, 113, 113, 0.85)";
            ctx.strokeRect(cx - cw * 0.35, cy - ch * 0.35, cw * 0.7, ch * 0.7);
          }
        } else {
          ctx.beginPath();
          ctx.moveTo(cx, cy - ch * 0.5);
          ctx.lineTo(cx + cw * 0.5, cy);
          ctx.lineTo(cx, cy + ch * 0.5);
          ctx.lineTo(cx - cw * 0.5, cy);
          ctx.closePath();
          ctx.fillStyle = val === 2 ? "#7f1d1d" : (val === 1 ? "#335444" : "#1c2738");
          ctx.fill();
          ctx.strokeStyle = (val === 2 && showColliders) ? "#f87171" : "rgba(255,255,255,0.18)";
          ctx.stroke();
        }
      } else {
        const x0 = cx - cw * 0.5, y0 = cy - ch * 0.5;
        if (val === 1 && showGround) {
          if (blobImg && blobImg.width >= 8 * tsWorld) {
            const bm = blobMaskAt(c, r);
            const [bx, by] = _SC_BLOB_COORDS.lut.get(bm) || [0, 0];
            ctx.drawImage(blobImg, bx * tsWorld, by * tsWorld, tsWorld, tsWorld, x0, y0, cw, ch);
          } else if (autoImg && autoImg.width >= 4 * tsWorld) {
            const cm = cardMaskAt(c, r);
            ctx.drawImage(autoImg, (cm % 4) * tsWorld, Math.floor(cm / 4) * tsWorld, tsWorld, tsWorld, x0, y0, cw, ch);
          } else if (primImg) {
            ctx.drawImage(primImg, x0, y0, cw, ch);
          } else {
            ctx.fillStyle = "#3f5d4b";
            ctx.fillRect(x0, y0, cw, ch);
          }
        } else if (val === 2) {
          if (showWall) {
            if (primImg) ctx.drawImage(primImg, x0, y0, cw, ch);
            ctx.fillStyle = "rgba(18, 22, 30, 0.52)";
            ctx.fillRect(x0, y0, cw, ch);
          }
          if (showColliders) {
            ctx.strokeStyle = "rgba(248, 113, 113, 0.78)";
            ctx.strokeRect(x0 + 1.5, y0 + 1.5, cw - 3, ch - 3);
          }
        } else if (persp !== "side_scroller" && showGround) {
          if (secImg) ctx.drawImage(secImg, x0, y0, cw, ch);
          else { ctx.fillStyle = "#192330"; ctx.fillRect(x0, y0, cw, ch); }
        }
        ctx.strokeStyle = "rgba(255,255,255,0.06)";
        ctx.strokeRect(x0 + 0.5, y0 + 0.5, cw - 1, ch - 1);
      }
    }
  }

  // Placed Props (anchored near ground floor in side_scroller)
  if (!layersOn || layersOn.props !== false) {
    (sc.props || []).forEach(pr => {
      const comp = comps.find(c => c.id === pr.id);
      const { cx, cy, cw, ch } = cellCenter(Number(pr.tile_x || 0), Number(pr.tile_y || 0));
      const pImg = comp && comp.preview_url ? getCachedImg(`${comp.preview_url}?v=${ver}`, () => renderSceneCanvas(getSelectedScene())) : null;
      const pyOff = persp === "side_scroller" ? ch * 0.42 : ch * 0.55;
      if (pImg) ctx.drawImage(pImg, cx - cw * 0.45, cy - pyOff, cw * 0.9, cw * 0.9);
      else {
        ctx.fillStyle = pr.solid !== false ? "#fbbf24" : "#94a3b8";
        ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill();
      }
      if (showColliders && pr.solid !== false) {
        ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(cx - cw * 0.35, cy - ch * 0.35, cw * 0.7, ch * 0.7);
      }
    });

    // Player Spawn Marker + Optional Hero Sprite
    const pl = sc.player || {};
    const sp = cellCenter(Number(pl.spawn_tile_x || 0), Number(pl.spawn_tile_y || 0));
    let heroPreviewUrl = "";
    if (pl.directional_kit_id) {
      const dk = (state.directionalKits || []).find(d => d.id === pl.directional_kit_id);
      const d0 = dk?.directions?.find(x => x.direction === "s") || dk?.directions?.[0];
      if (d0?.preview_url) heroPreviewUrl = d0.preview_url;
    } else if (pl.hero_job_id && pl.hero_file) {
      heroPreviewUrl = `/assets/${encodeURIComponent(pl.hero_job_id)}/${encodeURIComponent(pl.hero_file)}`;
    }
    const hImg = heroPreviewUrl ? getCachedImg(heroPreviewUrl, () => renderSceneCanvas(getSelectedScene())) : null;
    if (hImg) {
      const hs = Math.max(24, sp.cw * 1.15);
      ctx.drawImage(hImg, sp.cx - hs * 0.5, sp.cy - hs * 0.72, hs, hs);
    }
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(sp.cx, sp.cy, 15, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
    ctx.fill();
    ctx.fillStyle = "#e0f2fe";
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("P", sp.cx, sp.cy + 4);
    ctx.lineWidth = 1;
  }

  // VFX binding indicator marker
  const vb = sc.vfx_bindings || {};
  if ((!layersOn || layersOn.vfx !== false) && (vb.action || vb.ambient)) {
    const vp = cellCenter(Math.floor(cols * 0.5), Math.floor(rows * 0.5));
    ctx.save();
    ctx.strokeStyle = "#a78bfa";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(vp.cx, vp.cy, 16, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#c4b5fd";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("VFX", vp.cx, vp.cy - 20);
    ctx.restore();
  }
}

document.getElementById("scAssembleBtn").onclick = async () => {
  const worldId = document.getElementById("scWorldSel").value;
  if (!worldId) { showToast("Create a World Kit first before assembling a scene", "err"); return; }
  const proj = getActiveProject();
  const rawPlayer = document.getElementById("scCharSel").value;
  const playerObj = rawPlayer
    ? (rawPlayer.startsWith("dir:") ? { directional_kit_id: rawPlayer.slice(4) } : { character_id: rawPlayer })
    : {};
  const bgmKitId = document.getElementById("scBgmKitSel")?.value || "";
  const bgmKit = bgmKitId ? (state.audioKits || []).find(k => k.id === bgmKitId) : null;
  const bgmTakeId = bgmKit && (bgmKit.takes || [])[0] ? bgmKit.takes[0].take_id : "";
  const payload = {
    name: document.getElementById("scNameInput").value.trim() || "Playable Showcase Scene",
    projectId: proj ? proj.id : "",
    worldKitId: worldId,
    player: playerObj,
    vfxBindings: {
      action: document.getElementById("scActionVfxSel").value || null,
      ambient: document.getElementById("scAmbientVfxSel").value || null,
    },
    audio: bgmKitId ? { bgm_kit_id: bgmKitId, bgm_take_id: bgmTakeId, bgm_volume_db: -3.0 } : {},
    uiKitId: document.getElementById("scUiHudSel").value || "",
  };
  const r = await fetch("/api/scenes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.selectedSceneId = d.scene.id;
  state.scenes = [d.scene, ...state.scenes.filter(s => s.id !== d.scene.id)];
  renderScenesView();
  showToast(`Assembled playable scene: ${d.scene.name}`, "ok");
};

document.getElementById("scSavedSel").onchange = (e) => {
  state.selectedSceneId = e.target.value;
  renderScenesView();
};
document.getElementById("scSavedList").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-sc-open]");
  if (!btn) return;
  state.selectedSceneId = btn.dataset.scOpen;
  renderScenesView();
});
document.getElementById("scToolSeg").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-sctool]");
  if (!btn) return;
  state.scTool = btn.dataset.sctool;
  document.querySelectorAll("#scToolSeg button").forEach(b => b.classList.toggle("active", b === btn));
});

(() => {
  const cv = document.getElementById("scPreviewCanvas");
  let rectStart = null;
  let strokeSnapshotTaken = false;

  const cellFromEvent = (sc, ev) => {
    const rect = cv.getBoundingClientRect();
    const rawPx = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * cv.width;
    const rawPy = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * cv.height;
    const spState = window._scProState;
    const px = spState ? (rawPx - (spState.panX || 0)) / Math.max(0.1, spState.zoom || 1) : rawPx;
    const py = spState ? (rawPy - (spState.panY || 0)) / Math.max(0.1, spState.zoom || 1) : rawPy;
    const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
    if (sc.perspective === "isometric") {
      const tw = Math.min(48, Math.max(18, Math.floor((cv.width * 0.85) / Math.max(1, (cols + rows) * 0.5))));
      const th = Math.round(tw * 0.5);
      const ox = cv.width * 0.5, oy = Math.max(36, Math.floor((cv.height - (cols + rows) * th * 0.5) * 0.45));
      const dx = (px - ox) / (tw * 0.5), dy = (py - oy) / (th * 0.5);
      return [Math.floor((dx + dy) * 0.5 + 0.5), Math.floor((dy - dx) * 0.5 + 0.5)];
    }
    const cw = Math.max(4, Math.floor(cv.width / cols)), ch = Math.max(4, Math.floor(cv.height / rows));
    const ox = Math.floor((cv.width - cw * cols) * 0.5), oy = Math.floor((cv.height - ch * rows) * 0.5);
    return [Math.floor((px - ox) / cw), Math.floor((py - oy) / ch)];
  };

  const paintBrushAt = (sc, c, r, val) => {
    const bsz = Math.max(1, Math.min(3, Number(document.getElementById("scBrushSizeSel")?.value || 1)));
    const half = Math.floor(bsz / 2);
    let changed = false;
    const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
    for (let dy = -half; dy < -half + bsz; dy++) {
      for (let dx = -half; dx < -half + bsz; dx++) {
        const nc = c + dx, nr = r + dy;
        if (nc >= 0 && nc < cols && nr >= 0 && nr < rows && Number(sc.tile_grid[nr][nc]) !== val) {
          sc.tile_grid[nr][nc] = val;
          changed = true;
        }
      }
    }
    return changed;
  };

  const floodFillAt = (sc, sx, sy, nextVal) => {
    const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
    const origVal = Number(sc.tile_grid[sy][sx]);
    if (origVal === nextVal) return false;
    const q = [[sx, sy]];
    const seen = new Set([`${sx},${sy}`]);
    let changed = false;
    while (q.length) {
      const [cx, cy] = q.shift();
      if (Number(sc.tile_grid[cy][cx]) !== origVal) continue;
      sc.tile_grid[cy][cx] = nextVal;
      changed = true;
      for (const [nx, ny] of [[cx + 1, cy], [cx - 1, cy], [cx, cy + 1], [cx, cy - 1]]) {
        const k = `${nx},${ny}`;
        if (nx >= 0 && nx < cols && ny >= 0 && ny < rows && !seen.has(k) && Number(sc.tile_grid[ny][nx]) === origVal) {
          seen.add(k);
          q.push([nx, ny]);
        }
      }
    }
    return changed;
  };

  const handleCell = (ev, isDown = false) => {
    const sc = getSelectedScene();
    if (!sc || !sc.tile_grid || !sc.tile_grid.length) return;
    const [c, r] = cellFromEvent(sc, ev);
    const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
    if (c < 0 || c >= cols || r < 0 || r >= rows) return;

    if (isDown && ev.altKey && Array.isArray(sc.props)) {
      const pIdx = sc.props.findIndex(p => Number(p.tile_x) === c && Number(p.tile_y) === r);
      if (pIdx >= 0) {
        _pushSceneHistory(sc);
        if (ev.shiftKey) sc.props.splice(pIdx, 1);
        else sc.props[pIdx].solid = !(sc.props[pIdx].solid !== false);
        renderSceneDetails(sc);
        return;
      }
    }

    const mode = document.getElementById("scPaintModeSel")?.value || "paint";
    if (isDown && mode === "eyedropper") {
      const v = String(Number(sc.tile_grid[r][c]));
      state.scTool = v;
      document.querySelectorAll("#scToolSeg button").forEach(b => b.classList.toggle("active", b.dataset.sctool === v));
      showToast(`Picked tile code ${v}`, "ok");
      return;
    }

    if (state.scTool === "spawn") {
      if (sc.player && sc.player.spawn_tile_x === c && sc.player.spawn_tile_y === r) return;
      _pushSceneHistory(sc);
      sc.player = { ...(sc.player || {}), spawn_tile_x: c, spawn_tile_y: r };
      renderSceneDetails(sc);
      return;
    }

    const nextVal = Number(state.scTool);
    if (mode === "fill" && isDown) {
      _pushSceneHistory(sc);
      if (floodFillAt(sc, c, r, nextVal)) renderSceneDetails(sc);
      return;
    }
    if (mode === "rect") {
      if (isDown) rectStart = [c, r];
      return;
    }
    if ((Number(document.getElementById("scBrushSizeSel")?.value || 1) <= 1) && mode === "paint" && Number(sc.tile_grid[r][c]) === nextVal) return;
    if (!strokeSnapshotTaken) {
      _pushSceneHistory(sc);
      strokeSnapshotTaken = true;
    }
    if (paintBrushAt(sc, c, r, nextVal)) renderSceneDetails(sc);
  };

  cv.addEventListener("pointerdown", (e) => {
    state.scPainting = true;
    strokeSnapshotTaken = false;
    handleCell(e, true);
  });
  cv.addEventListener("pointermove", (e) => { if (state.scPainting && state.scTool !== "spawn") handleCell(e, false); });
  window.addEventListener("pointerup", (e) => {
    if (state.scPainting && rectStart && (document.getElementById("scPaintModeSel")?.value === "rect") && state.scTool !== "spawn") {
      const sc = getSelectedScene();
      if (sc && sc.tile_grid?.length) {
        const [c2, r2] = cellFromEvent(sc, e);
        const [c1, r1] = rectStart;
        const rows = sc.tile_grid.length, cols = sc.tile_grid[0].length;
        const x0 = Math.max(0, Math.min(c1, c2)), x1 = Math.min(cols - 1, Math.max(c1, c2));
        const y0 = Math.max(0, Math.min(r1, r2)), y1 = Math.min(rows - 1, Math.max(r1, r2));
        _pushSceneHistory(sc);
        const val = Number(state.scTool);
        for (let yy = y0; yy <= y1; yy++) {
          for (let xx = x0; xx <= x1; xx++) sc.tile_grid[yy][xx] = val;
        }
        renderSceneDetails(sc);
      }
    }
    state.scPainting = false;
    rectStart = null;
    strokeSnapshotTaken = false;
  });
})();

function _applySceneSnap(snap, pushTo) {
  const sc = getSelectedScene();
  if (!sc || !snap || snap.sceneId !== sc.id) return false;
  pushTo.push({
    sceneId: sc.id,
    grid: sc.tile_grid.map(r => r.slice()),
    player: sc.player ? { ...sc.player } : {},
    props: Array.isArray(sc.props) ? sc.props.map(p => ({ ...p })) : [],
    entities: Array.isArray(sc.entities) ? sc.entities.map(e => ({ ...e })) : [],
    collisions: Array.isArray(sc.collisions) ? sc.collisions.map(c => ({ ...c })) : [],
  });
  sc.tile_grid = snap.grid.map(r => r.slice());
  sc.player = { ...snap.player };
  sc.props = snap.props.map(p => ({ ...p }));
  if (Array.isArray(snap.entities)) sc.entities = snap.entities.map(e => ({ ...e }));
  if (Array.isArray(snap.collisions)) sc.collisions = snap.collisions.map(c => ({ ...c }));
  renderSceneDetails(sc);
  return true;
}

document.getElementById("scUndoBtn")?.addEventListener("click", () => {
  const snap = _scUndoStack.pop();
  if (snap) _applySceneSnap(snap, _scRedoStack);
});
document.getElementById("scRedoBtn")?.addEventListener("click", () => {
  const snap = _scRedoStack.pop();
  if (snap) _applySceneSnap(snap, _scUndoStack);
});
document.getElementById("scResizeBtn")?.addEventListener("click", async () => {
  const sc = getSelectedScene();
  if (!sc) return;
  const nw = Math.max(4, Math.min(256, Number(document.getElementById("scMapWInput")?.value || 14)));
  const nh = Math.max(4, Math.min(256, Number(document.getElementById("scMapHInput")?.value || 9)));
  if (_scDraftDirty) {
    const pre = await fetch(`/api/scenes/${encodeURIComponent(sc.id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tileGrid: sc.tile_grid,
        player: { spawn_tile_x: sc.player.spawn_tile_x, spawn_tile_y: sc.player.spawn_tile_y },
        props: sc.props || [],
        entities: sc.entities || [],
        collisions: sc.collisions || [],
      }),
    });
    if (!pre.ok) { showToast(await pre.text(), "err"); return; }
  }
  const r = await fetch(`/api/scenes/${encodeURIComponent(sc.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mapWidth: nw, mapHeight: nh }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  _scDraftDirty = false;
  state.scenes = state.scenes.map(s => s.id === sc.id ? d.scene : s);
  renderScenesView();
  showToast(`Resized scene map to ${nw}×${nh}`, "ok");
});
async function _saveSceneDraftIfDirty(sc) {
  if (!sc || !_scDraftDirty) return true;
  const curAud = sc.audio || {};
  const bgmKitId = document.getElementById("scBgmKitSel")?.value ?? curAud.bgm_kit_id ?? "";
  const r = await fetch(`/api/scenes/${encodeURIComponent(sc.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tileGrid: sc.tile_grid,
      player: { spawn_tile_x: sc.player.spawn_tile_x, spawn_tile_y: sc.player.spawn_tile_y },
      props: sc.props || [],
      entities: sc.entities || [],
      collisions: sc.collisions || [],
      audio: { ...curAud, bgm_kit_id: bgmKitId || null },
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return false; }
  const d = await r.json();
  _scDraftDirty = false;
  state.scenes = state.scenes.map(s => s.id === sc.id ? d.scene : s);
  return true;
}

document.getElementById("scRunQaBtn")?.addEventListener("click", async () => {
  const sc = getSelectedScene();
  if (!sc) return;
  if (!(await _saveSceneDraftIfDirty(sc))) return;
  const r = await fetch(`/api/scenes/${encodeURIComponent(sc.id)}/qa`, { method: "POST" });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  sc.qa_summary = d.qa;
  renderSceneDetails(sc);
  showToast(`Scene QA ${d.qa.score}/100 (${d.qa.grade})`, d.qa.score >= 85 ? "ok" : "err");
});

document.getElementById("scSaveLayoutBtn").onclick = async () => {
  const sc = getSelectedScene();
  if (!sc) return;
  const bgmKitId = document.getElementById("scBgmKitSel")?.value || "";
  const bgmKit = bgmKitId ? (state.audioKits || []).find(k => k.id === bgmKitId) : null;
  const bgmTakeId = bgmKit && (bgmKit.takes || [])[0] ? bgmKit.takes[0].take_id : ((sc.audio || {}).bgm_take_id || "");
  const curAud = sc.audio || {};
  const audioPayload = {
    ...curAud,
    bgm_kit_id: bgmKitId || null,
    bgm_take_id: bgmKitId ? (bgmTakeId || null) : null,
    bgm_volume_db: Number(curAud.bgm_volume_db ?? -3.0),
  };
  const r = await fetch(`/api/scenes/${encodeURIComponent(sc.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tileGrid: sc.tile_grid,
      player: { spawn_tile_x: sc.player.spawn_tile_x, spawn_tile_y: sc.player.spawn_tile_y },
      props: sc.props || [],
      entities: sc.entities || [],
      collisions: sc.collisions || [],
      audio: audioPayload,
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  _scDraftDirty = false;
  state.scenes = state.scenes.map(s => s.id === sc.id ? d.scene : s);
  renderScenesView();
  showToast(`Saved scene layout: ${d.scene.name}`, "ok");
};

async function _fetchExportWithNonCommercialConfirm(url, payload) {
  let r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (r.status === 400) {
    const errTxt = await r.text();
    if (/allowNonCommercial|non[-_ ]commercial/i.test(errTxt)) {
      if (window.confirm(`${errTxt}\n\nProceed with non-commercial export (allowNonCommercial=true)?`)) {
        r = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...payload, allowNonCommercial: true }),
        });
      } else {
        showToast(errTxt, "err");
        return null;
      }
    } else {
      showToast(errTxt, "err");
      return null;
    }
  }
  if (!r.ok) { showToast(await r.text(), "err"); return null; }
  return await r.json();
}

async function exportSelectedScene(engine) {
  const sc = getSelectedScene();
  if (!sc) { showToast("Select a scene first", "err"); return; }
  if (!(await _saveSceneDraftIfDirty(sc))) return;
  const res = await _fetchExportWithNonCommercialConfirm(
    `/api/scenes/${encodeURIComponent(sc.id)}/export`,
    { targetEngine: engine }
  );
  if (!res) return;
  document.getElementById("scExportResult").innerHTML =
    `Exported (${esc(engine)}, ${esc(res.files_count)} files) → <code>${esc(res.pack_dir)}</code> · <a href="${esc(res.download_url)}" target="_blank" rel="noopener noreferrer" style="color:var(--accent)">Download ZIP</a>`;
  openKitExportBanner(`Exported scene ${sc.name} (${engine}: ${res.files_count} files) → ${res.pack_dir}`, res);
  showToast(`Exported ${sc.name} (${engine})`, "ok");
}
document.getElementById("scExportGodotBtn").onclick = () => exportSelectedScene("godot4");
document.getElementById("scExportUnityBtn").onclick = () => exportSelectedScene("unity");
document.getElementById("scExportLdtkBtn").onclick = () => exportSelectedScene("ldtk");
document.getElementById("scExportTiledBtn").onclick = () => exportSelectedScene("tiled");
document.getElementById("scExportGenericBtn").onclick = () => exportSelectedScene("generic");
document.getElementById("scDeleteBtn").onclick = async () => {
  const sc = getSelectedScene();
  if (!sc) return;
  if (!confirmDestructive(`Delete scene "${sc.name || sc.id}"?`)) return;
  const r = await fetch(`/api/scenes/${encodeURIComponent(sc.id)}`, { method: "DELETE" });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  _scDraftDirty = false;
  state.scenes = state.scenes.filter(s => s.id !== sc.id);
  state.selectedSceneId = "";
  renderScenesView();
  showToast(`Deleted scene ${sc.name}`, "ok");
};

// ==================== Slice 9: 4/8-Direction Character Studio ====================
document.getElementById("stopBtnDir").onclick = cancelJob;

function getSelectedDirKit() {
  if (!state.directionalKits.length) return null;
  const byId = state.directionalKits.find(k => k.id === state.selectedDirKitId);
  if (byId) return byId;
  const proj = getActiveProject();
  if (proj) {
    const byProj = state.directionalKits.find(
      k => k.project_id === proj.id || (proj.linked_directional_kits || []).includes(k.id)
    );
    if (byProj) return byProj;
  }
  return state.directionalKits[0];
}

function renderDirCharSelector() {
  const sel = document.getElementById("dirCharSelect");
  if (!sel) return;
  if (!state.directionalKits.length) {
    sel.innerHTML = `<option value="">No directional kits yet</option>`;
    return;
  }
  const active = getSelectedDirKit();
  if (active) state.selectedDirKitId = active.id;
  sel.innerHTML = state.directionalKits.map(k =>
    `<option value="${esc(k.id)}">${esc(k.name)} (${esc(k.direction_mode)} · ${esc(k.status)})</option>`
  ).join("");
  if (state.selectedDirKitId) sel.value = state.selectedDirKitId;
}

function _getActiveDirClip(kit) {
  if (!kit || !Array.isArray(kit.clips) || !kit.clips.length) return null;
  return (
    kit.clips.find(c => c.direction === state.dirActiveFacing && c.action === state.dirActiveAction) ||
    kit.clips.find(c => c.direction === state.dirActiveFacing) ||
    kit.clips.find(c => c.action === state.dirActiveAction) ||
    kit.clips[0]
  );
}

function renderDirCharEditor() {
  const kit = getSelectedDirKit();
  const titleEl = document.getElementById("dirEditorTitle");
  const modeBadge = document.getElementById("dirEditorModeBadge");
  const statusBadge = document.getElementById("dirEditorStatusBadge");
  const revBadge = document.getElementById("dirEditorRevBadge");
  const metaEl = document.getElementById("dirEditorMeta");
  const qaEl = document.getElementById("dirQaMeta");
  const sheetImg = document.getElementById("dirTurnaroundImg");
  const thumbsEl = document.getElementById("dirStripThumbs");
  const actPills = document.getElementById("dirActionPills");
  const compassBtns = document.querySelectorAll("[data-dirdir]");

  if (!kit) {
    titleEl.textContent = "4/8-Direction Turntable & Animation Studio";
    modeBadge.textContent = "none";
    statusBadge.textContent = "empty";
    revBadge.textContent = "pending";
    metaEl.textContent = "Create or select a directional character kit above to preview directions and animations.";
    qaEl.textContent = "No directional kit selected yet.";
    sheetImg.removeAttribute("src");
    thumbsEl.innerHTML = "";
    actPills.innerHTML = "";
    compassBtns.forEach(b => { b.disabled = true; b.classList.remove("btn-primary"); });
    return;
  }

  state.selectedDirKitId = kit.id;
  titleEl.textContent = kit.name || kit.id;
  modeBadge.textContent = `${kit.direction_mode} · ${(kit.directions_list || []).length} dirs · ${kit.anim_mode}`;
  statusBadge.textContent = kit.status || "ready";
  const recState = kit.agent_recommendation && kit.agent_recommendation.state;
  revBadge.textContent = `${kit.review_state || "pending"}${recState ? ` · rec:${recState}` : ""}`;
  metaEl.textContent = `${(kit.clips || []).length} animation clips · Cell ${kit.cell_size || 256}px · ${(kit.auto_mirror ? "Symmetric mirror on" : "All unique directions")}`;

  const dirsAvailable = new Set(kit.directions_list || []);
  if (!dirsAvailable.has(state.dirActiveFacing)) {
    state.dirActiveFacing = (kit.directions_list || ["s"])[0] || "s";
  }
  const actsAvailable = kit.actions || ["idle", "walk"];
  if (!actsAvailable.includes(state.dirActiveAction)) {
    state.dirActiveAction = actsAvailable[0] || "idle";
  }

  compassBtns.forEach(btn => {
    const d = btn.dataset.dirdir;
    const enabled = dirsAvailable.has(d);
    btn.disabled = !enabled;
    btn.classList.toggle("btn-primary", enabled && d === state.dirActiveFacing);
  });

  actPills.innerHTML = actsAvailable.map(a =>
    `<button type="button" data-diract="${esc(a)}" class="${a === state.dirActiveAction ? "active" : ""}">${esc(a)}</button>`
  ).join("");
  actPills.querySelectorAll("[data-diract]").forEach(btn => {
    btn.onclick = () => {
      state.dirActiveAction = btn.dataset.diract;
      state.dirFrameIdx = 0;
      renderDirCharEditor();
    };
  });

  if (kit.turnaround_sheet_url) {
    sheetImg.src = `${kit.turnaround_sheet_url}?t=${encodeURIComponent(kit.updated_at || "")}`;
  } else {
    sheetImg.removeAttribute("src");
  }

  thumbsEl.innerHTML = (kit.directions || []).map(d => {
    const isMirrored = String(d.source_kind || "").startsWith("mirrored_");
    return `
    <div style="text-align:center;cursor:pointer;padding:4px;border-radius:6px;border:1px solid ${d.direction === state.dirActiveFacing ? "var(--accent)" : "var(--line)"}" data-thumbdir="${esc(d.direction)}">
      <img src="${esc(d.preview_url || "")}" alt="${esc(d.direction)}" style="width:52px;height:52px;object-fit:contain;display:block">
      <div style="display:flex;align-items:center;justify-content:center;gap:4px;margin-top:2px">
        <span style="font-size:10.5px;color:var(--muted)">${esc(d.direction.toUpperCase())}${isMirrored ? " ⇄" : ""}</span>
        <button type="button" class="btn btn-sm" style="padding:1px 5px;font-size:9.5px;line-height:1.2" data-rerolldir="${esc(d.direction)}" title="Reroll ${esc(d.direction.toUpperCase())} direction">Reroll</button>
      </div>
    </div>`;
  }).join("");
  thumbsEl.querySelectorAll("[data-thumbdir]").forEach(el => {
    el.onclick = () => {
      state.dirActiveFacing = el.dataset.thumbdir;
      state.dirFrameIdx = 0;
      renderDirCharEditor();
    };
  });
  thumbsEl.querySelectorAll("[data-rerolldir]").forEach(btn => {
    btn.onclick = async (ev) => {
      ev.stopPropagation();
      const direction = btn.dataset.rerolldir;
      const r = await fetch(`/api/directional_characters/${encodeURIComponent(kit.id)}/regenerate_direction`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ direction }),
      });
      if (!r.ok) { showToast(await r.text(), "err"); return; }
      const res = await r.json();
      showToast(`Queued ${direction.toUpperCase()} reroll (${res.job_id})`, "ok");
    };
  });

  const qa = kit.qa_summary || {};
  const flags = qa.flags || [];
  const ang = qa.angle_separation || {};
  const angTxt = ang.min_adjacent_rgb_mad != null ? ` · Min angle MAD: ${ang.min_adjacent_rgb_mad}` : "";
  const weakCnt = Array.isArray(qa.weak_motion_clips) && qa.weak_motion_clips.length ? ` · Weak clips: ${qa.weak_motion_clips.length}` : "";
  const flagTxt = flags.length ? ` · Flags: ${flags.join(", ")}` : "";
  qaEl.textContent = qa.avg_score === undefined
    ? "QA runs automatically once generation completes."
    : `QA Grade ${qa.grade || "?"} (${qa.avg_score}/100) · ${qa.body_archetype || "humanoid"} · ${qa.directions_checked ?? "?"} dirs · ${qa.clips_checked ?? "?"} clips · Scale: ${qa.height_ratio_spread ?? "?"} · Color drift: ${qa.max_color_drift ?? "?"}${angTxt}${weakCnt}${flagTxt}`;

  document.getElementById("dirPlayBtn").textContent = state.dirPlaying ? "Pause" : "Play";
  _drawDirPlayerFrame();
  ensureDirPlayerLoop();
}

function _drawDirPlayerFrame() {
  const canvas = document.getElementById("dirPlayerCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const bgMode = document.getElementById("dirBgSel")?.value || "dark";
  const zoom = Math.max(0.5, Number(document.getElementById("dirZoomSel")?.value || 1));
  ctx.clearRect(0, 0, w, h);
  if (bgMode === "light") {
    ctx.fillStyle = "#e8eef5";
    ctx.fillRect(0, 0, w, h);
  } else if (bgMode === "checker") {
    const sz = 16;
    for (let y = 0; y < h; y += sz) {
      for (let x = 0; x < w; x += sz) {
        ctx.fillStyle = ((x / sz + y / sz) % 2 === 0) ? "#232c3b" : "#161c27";
        ctx.fillRect(x, y, sz, sz);
      }
    }
  } else {
    ctx.fillStyle = "#0a0d12";
    ctx.fillRect(0, 0, w, h);
  }

  const kit = getSelectedDirKit();
  const clip = _getActiveDirClip(kit);
  const labelEl = document.getElementById("dirFrameLabel");
  if (!kit || !clip || !clip.sheet_url) {
    ctx.fillStyle = bgMode === "light" ? "#334155" : "#94a3b8";
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(kit ? `Direction ${state.dirActiveFacing.toUpperCase()} ready` : "No directional clip", w / 2, h / 2);
    if (labelEl) labelEl.textContent = `${state.dirActiveFacing} · ${state.dirActiveAction}`;
    return;
  }

  const key = `${clip.sheet_url}?v=${kit.updated_at || ""}`;
  let img = state.dirSheetCache[key];
  if (!img) {
    img = new Image();
    img.onload = () => _drawDirPlayerFrame();
    img.src = key;
    state.dirSheetCache[key] = img;
    return;
  }
  if (!img.complete || !img.naturalWidth) return;

  const totalFrames = Math.max(1, Number(clip.frame_count || 8));
  const fIdx = ((state.dirFrameIdx % totalFrames) + totalFrames) % totalFrames;
  const cellW = Math.max(1, Number(clip.cell_width || kit.cell_size || 256));
  const cellH = Math.max(1, Number(clip.cell_height || kit.cell_size || 256));
  const cols = Math.max(1, Math.round(img.naturalWidth / cellW));
  const cw = cellW;
  const ch = Math.min(cellH, img.naturalHeight);
  const sx = (fIdx % cols) * cw;
  const sy = Math.floor(fIdx / cols) * ch;
  const pad = 16;
  const dw = (w - pad * 2) * zoom;
  const dh = (h - pad * 2) * zoom;
  const dx = (w - dw) * 0.5;
  const dy = (h - dh) * 0.5;
  ctx.imageSmoothingEnabled = !kit.pixel_crisp;
  if (!kit.pixel_crisp) ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, cw, ch, dx, dy, dw, dh);
  if (labelEl) {
    labelEl.textContent = `${clip.direction.toUpperCase()} · ${clip.action} · Frame ${fIdx + 1}/${totalFrames}`;
  }
}

document.getElementById("dirZoomSel")?.addEventListener("change", _drawDirPlayerFrame);
document.getElementById("dirBgSel")?.addEventListener("change", _drawDirPlayerFrame);

function ensureDirPlayerLoop() {
  if (state.dirAnimHandle) return;
  const step = (ts) => {
    const activeOpen = state.activeView === "create" && state.activeCategory === "characters" && state.charSubMode === "dir";
    if (!activeOpen || !state.dirPlaying || document.hidden) {
      state.dirAnimHandle = null;
      return;
    }
    const kit = getSelectedDirKit();
    const clip = _getActiveDirClip(kit);
    const fps = Math.max(2, Number((clip && clip.fps) || (kit && kit.fps) || 12));
    if (ts - state.dirLastTickMs >= 1000 / fps) {
      state.dirLastTickMs = ts;
      state.dirFrameIdx += 1;
      _drawDirPlayerFrame();
    }
    state.dirAnimHandle = requestAnimationFrame(step);
  };
  state.dirAnimHandle = requestAnimationFrame(step);
}

document.getElementById("dirCharSelect").onchange = (e) => {
  state.selectedDirKitId = e.target.value;
  state.dirFrameIdx = 0;
  renderDirCharEditor();
};

document.querySelectorAll("[data-dirdir]").forEach(btn => {
  btn.onclick = () => {
    state.dirActiveFacing = btn.dataset.dirdir;
    state.dirFrameIdx = 0;
    renderDirCharEditor();
  };
});

document.getElementById("dirPlayBtn").onclick = () => {
  state.dirPlaying = !state.dirPlaying;
  document.getElementById("dirPlayBtn").textContent = state.dirPlaying ? "Pause" : "Play";
  if (state.dirPlaying) ensureDirPlayerLoop();
};
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && state.activeView === "create") {
    if (state.activeCategory === "vfx" && state.vfxPlaying) ensureVfxLoop();
    if (state.activeCategory === "characters" && state.charSubMode === "dir" && state.dirPlaying) ensureDirPlayerLoop();
  }
});

document.getElementById("dirCharGenerateBtn").onclick = async () => {
  const srcVal = document.getElementById("dirSpriteSel").value || "";
  const [srcJobId, srcFile] = srcVal.includes("||") ? srcVal.split("||") : ["", ""];
  const acts = [...document.querySelectorAll(".dir-action-cb:checked")].map(c => c.value);
  if (!acts.length) { showToast("Select at least one directional action", "err"); return; }
  const proj = getActiveProject();
  const payload = {
    name: document.getElementById("dirCharName").value.trim() || "Hero 8-Dir Kit",
    projectId: proj ? proj.id : "",
    characterId: document.getElementById("dirCharIdentitySel").value || "",
    sourceJobId: srcJobId || "",
    sourceFile: srcFile || "",
    directionMode: document.getElementById("dirCharModeSel").value,
    actions: acts,
    animMode: document.getElementById("dirCharAnimModeSel").value,
    tier: document.getElementById("dirCharTierSel").value,
    heroFacing: document.getElementById("dirHeroFacingSel").value,
    autoMirror: document.getElementById("dirAutoMirrorChk").checked,
    reuseHeroForDir: document.getElementById("dirReuseHeroChk").checked,
    pixelCrisp: document.getElementById("dirPixelCrispChk").checked,
    cellSize: Number(document.getElementById("dirCellSizeSel").value || 256),
    seed: Number(document.getElementById("dirCharSeed").value || 21101),
    generateGpu: true,
  };
  const r = await fetch("/api/directional_characters/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.selectedDirKitId = d.directional_kit.id;
  state.directionalKits = [d.directional_kit, ...state.directionalKits.filter(k => k.id !== d.directional_kit.id)];
  renderDirCharSelector();
  renderDirCharEditor();
  showToast(`Queued directional kit ${d.directional_kit.name}`, "ok");
};

async function reviewSelectedDirKit(newState) {
  const kit = getSelectedDirKit();
  if (!kit) return;
  const r = await fetch(`/api/directional_characters/${encodeURIComponent(kit.id)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ state: newState }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.directionalKits = state.directionalKits.map(k => k.id === kit.id ? d.directional_kit : k);
  renderDirCharEditor();
  showToast(`Marked ${kit.name} as ${newState}`, "ok");
}
document.getElementById("dirApproveBtn").onclick = () => reviewSelectedDirKit("approved");
document.getElementById("dirRejectBtn").onclick = () => reviewSelectedDirKit("rejected");

async function exportSelectedDirKit(engine) {
  const kit = getSelectedDirKit();
  if (!kit) { showToast("Select a directional kit first", "err"); return; }
  const approvedOnly = document.getElementById("dirExportApprovedOnly").checked;
  const r = await fetch(`/api/directional_characters/${encodeURIComponent(kit.id)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ targetEngine: engine, approvedOnly }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  document.getElementById("dirExportResult").innerHTML =
    `Exported (${esc(engine)}, ${res.files_count} files) → <code>${esc(res.pack_dir)}</code> · <a href="${esc(res.download_url)}" target="_blank" style="color:var(--accent)">Download ZIP</a>`;
  openKitExportBanner(`Exported ${kit.name} (${engine}: ${res.files_count} files) → ${res.pack_dir}`, res);
  showToast(`Exported ${kit.name} (${engine})`, "ok");
}
document.getElementById("dirExportGodotBtn").onclick = () => exportSelectedDirKit("godot4");
document.getElementById("dirExportUnityBtn").onclick = () => exportSelectedDirKit("unity");
document.getElementById("dirExportGenericBtn").onclick = () => exportSelectedDirKit("generic");

// =========================================================================
// MODULAR LAYERED CHARACTERS & REUSABLE ANIMATION RIG STUDIO
// =========================================================================
function renderModCharRigOptions() {
  const sel = document.getElementById("modCharRigSel");
  if (!sel || !state.animationRigs.length) return;
  const prev = sel.value;
  sel.innerHTML = state.animationRigs.map(r => `<option value="${esc(r.id)}">${esc(r.name)} (${esc(r.archetype)} · ${r.bones?.length || 0} bones)</option>`).join("");
  if (prev && state.animationRigs.some(r => r.id === prev)) sel.value = prev;
}

function getSelectedModChar() {
  if (!state.modularCharacters.length) return null;
  return state.modularCharacters.find(c => c.id === state.selectedModCharId) || state.modularCharacters[0];
}

const modStageState = {
  playing: true,
  frameIdx: 0,
  frameCount: 8,
  fps: 12,
  editMode: false,
  timer: null,
  sheetImg: null,
  sheetSrc: "",
  cols: 4,
  cellW: 256,
  cellH: 256,
  flipW: false,
  pixelCrisp: false,
  dragTarget: null,
  aiGearSlot: "",
};

function _getModRigDef(rigId) {
  return (state.animationRigs || []).find(r => r.id === rigId) || null;
}

function _computeModBonePoints(ch) {
  const rig = _getModRigDef(ch.rig_id);
  if (!rig || !Array.isArray(rig.bones)) return [];
  const ovr = ch.bone_overrides || {};
  const fitted = ch.skinned_mesh_rest_pose_norm || {};
  const flipW = ["w", "nw", "sw"].includes(String(state.modActiveDir || "e").toLowerCase());
  return rig.bones.map(b => {
    const custom = Array.isArray(ovr[b.id]) && ovr[b.id].length >= 2 ? ovr[b.id] : null;
    const baseFit = Array.isArray(fitted[b.id]) && fitted[b.id].length >= 2 ? fitted[b.id] : null;
    const rawNx = custom ? Number(custom[0]) : (baseFit ? Number(baseFit[0]) : Number(b.x));
    const ny = custom ? Number(custom[1]) : (baseFit ? Number(baseFit[1]) : Number(b.y));
    const nx = flipW ? (1.0 - rawNx) : rawNx;
    return { id: b.id, parent: b.parent, nx, ny, rawX: rawNx, rawY: ny };
  });
}

function _computeModPivotPoints(ch) {
  const rig = _getModRigDef(ch.rig_id);
  const bones = rig && Array.isArray(rig.bones) ? Object.fromEntries(rig.bones.map(b => [b.id, b])) : {};
  const bOvr = ch.bone_overrides || {};
  const pOvr = ch.pivot_overrides || {};
  const flipW = ["w", "nw", "sw"].includes(String(state.modActiveDir || "e").toLowerCase());
  const out = [];
  for (const s of (ch.slots || [])) {
    if (s.visible === false || !s.equipped || s.equipped === "none") continue;
    const v = (s.variants || []).find(vv => vv.variant_id === s.equipped);
    if (!v || v.source_kind === "heuristic_split") continue;
    const bid = v.bone_id || s.bone_id;
    const b = bones[bid];
    if (!b) continue;
    const bx = Array.isArray(bOvr[bid]) ? Number(bOvr[bid][0]) : Number(b.x);
    const by = Array.isArray(bOvr[bid]) ? Number(bOvr[bid][1]) : Number(b.y);
    const sOvr = pOvr[s.slot] || {};
    const ox = sOvr.offset_x !== undefined ? Number(sOvr.offset_x) : Number(v.offset_x || 0);
    const oy = sOvr.offset_y !== undefined ? Number(sOvr.offset_y) : Number(v.offset_y || 0);
    let nx = bx + ox;
    const ny = by + oy;
    if (flipW) nx = 1.0 - nx;
    out.push({ slot: s.slot, nx, ny, baseBx: bx, baseBy: by });
  }
  return out;
}

function drawModStageCanvas() {
  const canvas = document.getElementById("modStageCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const ch = getSelectedModChar();
  const cw = canvas.width;
  const chH = canvas.height;
  ctx.clearRect(0, 0, cw, chH);
  ctx.imageSmoothingEnabled = !Boolean(modStageState.pixelCrisp);
  canvas.style.imageRendering = modStageState.pixelCrisp ? "pixelated" : "auto";

  if (!ch) return;
  if (modStageState.sheetImg && modStageState.sheetImg.complete && modStageState.sheetImg.naturalWidth > 0) {
    const idx = Math.max(0, Math.min(modStageState.frameCount - 1, modStageState.frameIdx));
    const cols = Math.max(1, modStageState.cols);
    const sx = (idx % cols) * modStageState.cellW;
    const sy = Math.floor(idx / cols) * modStageState.cellH;
    ctx.drawImage(
      modStageState.sheetImg,
      sx, sy, modStageState.cellW, modStageState.cellH,
      0, 0, cw, chH
    );
  }

  const scrub = document.getElementById("modFrameScrub");
  const badge = document.getElementById("modFrameBadge");
  if (scrub) {
    scrub.max = String(Math.max(0, modStageState.frameCount - 1));
    scrub.value = String(Math.max(0, Math.min(modStageState.frameCount - 1, modStageState.frameIdx)));
  }
  if (badge) {
    badge.textContent = `F ${modStageState.frameIdx + 1}/${Math.max(1, modStageState.frameCount)}`;
  }

  if (modStageState.editMode) {
    const bones = _computeModBonePoints(ch);
    const bMap = Object.fromEntries(bones.map(b => [b.id, b]));
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
    ctx.lineWidth = 2;
    for (const b of bones) {
      if (b.parent && bMap[b.parent]) {
        ctx.beginPath();
        ctx.moveTo(bMap[b.parent].nx * cw, bMap[b.parent].ny * chH);
        ctx.lineTo(b.nx * cw, b.ny * chH);
        ctx.stroke();
      }
    }
    for (const b of bones) {
      const x = b.nx * cw;
      const y = b.ny * chH;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fillStyle = "#facc15";
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    for (const p of _computeModPivotPoints(ch)) {
      const x = p.nx * cw;
      const y = p.ny * chH;
      ctx.fillStyle = "#22d3ee";
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.5;
      ctx.fillRect(x - 4, y - 4, 8, 8);
      ctx.strokeRect(x - 4, y - 4, 8, 8);
    }
    ctx.restore();
  }
}

function _startModPlaybackLoop() {
  if (modStageState.timer) {
    clearInterval(modStageState.timer);
    modStageState.timer = null;
  }
  if (!modStageState.playing || modStageState.editMode) return;
  const intervalMs = Math.max(40, Math.round(1000 / Math.max(4, modStageState.fps || 12)));
  modStageState.timer = setInterval(() => {
    if (
      state.activeView !== "create"
      || state.createMode !== "studio"
      || state.activeCategory !== "characters"
      || state.charSubMode !== "mod"
    ) {
      clearInterval(modStageState.timer);
      modStageState.timer = null;
      return;
    }
    if (!modStageState.playing || modStageState.editMode) return;
    modStageState.frameIdx = (modStageState.frameIdx + 1) % Math.max(1, modStageState.frameCount);
    drawModStageCanvas();
  }, intervalMs);
}

function renderModCharSelector() {
  const sel = document.getElementById("modCharSelect");
  if (!sel) return;
  const active = getSelectedModChar();
  if (active) state.selectedModCharId = active.id;
  sel.innerHTML = state.modularCharacters.length
    ? state.modularCharacters.map(c => `<option value="${esc(c.id)}">${esc(c.name)} (${esc(c.active_loadout || "default")})</option>`).join("")
    : `<option value="">No modular characters created yet</option>`;
  if (state.selectedModCharId) sel.value = state.selectedModCharId;
}

function renderModCharEditor() {
  const ch = getSelectedModChar();
  const metaEl = document.getElementById("modEditorMeta");
  const loSel = document.getElementById("modLoadoutSel");
  const pillsEl = document.getElementById("modActionPills");
  const prevImg = document.getElementById("modPreviewImg");
  const contactImg = document.getElementById("modContactImg");
  const qaEl = document.getElementById("modQaMeta");
  const slotsEl = document.getElementById("modSlotsList");
  const editHint = document.getElementById("modEditHint");
  const editBtn = document.getElementById("modEditRigBtn");
  const playBtn = document.getElementById("modPlayToggleBtn");
  if (editBtn) editBtn.classList.toggle("btn-teal", Boolean(modStageState.editMode));
  if (editHint) editHint.style.display = modStageState.editMode ? "" : "none";
  if (playBtn) playBtn.textContent = (modStageState.playing && !modStageState.editMode) ? "Pause" : "Play";

  if (!ch) {
    if (metaEl) metaEl.textContent = "Create or select a modular character above to edit equipment & rig transitions.";
    if (slotsEl) slotsEl.innerHTML = "";
    drawModStageCanvas();
    return;
  }
  const deformTag = ch.deform_mode === "geodesic_skinned_mesh" ? "Geodesic Mesh" : "Segmented FK";
  metaEl.textContent = `Rig: ${ch.rig_id} (${ch.archetype} · ${deformTag}) · Loadout: ${ch.active_loadout} · ${ch.clips?.length || 0} clips`;
  const loKeys = Object.keys(ch.loadouts || {});
  loSel.innerHTML = loKeys.map(k => `<option value="${esc(k)}">${esc(k)}</option>`).join("");
  if (ch.active_loadout) loSel.value = ch.active_loadout;

  const seqActs = [...new Set((ch.clips || []).map(c => c.action))];
  if (!seqActs.includes(state.modActiveAction) && seqActs.length) state.modActiveAction = seqActs[0];
  pillsEl.innerHTML = seqActs.map(a =>
    `<button type="button" class="${a === state.modActiveAction ? "active" : ""}" data-mod-act="${esc(a)}">${esc(a)}</button>`
  ).join("");

  const dirSel = document.getElementById("modDirSel");
  if (dirSel && dirSel.value) state.modActiveDir = dirSel.value;
  const activeClip = (ch.clips || []).find(c => c.action === state.modActiveAction && c.direction === state.modActiveDir) || (ch.clips || [])[0];
  const modVer = encodeURIComponent(ch.updated_at || "0");
  modStageState.pixelCrisp = Boolean(ch.pixel_crisp);
  modStageState.flipW = ["w", "nw", "sw"].includes(String(state.modActiveDir || "e").toLowerCase());
  modStageState.cellW = Number((activeClip && activeClip.cell_width) || ch.cell_size || 256);
  modStageState.cellH = Number((activeClip && activeClip.cell_height) || ch.cell_size || 256);
  modStageState.frameCount = Math.max(1, Number((activeClip && activeClip.frame_count) || 8));
  modStageState.cols = modStageState.frameCount >= 4 ? 4 : modStageState.frameCount;
  modStageState.fps = Number((activeClip && activeClip.fps) || ch.fps || 12);
  if (modStageState.frameIdx >= modStageState.frameCount) modStageState.frameIdx = 0;

  if (prevImg) {
    prevImg.style.imageRendering = ch.pixel_crisp ? "pixelated" : "auto";
    prevImg.src = activeClip && activeClip.gif_url ? `${activeClip.gif_url}?v=${modVer}` : "";
  }
  contactImg.style.imageRendering = ch.pixel_crisp ? "pixelated" : "auto";
  contactImg.src = ch.contact_sheet_url ? `${ch.contact_sheet_url}?v=${modVer}` : "";

  const sheetUrl = activeClip && activeClip.sheet_url ? `${activeClip.sheet_url}?v=${modVer}` : "";
  if (sheetUrl && sheetUrl !== modStageState.sheetSrc) {
    modStageState.sheetSrc = sheetUrl;
    const im = new Image();
    im.onload = () => {
      modStageState.sheetImg = im;
      drawModStageCanvas();
    };
    im.src = sheetUrl;
  } else {
    if (!sheetUrl) {
      modStageState.sheetSrc = "";
      modStageState.sheetImg = null;
    }
    drawModStageCanvas();
  }
  _startModPlaybackLoop();

  const qa = ch.qa_summary || {};
  const isPlaceholder = Boolean(qa.uses_placeholder_geometry || ch.art_source === "starter_placeholder");
  const placeholderWarn = isPlaceholder
    ? ` · ⚠ Starter Placeholder Geometry (create with a Source Hero Sprite for real artwork)`
    : "";
  qaEl.textContent = qa.grade
    ? `QA ${qa.avg_score}/100 (Grade ${qa.grade}) · Bound Slots: ${qa.slots_bound} · Flags: ${(qa.flags || []).length ? qa.flags.join(", ") : "None"}${placeholderWarn}`
    : (isPlaceholder ? `⚠ Starter Placeholder Geometry${placeholderWarn}` : "Ready");

  slotsEl.innerHTML = (ch.slots || []).map(s => {
    const eqVid = String(s.equipped || "none");
    const activeVar = (s.variants || []).find(v => v.variant_id === eqVid) || null;
    const varOpts = [`<option value="none">(None / Unequipped)</option>`].concat(
      (s.variants || []).map(v => `<option value="${esc(v.variant_id)}" ${v.variant_id === eqVid ? "selected" : ""}>${esc(v.label || v.variant_id)}</option>`)
    ).join("");
    const thumbHtml = activeVar && activeVar.preview_url
      ? `<img src="${esc(activeVar.preview_url)}?v=${modVer}" alt="" style="width:36px;height:36px;object-fit:contain;border-radius:6px;border:1px solid var(--line);background:repeating-conic-gradient(#1b2230 0% 25%,#141923 0% 50%) 50%/10px 10px;flex-shrink:0;image-rendering:${ch.pixel_crisp ? "pixelated" : "auto"}">`
      : `<div style="width:36px;height:36px;border-radius:6px;border:1px dashed var(--line);background:repeating-conic-gradient(#1b2230 0% 25%,#141923 0% 50%) 50%/10px 10px;display:flex;align-items:center;justify-content:center;font-size:10px;color:var(--dim);flex-shrink:0">—</div>`;
    const isUnequipped = !eqVid || eqVid === "none";
    return `
      <div class="mod-slot-row">
        <div class="mod-slot-top">
          ${thumbHtml}
          <div style="min-width:0">
            <div style="font-size:12.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${esc(s.slot)}">${esc(s.slot)}</div>
            <div class="field-hint" style="margin:0;font-size:10.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="Bone: ${esc(s.bone_id)}">${esc(s.bone_id)}</div>
          </div>
          <div class="mod-slot-actions">
            <label style="font-size:11px;display:inline-flex;align-items:center;gap:4px;opacity:${isUnequipped ? "0.45" : "1"}">
              <input type="checkbox" class="mod-slot-vis" data-mod-vis="${esc(s.slot)}" ${(s.visible !== false && !isUnequipped) ? "checked" : ""} ${isUnequipped ? "disabled" : ""}> Vis
            </label>
            <button type="button" class="btn btn-sm mod-ai-gear-btn" data-mod-ai-slot="${esc(s.slot)}" style="font-size:11px;padding:3px 7px" title="Generate AI equipment piece for this slot">+ AI Gear</button>
          </div>
        </div>
        <select class="input mod-slot-sel" data-mod-slot="${esc(s.slot)}">${varOpts}</select>
      </div>`;
  }).join("");
}

document.getElementById("modCharCreateBtn").onclick = async () => {
  const proj = getActiveProject();
  const srcVal = (document.getElementById("modHeroSpriteSel") || {}).value || "";
  const [srcJobId, srcFile] = srcVal.includes("||") ? srcVal.split("||") : ["", ""];
  const payload = {
    name: document.getElementById("modCharName").value.trim() || "Modular Knight Hero",
    rigId: document.getElementById("modCharRigSel").value || "humanoid_standard",
    cellSize: Number(document.getElementById("modCharCellSel").value || 256),
    pixelCrisp: document.getElementById("modCharPixelChk").checked,
    projectId: proj ? proj.id : "",
    sourceJobId: srcJobId || "",
    sourceFile: srcFile || "",
    renderDefaultClips: true,
  };
  const r = await fetch("/api/modular_characters", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.selectedModCharId = d.modular_character.id;
  state.modularCharacters = [d.modular_character, ...state.modularCharacters.filter(c => c.id !== d.modular_character.id)];
  renderModCharSelector();
  renderModCharEditor();
  showToast(`Created modular character ${d.modular_character.name}`, "ok");
};

const _modAiGenBtn = document.getElementById("modAiGenBtn");
if (_modAiGenBtn) {
  _modAiGenBtn.onclick = async () => {
    const prompt = (document.getElementById("modAiPromptInput") || {}).value?.trim() || "";
    if (!prompt) { showToast("Enter a paperdoll character prompt first", "err"); return; }
    const proj = getActiveProject();
    const r = await fetch("/api/modular_characters/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("modCharName").value.trim() || "Modular AI Hero",
        rigId: document.getElementById("modCharRigSel").value || "humanoid_standard",
        cellSize: Number(document.getElementById("modCharCellSel").value || 256),
        pixelCrisp: document.getElementById("modCharPixelChk").checked,
        projectId: proj ? proj.id : "",
        prompt,
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    showToast(`Queued AI paperdoll job ${d.job_id}`, "ok");
  };
}

document.getElementById("modCharSelect").onchange = (e) => {
  state.selectedModCharId = e.target.value;
  modStageState.frameIdx = 0;
  renderModCharEditor();
};
document.getElementById("modDirSel").onchange = (e) => {
  state.modActiveDir = e.target.value;
  modStageState.frameIdx = 0;
  renderModCharEditor();
};
document.getElementById("modActionPills").addEventListener("click", (e) => {
  const b = e.target.closest("[data-mod-act]");
  if (!b) return;
  state.modActiveAction = b.dataset.modAct;
  modStageState.frameIdx = 0;
  renderModCharEditor();
});

const _modPlayBtn = document.getElementById("modPlayToggleBtn");
if (_modPlayBtn) {
  _modPlayBtn.onclick = () => {
    modStageState.playing = !modStageState.playing;
    if (modStageState.playing && modStageState.editMode) modStageState.editMode = false;
    renderModCharEditor();
  };
}
const _modScrub = document.getElementById("modFrameScrub");
if (_modScrub) {
  _modScrub.oninput = (e) => {
    modStageState.playing = false;
    modStageState.frameIdx = Number(e.target.value || 0);
    drawModStageCanvas();
  };
}
const _modEditBtn = document.getElementById("modEditRigBtn");
if (_modEditBtn) {
  _modEditBtn.onclick = () => {
    modStageState.editMode = !modStageState.editMode;
    if (modStageState.editMode) {
      modStageState.playing = false;
      modStageState.frameIdx = 0;
    }
    const cvs = document.getElementById("modStageCanvas");
    if (cvs) cvs.style.cursor = modStageState.editMode ? "crosshair" : "default";
    renderModCharEditor();
  };
}
const _modResetBtn = document.getElementById("modResetRigBtn");
if (_modResetBtn) {
  _modResetBtn.onclick = async () => {
    const ch = getSelectedModChar();
    if (!ch) return;
    const boneNulls = Object.fromEntries(Object.keys(ch.bone_overrides || {}).map(k => [k, null]));
    const pivNulls = Object.fromEntries(Object.keys(ch.pivot_overrides || {}).map(k => [k, null]));
    if (!Object.keys(boneNulls).length && !Object.keys(pivNulls).length) {
      showToast("No custom joint or pivot overrides to reset", "ok");
      return;
    }
    const r = await fetch(`/api/modular_characters/${encodeURIComponent(ch.id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ boneOverrides: boneNulls, pivotOverrides: pivNulls }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    await document.getElementById("modRenderBtn").onclick();
  };
}

// Modular stage pointer editing & dopesheet are unified in app_pro_editors.js.

document.getElementById("modLoadoutSel").onchange = async (e) => {
  const ch = getSelectedModChar();
  if (!ch) return;
  const r = await fetch(`/api/modular_characters/${encodeURIComponent(ch.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ loadout: e.target.value }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  await document.getElementById("modRenderBtn").onclick();
};
document.getElementById("modSlotsList").addEventListener("change", async (e) => {
  const ch = getSelectedModChar();
  if (!ch) return;
  const slotSel = e.target.closest(".mod-slot-sel");
  const visChk = e.target.closest(".mod-slot-vis");
  const patch = {};
  if (slotSel) patch.slotEquip = { [slotSel.dataset.modSlot]: slotSel.value };
  if (visChk) patch.slotVisibility = { [visChk.dataset.modVis]: visChk.checked };
  if (!slotSel && !visChk) return;
  const r = await fetch(`/api/modular_characters/${encodeURIComponent(ch.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  await document.getElementById("modRenderBtn").onclick();
});
document.getElementById("modSlotsList").addEventListener("click", (e) => {
  const btn = e.target.closest(".mod-ai-gear-btn");
  if (!btn) return;
  modStageState.aiGearSlot = btn.dataset.modAiSlot || "weapon";
  const drawer = document.getElementById("modAiGearDrawer");
  const title = document.getElementById("modAiGearTitle");
  const inp = document.getElementById("modAiGearPrompt");
  if (title) title.textContent = `Generate AI Gear for Slot: ${modStageState.aiGearSlot}`;
  if (drawer) drawer.style.display = "block";
  if (inp) { inp.value = ""; inp.focus(); }
});
const _modAiGearCancelBtn = document.getElementById("modAiGearCancelBtn");
if (_modAiGearCancelBtn) {
  _modAiGearCancelBtn.onclick = () => {
    const drawer = document.getElementById("modAiGearDrawer");
    if (drawer) drawer.style.display = "none";
  };
}
const _modAiGearConfirmBtn = document.getElementById("modAiGearConfirmBtn");
if (_modAiGearConfirmBtn) {
  _modAiGearConfirmBtn.onclick = async () => {
    const ch = getSelectedModChar();
    const slot = modStageState.aiGearSlot || "weapon";
    const prompt = (document.getElementById("modAiGearPrompt") || {}).value?.trim() || "";
    if (!ch || !prompt) { showToast("Enter an item description first", "err"); return; }
    const r = await fetch(`/api/modular_characters/${encodeURIComponent(ch.id)}/generate_part`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ slot, prompt }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    const drawer = document.getElementById("modAiGearDrawer");
    if (drawer) drawer.style.display = "none";
    showToast(`Queued AI ${slot} generation (${d.job_id})`, "ok");
  };
}
document.getElementById("modRenderBtn").onclick = async () => {
  const ch = getSelectedModChar();
  if (!ch) return;
  const r = await fetch(`/api/modular_characters/${encodeURIComponent(ch.id)}/render`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ showSkeleton: document.getElementById("modShowSkelChk").checked }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.modularCharacters = state.modularCharacters.map(c => c.id === ch.id ? d.modular_character : c);
  renderModCharEditor();
  showToast(`Rendered modular rig clips (${d.modular_character.active_loadout})`, "ok");
};
async function exportSelectedModChar(engine) {
  const ch = getSelectedModChar();
  if (!ch) { showToast("Create or select a modular character first", "err"); return; }
  const r = await fetch(`/api/modular_characters/${encodeURIComponent(ch.id)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ targetEngine: engine }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  document.getElementById("modExportResult").innerHTML =
    `Exported (${esc(engine)}, ${res.files_count} files) → <code>${esc(res.pack_dir)}</code> · <a href="${esc(res.download_url)}" target="_blank" style="color:var(--accent)">Download ZIP</a>`;
  openKitExportBanner(`Exported ${ch.name} (${engine}: ${res.files_count} files) → ${res.pack_dir}`, res);
  showToast(`Exported ${ch.name} (${engine})`, "ok");
}
document.getElementById("modExportGodotBtn").onclick = () => exportSelectedModChar("godot4");
document.getElementById("modExportUnityBtn").onclick = () => exportSelectedModChar("unity");
document.getElementById("modExportGenericBtn").onclick = () => exportSelectedModChar("generic");

// =========================================================================
// SLICE 14: VISUAL UI LAYOUT BUILDER
// =========================================================================
const UIL_ANCHORS = {
  top_left: [0, 0, 0, 0],
  top_center: [0.5, 0, 0.5, 0],
  top_right: [1, 0, 1, 0],
  center_left: [0, 0.5, 0, 0.5],
  center: [0.5, 0.5, 0.5, 0.5],
  center_right: [1, 0.5, 1, 0.5],
  bottom_left: [0, 1, 0, 1],
  bottom_center: [0.5, 1, 0.5, 1],
  bottom_right: [1, 1, 1, 1],
  full_rect: [0, 0, 1, 1],
};

function setUikSubMode(sub) {
  state.uikSubMode = sub === "builder" ? "builder" : "kit";
  const isB = state.uikSubMode === "builder";
  const kBtn = document.getElementById("uikSubKitBtn");
  const bBtn = document.getElementById("uikSubBuilderBtn");
  if (kBtn) kBtn.classList.toggle("active", !isB);
  if (bBtn) bBtn.classList.toggle("active", isB);
  const kForm = document.getElementById("uikKitFormPanel");
  const bForm = document.getElementById("uiLayoutFormPanel");
  if (kForm) kForm.style.display = isB ? "none" : "";
  if (bForm) bForm.style.display = isB ? "" : "none";
  const kEd = document.getElementById("uikEditorCard");
  const bEd = document.getElementById("uiLayoutBuilderCard");
  if (kEd) kEd.classList.toggle("open", state.activeCategory === "ui_kits" && !isB);
  if (bEd) bEd.classList.toggle("open", state.activeCategory === "ui_kits" && isB);
  if (isB) {
    renderUiLayoutSelectors();
    renderUiLayoutBuilder();
    const vc = document.getElementById("viewCreate");
    const rb = document.getElementById("toggleRailBtn");
    if (state.activeCategory === "ui_kits" && vc) {
      vc.classList.add("rail-collapsed");
      if (rb) rb.textContent = "Show Controls";
    }
  } else {
    renderUiPresetsGrid();
    renderUiKitSelector();
    renderUiKitEditor();
  }
}

document.getElementById("uikSubKitBtn").onclick = () => setUikSubMode("kit");
document.getElementById("uikSubBuilderBtn").onclick = () => setUikSubMode("builder");
document.getElementById("uikOpenBuilderBtn").onclick = () => {
  const k = getSelectedUiKit();
  if (k && document.getElementById("uilKitSel")) document.getElementById("uilKitSel").value = k.id;
  setUikSubMode("builder");
};

function getSelectedUiLayout() {
  if (!state.uiLayouts.length) return null;
  return state.uiLayouts.find(l => l.id === state.selectedUiLayoutId) || state.uiLayouts[0];
}

function renderUiLayoutSelectors() {
  const lSel = document.getElementById("uilSelect");
  const kSel = document.getElementById("uilKitSel");
  if (kSel) {
    const prevK = kSel.value;
    kSel.innerHTML = [`<option value="">Wireframe (No Kit)</option>`].concat(
      state.uiKits.map(k => `<option value="${esc(k.id)}">${esc(k.name)} (${esc(k.preset)})</option>`)
    ).join("");
    if (prevK && state.uiKits.some(k => k.id === prevK)) kSel.value = prevK;
    else if (state.selectedUiKitId && state.uiKits.some(k => k.id === state.selectedUiKitId)) kSel.value = state.selectedUiKitId;
  }
  if (lSel) {
    const active = getSelectedUiLayout();
    if (active) state.selectedUiLayoutId = active.id;
    lSel.innerHTML = state.uiLayouts.length
      ? state.uiLayouts.map(l => `<option value="${esc(l.id)}">${esc(l.name)} (${l.canvas_width}×${l.canvas_height} · ${l.elements?.length || 0} el)</option>`).join("")
      : `<option value="">No saved UI layouts yet</option>`;
    if (state.selectedUiLayoutId) lSel.value = state.selectedUiLayoutId;
  }
}

function _uilRespRect(el, dw, dh, vw, vh, byId = null, _seen = null) {
  let px0 = 0, py0 = 0, pdw = dw, pdh = dh, ptw = vw, pth = vh;
  const pid = el.parent_id ? String(el.parent_id) : "";
  if (pid && byId && byId[pid]) {
    const seen = _seen || new Set();
    if (el.id) seen.add(String(el.id));
    if (!seen.has(pid)) {
      const par = byId[pid];
      [px0, py0, ptw, pth] = _uilRespRect(par, dw, dh, vw, vh, byId, seen);
      pdw = Math.max(16, Number(par.width || ptw));
      pdh = Math.max(8, Number(par.height || pth));
    }
  }
  const [ax0, ay0, ax1, ay1] = UIL_ANCHORS[el.anchor || "top_left"] || UIL_ANCHORS.top_left;
  const x = Number(el.x || 0), y = Number(el.y || 0);
  const w = Math.max(16, Number(el.width || 64)), h = Math.max(8, Number(el.height || 32));
  const rx0 = px0 + Math.round(ax0 * ptw + (x - ax0 * pdw));
  const ry0 = py0 + Math.round(ay0 * pth + (y - ay0 * pdh));
  const rx1 = px0 + Math.round(ax1 * ptw + (x + w - ax1 * pdw));
  const ry1 = py0 + Math.round(ay1 * pth + (y + h - ay1 * pdh));
  return [rx0, ry0, Math.max(8, rx1 - rx0), Math.max(8, ry1 - ry0)];
}

const _uilUndoStack = [];
const _uilRedoStack = [];
let _uilDraftDirty = false;
window._isUiLayoutDraftDirty = () => _uilDraftDirty;
window._hasSceneOrLayoutDraft = () => (_scDraftDirty || _uilDraftDirty);
function _pushUilHistory(layout) {
  if (!layout) return;
  _uilDraftDirty = true;
  _uilUndoStack.push({
    layoutId: layout.id,
    elements: JSON.parse(JSON.stringify(layout.elements || [])),
    selectedId: state.uilSelectedElId || "",
  });
  if (_uilUndoStack.length > 50) _uilUndoStack.shift();
  _uilRedoStack.length = 0;
}

function _uilWrapFillText(ctx, text, rx, ry, rw, rh, align, fontStr, color) {
  if (!text || rw <= 4 || rh <= 4) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(rx, ry, rw, rh);
  ctx.clip();
  ctx.font = fontStr;
  ctx.fillStyle = color;
  ctx.textAlign = align || "left";
  ctx.textBaseline = "middle";
  const words = String(text).split(/\s+/).filter(Boolean);
  const lines = [];
  let cur = words[0] || "";
  for (let i = 1; i < words.length; i++) {
    const cand = cur + " " + words[i];
    if (ctx.measureText(cand).width <= rw) cur = cand;
    else { lines.push(cur); cur = words[i]; }
  }
  if (cur) lines.push(cur);
  const m = ctx.measureText("Ag");
  const lh = Math.max(14, Math.ceil((m.actualBoundingBoxAscent || 11) + (m.actualBoundingBoxDescent || 4) + 4));
  const tx = align === "center" ? rx + rw / 2 : (align === "right" ? rx + rw : rx);
  let cy = ry + Math.max(lh * 0.5, (rh - lines.length * lh) * 0.5 + lh * 0.5);
  for (const ln of lines) {
    ctx.fillStyle = "rgba(10,14,20,0.75)";
    ctx.fillText(ln, tx + 1, cy + 1);
    ctx.fillStyle = color;
    ctx.fillText(ln, tx, cy);
    cy += lh;
    if (cy - lh * 0.5 > ry + rh) break;
  }
  ctx.restore();
}

function _uilGetKit(layout) {
  if (!layout || !layout.ui_kit_id) return null;
  return state.uiKits.find(k => k.id === layout.ui_kit_id) || null;
}

function _uilGetTex(kit, compId) {
  if (!kit || !compId) return null;
  const comp = (kit.components || []).find(c => c.id === compId);
  if (!comp || !comp.preview_url) return null;
  const key = `${kit.id}:${comp.id}:${kit.updated_at || ""}`;
  if (state.uilTexCache[key]) return state.uilTexCache[key];
  const img = new Image();
  img.onload = () => drawUiLayoutCanvas();
  img.src = comp.preview_url;
  state.uilTexCache[key] = img;
  return img;
}

function _uilDrawNineSlice(ctx, img, dx, dy, dw, dh, m) {
  if (!img || !img.complete || !img.naturalWidth || dw <= 0 || dh <= 0) return false;
  const sw = img.naturalWidth, sh = img.naturalHeight;
  if (!m || m.length !== 4) {
    ctx.drawImage(img, dx, dy, dw, dh);
    return true;
  }
  let [ml, mt, mr, mb] = m.map(v => Math.max(0, Number(v) || 0));
  const maxX = Math.max(0, Math.min(sw - 2, dw));
  const maxY = Math.max(0, Math.min(sh - 2, dh));
  if (ml + mr > maxX && ml + mr > 0) { const s = maxX / (ml + mr); ml = Math.floor(ml * s); mr = Math.max(0, maxX - ml); }
  if (mt + mb > maxY && mt + mb > 0) { const s = maxY / (mt + mb); mt = Math.floor(mt * s); mb = Math.max(0, maxY - mt); }
  const scw = Math.max(1, sw - ml - mr), sch = Math.max(1, sh - mt - mb);
  const dcw = Math.max(0, dw - ml - mr), dch = Math.max(0, dh - mt - mb);
  const sx = [[0, ml, dx, ml], [ml, scw, dx + ml, dcw], [sw - mr, mr, dx + dw - mr, mr]];
  const sy = [[0, mt, dy, mt], [mt, sch, dy + mt, dch], [sh - mb, mb, dy + dh - mb, mb]];
  for (const [sy0, sh0, dy0, dh0] of sy) {
    if (sh0 <= 0 || dh0 <= 0) continue;
    for (const [sx0, sw0, dx0, dw0] of sx) {
      if (sw0 <= 0 || dw0 <= 0) continue;
      ctx.drawImage(img, sx0, sy0, sw0, sh0, dx0, dy0, dw0, dh0);
    }
  }
  return true;
}

function _uilCanvasTransform() {
  const cv = document.getElementById("uilCanvas");
  const vw = Math.max(320, state.uilViewW || 1280);
  const vh = Math.max(240, state.uilViewH || 720);
  const pad = 16;
  const s = Math.min((cv.width - pad * 2) / vw, (cv.height - pad * 2) / vh);
  const ox = Math.round((cv.width - vw * s) * 0.5);
  const oy = Math.round((cv.height - vh * s) * 0.5);
  return { cv, vw, vh, s, ox, oy };
}

function drawUiLayoutCanvas() {
  const cv = document.getElementById("uilCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#070a10";
  ctx.fillRect(0, 0, cv.width, cv.height);

  const layout = getSelectedUiLayout();
  if (!layout) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Create or select a UI layout above to begin designing.", cv.width / 2, cv.height / 2);
    return;
  }

  const { vw, vh, s, ox, oy } = _uilCanvasTransform();
  const dw = Math.max(320, Number(layout.canvas_width || 1280));
  const dh = Math.max(240, Number(layout.canvas_height || 720));
  const kit = _uilGetKit(layout);
  const ds = (kit && kit.design_system) || {};
  const marginsMap = ds.nine_slice_margins || {};
  const isPixel = ds.geometry_style === "pixel_crisp";

  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(s, s);
  ctx.imageSmoothingEnabled = !isPixel;

  ctx.fillStyle = layout.background_color || "#0D131D";
  ctx.fillRect(0, 0, vw, vh);
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = Math.max(1, 1.5 / s);
  ctx.strokeRect(0, 0, vw, vh);

  // Grid overlay
  if (document.getElementById("uilSnapChk").checked) {
    const g = Math.max(8, Number(document.getElementById("uilGridSizeSel").value || 16));
    ctx.strokeStyle = "rgba(148,163,184,0.10)";
    ctx.lineWidth = 1 / s;
    for (let x = g; x < vw; x += g) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, vh); ctx.stroke(); }
    for (let y = g; y < vh; y += g) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(vw, y); ctx.stroke(); }
  }

  const sorted = [...(layout.elements || [])].sort((a, b) => Number(a.z_index || 0) - Number(b.z_index || 0));
  const byId = Object.fromEntries(sorted.filter(e => e.id).map(e => [e.id, e]));
  for (const el of sorted) {
    if (el.visible === false) continue;
    const [rx, ry, rw, rh] = _uilRespRect(el, dw, dh, vw, vh, byId);
    ctx.save();
    ctx.globalAlpha = Number(el.opacity != null ? el.opacity : 1);
    const img = _uilGetTex(kit, el.component_id);
    const m = marginsMap[el.component_id];

    if (el.type === "slot_grid") {
      const cols = Math.max(1, Number(el.cols || 5)), rows = Math.max(1, Number(el.rows || 1)), gap = Math.max(0, Number(el.gap || 8));
      const cw = Math.max(12, Math.floor((rw - gap * (cols - 1)) / cols));
      const ch = Math.max(12, Math.floor((rh - gap * (rows - 1)) / rows));
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const sx = rx + c * (cw + gap), sy = ry + r * (ch + gap);
          if (!_uilDrawNineSlice(ctx, img, sx, sy, cw, ch, m)) {
            ctx.fillStyle = "rgba(30,41,59,0.85)"; ctx.strokeStyle = "#475569"; ctx.lineWidth = 1.5;
            ctx.fillRect(sx, sy, cw, ch); ctx.strokeRect(sx, sy, cw, ch);
          }
        }
      }
    } else if (el.type === "bar") {
      if (!_uilDrawNineSlice(ctx, img, rx, ry, rw, rh, m)) {
        ctx.fillStyle = "#0f172a"; ctx.strokeStyle = "#64748b"; ctx.fillRect(rx, ry, rw, rh); ctx.strokeRect(rx, ry, rw, rh);
      }
      const ratio = Math.max(0, Math.min(1, Number(el.value || 0) / Math.max(1, Number(el.max_value || 100))));
      const fimg = _uilGetTex(kit, el.fill_component_id || "bar_fill_health");
      const fm = marginsMap[el.fill_component_id || "bar_fill_health"];
      const fw = Math.max(8, Math.round((rw - 4) * ratio));
      if (ratio > 0.01 && !_uilDrawNineSlice(ctx, fimg, rx + 2, ry + 2, fw, Math.max(6, rh - 4), fm)) {
        ctx.fillStyle = "#d94e5d"; ctx.fillRect(rx + 2, ry + 2, fw, Math.max(6, rh - 4));
      }
      if (el.text) {
        const lpos = String(el.label_position || "overlay").toLowerCase();
        const fsPx = Math.max(10, Number(el.font_size || 13));
        const fontStr = `bold ${fsPx}px sans-serif`;
        const tCol = el.text_color || "#eef3fa";
        if (lpos === "above") {
          _uilWrapFillText(ctx, el.text, rx, Math.max(2, ry - fsPx - 6), rw, fsPx + 4, "left", fontStr, tCol);
        } else if (lpos === "left") {
          _uilWrapFillText(ctx, el.text, Math.max(2, rx - 108), ry + 1, 100, rh - 2, "right", fontStr, tCol);
        } else {
          _uilWrapFillText(ctx, el.text, rx + 8, ry + 1, rw - 16, rh - 2, "left", fontStr, tCol);
        }
      }
    } else if (el.type === "tab_bar") {
      const tabs = (el.tabs && el.tabs.length) ? el.tabs : ["Tab 1", "Tab 2", "Tab 3"];
      const gap = Math.max(2, Number(el.gap || 6)), tw = Math.max(24, Math.floor((rw - gap * (tabs.length - 1)) / tabs.length));
      tabs.forEach((t, ti) => {
        const tx = rx + ti * (tw + gap);
        const timg = _uilGetTex(kit, ti === 0 ? "tab_selected" : "tab_normal") || img;
        if (!_uilDrawNineSlice(ctx, timg, tx, ry, tw, rh, m)) {
          ctx.fillStyle = ti === 0 ? "#2c4160" : "#18202e"; ctx.strokeStyle = "#52a5e0";
          ctx.fillRect(tx, ry, tw, rh); ctx.strokeRect(tx, ry, tw, rh);
        }
        _uilWrapFillText(ctx, String(t), tx + 4, ry + 2, tw - 8, rh - 4, "center", `600 ${Math.max(10, Number(el.font_size || 13))}px sans-serif`, el.text_color || "#eef3fa");
      });
    } else if (el.type === "label") {
      _uilWrapFillText(ctx, el.text || el.name || "Label", rx, ry, rw, rh, el.align || "left", `600 ${Math.max(10, Number(el.font_size || 16))}px sans-serif`, el.text_color || "#eef3fa");
    } else if (el.type === "icon") {
      if (img && img.complete && img.naturalWidth) ctx.drawImage(img, rx, ry, rw, rh);
      else { ctx.fillStyle = "rgba(56,189,248,0.2)"; ctx.fillRect(rx, ry, rw, rh); }
    } else if (el.type === "vbox" || el.type === "hbox" || el.type === "grid_container" || el.type === "margin_container") {
      if (!_uilDrawNineSlice(ctx, img, rx, ry, rw, rh, m)) {
        ctx.save();
        ctx.fillStyle = "rgba(15, 23, 42, 0.25)";
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeStyle = "rgba(45, 212, 191, 0.7)";
        ctx.lineWidth = Math.max(1, 1.4 / s);
        ctx.setLineDash([4 / s, 3 / s]);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.restore();
      }
    } else {
      if (!_uilDrawNineSlice(ctx, img, rx, ry, rw, rh, m)) {
        ctx.fillStyle = el.type === "button" ? "rgba(37,56,82,0.9)" : "rgba(20,28,40,0.85)";
        ctx.strokeStyle = "#52a5e0"; ctx.lineWidth = 2;
        ctx.fillRect(rx, ry, rw, rh); ctx.strokeRect(rx, ry, rw, rh);
      }
      if (el.text) {
        const al = el.type === "button" ? "center" : (el.align || "left");
        _uilWrapFillText(ctx, el.text, rx + 10, ry + 6, rw - 20, rh - 12, al, `600 ${Math.max(10, Number(el.font_size || 15))}px sans-serif`, el.text_color || "#eef3fa");
      }
    }

    if (el.id === state.uilSelectedElId) {
      ctx.globalAlpha = 1;
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = Math.max(1.5, 2.2 / s);
      ctx.setLineDash([6 / s, 4 / s]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);
      const hs = 9 / s;
      ctx.fillStyle = "#38bdf8";
      const handles = [
        [rx, ry], [rx + rw * 0.5, ry], [rx + rw, ry],
        [rx + rw, ry + rh * 0.5], [rx + rw, ry + rh],
        [rx + rw * 0.5, ry + rh], [rx, ry + rh], [rx, ry + rh * 0.5],
      ];
      for (const [hx, hy] of handles) ctx.fillRect(hx - hs * 0.5, hy - hs * 0.5, hs, hs);

      if (document.getElementById("uilAnchorsChk").checked) {
        const [ax0, ay0, ax1, ay1] = UIL_ANCHORS[el.anchor || "top_left"] || UIL_ANCHORS.top_left;
        const px = (ax0 + ax1) * 0.5 * vw, py = (ay0 + ay1) * 0.5 * vh;
        ctx.strokeStyle = "rgba(250,204,21,0.85)";
        ctx.lineWidth = 1.4 / s;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(rx + rw / 2, ry + rh / 2); ctx.stroke();
        ctx.fillStyle = "#facc15";
        ctx.beginPath(); ctx.arc(px, py, 5 / s, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.restore();
  }
  if (Array.isArray(state._uilSnapLines) && state._uilSnapLines.length) {
    ctx.save();
    ctx.strokeStyle = "rgba(244,114,182,0.88)";
    ctx.lineWidth = 1.2 / s;
    ctx.setLineDash([4 / s, 3 / s]);
    for (const ln of state._uilSnapLines) {
      ctx.beginPath();
      if (ln.axis === "x") { ctx.moveTo(ln.pos, 0); ctx.lineTo(ln.pos, vh); }
      else { ctx.moveTo(0, ln.pos); ctx.lineTo(vw, ln.pos); }
      ctx.stroke();
    }
    ctx.restore();
  }
  ctx.restore();
}

function renderUiLayoutInspector() {
  const layout = getSelectedUiLayout();
  const el = layout ? (layout.elements || []).find(e => e.id === state.uilSelectedElId) : null;
  const emptyEl = document.getElementById("uilInspEmpty");
  const formEl = document.getElementById("uilInspForm");
  if (!el) {
    if (emptyEl) emptyEl.style.display = "";
    if (formEl) formEl.style.display = "none";
    return;
  }
  if (emptyEl) emptyEl.style.display = "none";
  if (formEl) formEl.style.display = "";

  const kit = _uilGetKit(layout);
  const compSel = document.getElementById("uilElCompSel");
  const comps = (kit && kit.components) || [];
  const kitSig = `${kit ? kit.id : ""}:${comps.map(c => c.id).join(",")}`;
  if (compSel.dataset.kitSig !== kitSig) {
    compSel.dataset.kitSig = kitSig;
    compSel.innerHTML = [`<option value="">(None / Auto Shape)</option>`].concat(
      comps.map(c => `<option value="${esc(c.id)}">${esc(c.name)} (${esc(c.group)})</option>`)
    ).join("");
  }
  compSel.value = comps.some(c => c.id === el.component_id) ? el.component_id : "";

  const parentSel = document.getElementById("uilElParentSel");
  if (parentSel && layout) {
    const _UIL_CONTAINERS = new Set(["panel", "vbox", "hbox", "grid_container", "margin_container"]);
    const descendants = new Set([el.id]);
    let added = true;
    while (added) {
      added = false;
      for (const cand of (layout.elements || [])) {
        if (cand.parent_id && descendants.has(cand.parent_id) && cand.id && !descendants.has(cand.id)) {
          descendants.add(cand.id);
          added = true;
        }
      }
    }
    const cands = (layout.elements || []).filter(c => _UIL_CONTAINERS.has(c.type) && c.id && !descendants.has(c.id));
    parentSel.innerHTML = [`<option value="">(Root Canvas)</option>`].concat(
      cands.map(c => `<option value="${esc(c.id)}">${esc(c.name || c.id)} (${esc(c.type)})</option>`)
    ).join("");
    parentSel.value = cands.some(c => c.id === el.parent_id) ? el.parent_id : "";
  }

  document.getElementById("uilElName").value = el.name || "";
  document.getElementById("uilElAnchorSel").value = el.anchor || "top_left";
  document.getElementById("uilElX").value = el.x ?? 0;
  document.getElementById("uilElY").value = el.y ?? 0;
  document.getElementById("uilElW").value = el.width ?? 120;
  document.getElementById("uilElH").value = el.height ?? 48;
  document.getElementById("uilElText").value = el.text || "";
  const alSel = document.getElementById("uilElAlignSel");
  if (alSel) alSel.value = el.align || (el.type === "button" ? "center" : "left");
  const lpSel = document.getElementById("uilElLabelPosSel");
  if (lpSel) lpSel.value = el.label_position || "overlay";
  const fillSel = document.getElementById("uilElFillCompSel");
  if (fillSel) {
    if (fillSel.dataset.kitSig !== kitSig) {
      fillSel.dataset.kitSig = kitSig;
      const fills = comps.filter(c => String(c.id).startsWith("bar_fill_"));
      const fallback = ["bar_fill_health", "bar_fill_stamina", "bar_fill_mana"];
      const opts = fills.length ? fills.map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`) : fallback.map(f => `<option value="${f}">${f}</option>`);
      fillSel.innerHTML = [`<option value="">(Default)</option>`].concat(opts).join("");
    }
    fillSel.value = el.fill_component_id || "";
  }
  document.getElementById("uilElFontSize").value = el.font_size ?? 16;
  document.getElementById("uilElTextColor").value = (el.text_color || "#eef3fa").slice(0, 7);
  document.getElementById("uilElValue").value = el.value ?? 75;
  document.getElementById("uilElMaxValue").value = el.max_value ?? 100;
  document.getElementById("uilElCols").value = el.cols ?? 5;
  document.getElementById("uilElRows").value = el.rows ?? 1;
  const gapInp = document.getElementById("uilElGap");
  if (gapInp) gapInp.value = el.gap ?? 8;
  const tabsInp = document.getElementById("uilElTabs");
  if (tabsInp) tabsInp.value = Array.isArray(el.tabs) ? el.tabs.join(", ") : "";
  document.getElementById("uilElZ").value = el.z_index ?? 1;
  document.getElementById("uilElOpacity").value = el.opacity ?? 1;
  document.getElementById("uilElActionId").value = el.action_id || "";
}

function renderUiLayoutBuilder() {
  const layout = getSelectedUiLayout();
  const titleEl = document.getElementById("uilEditorTitle");
  const resEl = document.getElementById("uilResBadge");
  const qaEl = document.getElementById("uilQaBadge");
  const layersEl = document.getElementById("uilLayersList");
  if (!layout) {
    if (titleEl) titleEl.textContent = "No UI Layout Selected";
    if (qaEl) qaEl.textContent = "QA —";
    if (layersEl) layersEl.innerHTML = `<div class="field-hint">Create a layout above.</div>`;
    renderUiLayoutInspector();
    drawUiLayoutCanvas();
    return;
  }
  titleEl.textContent = layout.name;
  resEl.textContent = `Design ${layout.canvas_width}×${layout.canvas_height} · View ${state.uilViewW}×${state.uilViewH}`;
  const qa = layout.qa || {};
  qaEl.textContent = qa.score != null ? `QA ${qa.score}/100 (${qa.grade}) · ${qa.element_count} el` : `${layout.elements?.length || 0} elements`;
  qaEl.className = `pill ${(qa.score || 0) >= 85 ? "teal" : "amber"}`;

  const elems = layout.elements || [];
  if (!elems.some(e => e.id === state.uilSelectedElId)) {
    state.uilSelectedElId = elems.length ? elems[elems.length - 1].id : "";
  }
  const byZDesc = [...elems].sort((a, b) => Number(b.z_index || 0) - Number(a.z_index || 0));
  layersEl.innerHTML = byZDesc.map(el => `
    <div class="uil-layer-row ${el.id === state.uilSelectedElId ? "active" : ""}" data-uil-layer="${esc(el.id)}">
      <input type="checkbox" class="uil-vis-cb" data-uil-vis="${esc(el.id)}" ${el.visible !== false ? "checked" : ""} title="Toggle visibility">
      <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(el.name || el.id)}</span>
      <span class="pill" style="font-size:10px;padding:1px 5px">${esc(el.type)}</span>
    </div>
  `).join("");

  renderUiLayoutInspector();
  drawUiLayoutCanvas();
}

document.getElementById("uilSelect").onchange = (e) => {
  state.selectedUiLayoutId = e.target.value;
  state.uilSelectedElId = "";
  renderUiLayoutBuilder();
};

document.getElementById("uilCreateBtn").onclick = async () => {
  const [cw, ch] = (document.getElementById("uilCanvasSizeSel").value || "1280x720").split("x").map(Number);
  const proj = getActiveProject();
  const r = await fetch("/api/ui_layouts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: document.getElementById("uilNameInput").value.trim() || "UI Screen Layout",
      uiKitId: document.getElementById("uilKitSel").value || "",
      projectId: proj ? proj.id : "",
      template: document.getElementById("uilTemplateSel").value || "hud",
      canvasWidth: cw || 1280,
      canvasHeight: ch || 720,
      gridSize: Number(document.getElementById("uilGridSizeSel").value || 16),
      snapToGrid: document.getElementById("uilSnapChk").checked,
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const d = await r.json();
  state.selectedUiLayoutId = d.ui_layout.id;
  state.uiLayouts = [d.ui_layout, ...state.uiLayouts.filter(l => l.id !== d.ui_layout.id)];
  state.uilViewW = d.ui_layout.canvas_width;
  state.uilViewH = d.ui_layout.canvas_height;
  renderUiLayoutSelectors();
  renderUiLayoutBuilder();
  showToast(`Created UI layout ${d.ui_layout.name}`, "ok");
};

document.getElementById("uilViewportBar").addEventListener("click", (e) => {
  const b = e.target.closest("[data-uilvp]");
  if (!b) return;
  document.querySelectorAll("#uilViewportBar button").forEach(x => x.classList.toggle("active", x === b));
  const [vw, vh] = b.dataset.uilvp.split("x").map(Number);
  state.uilViewW = vw || 1280;
  state.uilViewH = vh || 720;
  renderUiLayoutBuilder();
});
document.getElementById("uilSnapChk").onchange = () => drawUiLayoutCanvas();
document.getElementById("uilGridSizeSel").onchange = () => drawUiLayoutCanvas();
document.getElementById("uilAnchorsChk").onchange = () => drawUiLayoutCanvas();

document.querySelectorAll("[data-uil-add]").forEach(btn => {
  btn.onclick = () => {
    const layout = getSelectedUiLayout();
    if (!layout) { showToast("Create or select a layout first", "err"); return; }
    const t = btn.dataset.uilAdd;
    const n = (layout.elements || []).length + 1;
    const defaults = {
      panel: { width: 320, height: 200, component_id: "panel_sub", text: "" },
      vbox: { width: 260, height: 240, component_id: "", gap: 8, text: "" },
      hbox: { width: 340, height: 64, component_id: "", gap: 8, text: "" },
      grid_container: { width: 280, height: 180, component_id: "", cols: 3, rows: 2, gap: 8, text: "" },
      margin_container: { width: 320, height: 220, component_id: "", gap: 12, text: "" },
      button: { width: 160, height: 48, component_id: "button_normal", text: "Action", action_id: `action_${n}` },
      bar: { width: 256, height: 28, component_id: "bar_frame", fill_component_id: "bar_fill_health", text: "Vital", label_position: "overlay", value: 78, max_value: 100 },
      slot: { width: 64, height: 64, component_id: "slot_normal", action_id: `slot_${n}` },
      slot_grid: { width: 280, height: 64, component_id: "slot_normal", cols: 4, rows: 1, gap: 8 },
      label: { width: 220, height: 32, component_id: "", text: "Label Text", font_size: 16 },
      tab_bar: { width: 360, height: 40, component_id: "tab_normal", tabs: ["Tab 1", "Tab 2", "Tab 3"] },
      icon: { width: 64, height: 64, component_id: "" },
      separator: { width: 280, height: 18, component_id: "separator_ornate" },
    }[t] || { width: 160, height: 48 };
    const newEl = {
      id: `${t}_${Date.now().toString(36).slice(-4)}_${n}`,
      name: `${t.replace("_", " ").toUpperCase()} ${n}`,
      type: t,
      anchor: "top_left",
      x: 48 + ((n * 16) % 160),
      y: 48 + ((n * 16) % 160),
      z_index: n + 5,
      visible: true,
      opacity: 1.0,
      text_color: "#EEF3FA",
      align: t === "button" ? "center" : "left",
      ...defaults,
    };
    _pushUilHistory(layout);
    layout.elements = [...(layout.elements || []), newEl];
    state.uilSelectedElId = newEl.id;
    renderUiLayoutBuilder();
  };
});

document.getElementById("uilLayersList").addEventListener("click", (e) => {
  const vis = e.target.closest(".uil-vis-cb");
  const layout = getSelectedUiLayout();
  if (!layout) return;
  if (vis) {
    const el = (layout.elements || []).find(x => x.id === vis.dataset.uilVis);
    if (el) {
      _pushUilHistory(layout);
      el.visible = vis.checked;
      drawUiLayoutCanvas();
    }
    return;
  }
  const row = e.target.closest("[data-uil-layer]");
  if (!row) return;
  state.uilSelectedElId = row.dataset.uilLayer;
  renderUiLayoutBuilder();
});

let _uilLastInspHistKey = "";
[
  ["uilElName", "name", "str"],
  ["uilElParentSel", "parent_id", "str"],
  ["uilElCompSel", "component_id", "str"],
  ["uilElAnchorSel", "anchor", "str"],
  ["uilElX", "x", "num"],
  ["uilElY", "y", "num"],
  ["uilElW", "width", "num"],
  ["uilElH", "height", "num"],
  ["uilElText", "text", "str"],
  ["uilElAlignSel", "align", "str"],
  ["uilElLabelPosSel", "label_position", "str"],
  ["uilElFillCompSel", "fill_component_id", "str"],
  ["uilElFontSize", "font_size", "num"],
  ["uilElTextColor", "text_color", "str"],
  ["uilElValue", "value", "num"],
  ["uilElMaxValue", "max_value", "num"],
  ["uilElCols", "cols", "num"],
  ["uilElRows", "rows", "num"],
  ["uilElGap", "gap", "num"],
  ["uilElZ", "z_index", "num"],
  ["uilElOpacity", "opacity", "num"],
  ["uilElActionId", "action_id", "str"],
].forEach(([domId, prop, kind]) => {
  const inp = document.getElementById(domId);
  if (!inp) return;
  inp.onfocus = () => { _uilLastInspHistKey = ""; };
  inp.oninput = () => {
    const layout = getSelectedUiLayout();
    const el = layout && (layout.elements || []).find(x => x.id === state.uilSelectedElId);
    if (!el) return;
    const histKey = `${layout.id}:${el.id}:${prop}`;
    if (histKey !== _uilLastInspHistKey) {
      _pushUilHistory(layout);
      _uilLastInspHistKey = histKey;
    }
    if (prop === "parent_id") {
      const dw = Math.max(320, Number(layout.canvas_width || 1280));
      const dh = Math.max(240, Number(layout.canvas_height || 720));
      const byId = Object.fromEntries((layout.elements || []).filter(x => x.id).map(x => [x.id, x]));
      const [absX, absY] = _uilRespRect(el, dw, dh, dw, dh, byId);
      const nextPid = String(inp.value || "");
      let parX = 0, parY = 0;
      if (nextPid && byId[nextPid]) {
        [parX, parY] = _uilRespRect(byId[nextPid], dw, dh, dw, dh, byId);
      }
      el.parent_id = nextPid;
      el.x = Math.round(absX - parX);
      el.y = Math.round(absY - parY);
      renderUiLayoutBuilder();
      return;
    }
    el[prop] = kind === "num" ? Number(inp.value) : inp.value;
    if (prop === "name" || prop === "z_index") renderUiLayoutBuilder();
    else drawUiLayoutCanvas();
  };
});

document.getElementById("uilElTabs")?.addEventListener("focus", () => { _uilLastInspHistKey = ""; });
document.getElementById("uilElTabs")?.addEventListener("input", (e) => {
  const layout = getSelectedUiLayout();
  const el = layout && (layout.elements || []).find(x => x.id === state.uilSelectedElId);
  if (!el) return;
  const histKey = `${layout.id}:${el.id}:tabs`;
  if (histKey !== _uilLastInspHistKey) {
    _pushUilHistory(layout);
    _uilLastInspHistKey = histKey;
  }
  el.tabs = String(e.target.value || "").split(",").map(s => s.trim()).filter(Boolean);
  drawUiLayoutCanvas();
});

function _applyUilSnap(snap, pushTo) {
  const layout = getSelectedUiLayout();
  if (!layout || !snap || snap.layoutId !== layout.id) return;
  pushTo.push({
    layoutId: layout.id,
    elements: JSON.parse(JSON.stringify(layout.elements || [])),
    selectedId: state.uilSelectedElId || "",
  });
  layout.elements = JSON.parse(JSON.stringify(snap.elements));
  state.uilSelectedElId = snap.selectedId || "";
  renderUiLayoutBuilder();
}
document.getElementById("uilUndoBtn")?.addEventListener("click", () => {
  const snap = _uilUndoStack.pop();
  if (snap) _applyUilSnap(snap, _uilRedoStack);
});
document.getElementById("uilRedoBtn")?.addEventListener("click", () => {
  const snap = _uilRedoStack.pop();
  if (snap) _applyUilSnap(snap, _uilUndoStack);
});

document.getElementById("uilBringFrontBtn").onclick = () => {
  const layout = getSelectedUiLayout();
  const el = layout && (layout.elements || []).find(x => x.id === state.uilSelectedElId);
  if (!el) return;
  _pushUilHistory(layout);
  const maxZ = Math.max(0, ...(layout.elements || []).map(x => Number(x.z_index || 0)));
  el.z_index = maxZ + 1;
  renderUiLayoutBuilder();
};
document.getElementById("uilSendBackBtn").onclick = () => {
  const layout = getSelectedUiLayout();
  const el = layout && (layout.elements || []).find(x => x.id === state.uilSelectedElId);
  if (!el) return;
  _pushUilHistory(layout);
  const minZ = Math.min(1, ...(layout.elements || []).map(x => Number(x.z_index || 0)));
  el.z_index = Math.max(0, minZ - 1);
  renderUiLayoutBuilder();
};
document.getElementById("uilDupElBtn").onclick = () => {
  const layout = getSelectedUiLayout();
  const el = layout && (layout.elements || []).find(x => x.id === state.uilSelectedElId);
  if (!el) return;
  _pushUilHistory(layout);
  const copy = JSON.parse(JSON.stringify(el));
  copy.id = `${el.type}_${Date.now().toString(36).slice(-4)}`;
  copy.name = `${el.name} Copy`;
  copy.x = Number(el.x || 0) + 16;
  copy.y = Number(el.y || 0) + 16;
  copy.z_index = Number(el.z_index || 1) + 1;
  layout.elements.push(copy);
  state.uilSelectedElId = copy.id;
  renderUiLayoutBuilder();
};
document.getElementById("uilDelElBtn").onclick = () => {
  const layout = getSelectedUiLayout();
  if (!layout || !state.uilSelectedElId) return;
  _pushUilHistory(layout);
  layout.elements = (layout.elements || []).filter(x => x.id !== state.uilSelectedElId);
  state.uilSelectedElId = "";
  renderUiLayoutBuilder();
};

// Interactive 8-way handle resize, inverse-anchor projection drag, smart guides & keyboard hotkeys on #uilCanvas
(() => {
  const cv = document.getElementById("uilCanvas");
  if (!cv) return;
  const toVp = (ev) => {
    const rect = cv.getBoundingClientRect();
    const { s, ox, oy } = _uilCanvasTransform();
    const cx = (ev.clientX - rect.left) * (cv.width / Math.max(1, rect.width));
    const cy = (ev.clientY - rect.top) * (cv.height / Math.max(1, rect.height));
    return { vx: (cx - ox) / s, vy: (cy - oy) / s, s };
  };
  const _hitHandle = (rx, ry, rw, rh, vx, vy, tol) => {
    const pts = [
      ["nw", rx, ry], ["n", rx + rw * 0.5, ry], ["ne", rx + rw, ry],
      ["e", rx + rw, ry + rh * 0.5], ["se", rx + rw, ry + rh],
      ["s", rx + rw * 0.5, ry + rh], ["sw", rx, ry + rh], ["w", rx, ry + rh * 0.5],
    ];
    for (const [tag, hx, hy] of pts) {
      if (Math.abs(vx - hx) <= tol && Math.abs(vy - hy) <= tol) return tag;
    }
    return "";
  };
  cv.addEventListener("pointerdown", (ev) => {
    const layout = getSelectedUiLayout();
    if (!layout) return;
    const { vx, vy, s } = toVp(ev);
    const dw = layout.canvas_width || 1280, dh = layout.canvas_height || 720;
    const vw = state.uilViewW || dw, vh = state.uilViewH || dh;
    const elems = [...(layout.elements || [])].filter(x => x.visible !== false).sort((a, b) => Number(b.z_index || 0) - Number(a.z_index || 0));
    const byId = Object.fromEntries((layout.elements || []).filter(e => e.id).map(e => [e.id, e]));
    const sel = elems.find(e => e.id === state.uilSelectedElId);
    if (sel) {
      const [rx, ry, rw, rh] = _uilRespRect(sel, dw, dh, vw, vh, byId);
      const handle = _hitHandle(rx, ry, rw, rh, vx, vy, 12 / s);
      if (handle) {
        _pushUilHistory(layout);
        state.uilDrag = {
          mode: "resize",
          handle,
          id: sel.id,
          startVx: vx,
          startVy: vy,
          origX: Number(sel.x || 0),
          origY: Number(sel.y || 0),
          origW: Number(sel.width || 64),
          origH: Number(sel.height || 32),
        };
        cv.setPointerCapture(ev.pointerId);
        return;
      }
    }
    const hit = elems.find(el => {
      const [rx, ry, rw, rh] = _uilRespRect(el, dw, dh, vw, vh, byId);
      return vx >= rx && vx <= rx + rw && vy >= ry && vy <= ry + rh;
    });
    if (hit) {
      state.uilSelectedElId = hit.id;
      _pushUilHistory(layout);
      state.uilDrag = {
        mode: "move",
        id: hit.id,
        startVx: vx,
        startVy: vy,
        origX: Number(hit.x || 0),
        origY: Number(hit.y || 0),
        origW: Number(hit.width || 64),
        origH: Number(hit.height || 32),
      };
      cv.setPointerCapture(ev.pointerId);
      renderUiLayoutBuilder();
    }
  });
  cv.addEventListener("pointermove", (ev) => {
    const { vx, vy } = toVp(ev);
    const info = document.getElementById("uilCursorInfo");
    if (info) info.textContent = `vp (${Math.round(vx)}, ${Math.round(vy)})`;
    const drag = state.uilDrag;
    if (!drag) return;
    const layout = getSelectedUiLayout();
    const el = layout && (layout.elements || []).find(x => x.id === drag.id);
    if (!el) return;
    const dw = layout.canvas_width || 1280, dh = layout.canvas_height || 720;
    const vw = state.uilViewW || dw, vh = state.uilViewH || dh;
    const snap = document.getElementById("uilSnapChk").checked;
    const g = Math.max(4, Number(document.getElementById("uilGridSizeSel").value || 16));
    const snapFn = (v) => snap ? Math.round(v / g) * g : Math.round(v);
    const dvx = vx - drag.startVx;
    const dvy = vy - drag.startVy;
    state._uilSnapLines = [];

    if (drag.mode === "move") {
      let nx = snapFn(drag.origX + dvx);
      let ny = snapFn(drag.origY + dvy);
      // Smart magnetic guides against viewport center & visible sibling edges/centers (+/- 5px) using true rendered _uilRespRect
      const byId = Object.fromEntries((layout.elements || []).filter(x => x.id).map(x => [x.id, x]));
      const probeEl = { ...el, x: nx, y: ny };
      const [curRx, curRy, curRw, curRh] = _uilRespRect(probeEl, dw, dh, vw, vh, byId);
      const xGuides = [vw * 0.5];
      const yGuides = [vh * 0.5];
      for (const sib of (layout.elements || [])) {
        if (!sib || sib.visible === false || sib.id === el.id || sib.id === el.parent_id) continue;
        const [srx, sry, srw, srh] = _uilRespRect(sib, dw, dh, vw, vh, byId);
        xGuides.push(srx, srx + srw * 0.5, srx + srw);
        yGuides.push(sry, sry + srh * 0.5, sry + srh);
      }
      const curXAnchors = [curRx, curRx + curRw * 0.5, curRx + curRw];
      let bestDx = null;
      let bestXLine = null;
      let bestXDist = 5.01;
      for (const cxVal of curXAnchors) {
        for (const gxVal of xGuides) {
          const dist = Math.abs(gxVal - cxVal);
          if (dist < bestXDist) {
            bestXDist = dist;
            bestDx = gxVal - cxVal;
            bestXLine = gxVal;
          }
        }
      }
      if (bestDx !== null) {
        nx = Math.round(nx + bestDx);
        state._uilSnapLines.push({ axis: "x", pos: bestXLine });
      }
      const curYAnchors = [curRy, curRy + curRh * 0.5, curRy + curRh];
      let bestDy = null;
      let bestYLine = null;
      let bestYDist = 5.01;
      for (const cyVal of curYAnchors) {
        for (const gyVal of yGuides) {
          const dist = Math.abs(gyVal - cyVal);
          if (dist < bestYDist) {
            bestYDist = dist;
            bestDy = gyVal - cyVal;
            bestYLine = gyVal;
          }
        }
      }
      if (bestDy !== null) {
        ny = Math.round(ny + bestDy);
        state._uilSnapLines.push({ axis: "y", pos: bestYLine });
      }
      el.x = nx;
      el.y = ny;
    } else {
      const htag = drag.handle || "se";
      let nx = drag.origX, ny = drag.origY, nw = drag.origW, nh = drag.origH;
      if (htag.includes("e")) nw = Math.max(16, snapFn(drag.origW + dvx));
      if (htag.includes("s")) nh = Math.max(8, snapFn(drag.origH + dvy));
      if (htag.includes("w")) {
        const right = drag.origX + drag.origW;
        nx = snapFn(drag.origX + dvx);
        nw = Math.max(16, right - nx);
        nx = right - nw;
      }
      if (htag.includes("n")) {
        const bot = drag.origY + drag.origH;
        ny = snapFn(drag.origY + dvy);
        nh = Math.max(8, bot - ny);
        ny = bot - nh;
      }
      el.x = nx; el.y = ny; el.width = nw; el.height = nh;
    }
    if (!state._uilDragRaf) {
      state._uilDragRaf = requestAnimationFrame(() => {
        state._uilDragRaf = null;
        renderUiLayoutInspector();
        drawUiLayoutCanvas();
      });
    }
  });
  const endDrag = () => { state.uilDrag = null; state._uilSnapLines = []; drawUiLayoutCanvas(); };
  cv.addEventListener("pointerup", endDrag);
  cv.addEventListener("pointercancel", endDrag);

  window.addEventListener("keydown", (ev) => {
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (["input", "textarea", "select"].includes(tag)) return;
    if (state.activeView === "scenes") {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        if (ev.shiftKey) document.getElementById("scRedoBtn")?.click();
        else document.getElementById("scUndoBtn")?.click();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
        ev.preventDefault();
        document.getElementById("scRedoBtn")?.click();
      }
      return;
    }
    if (state.activeView === "create" && state.createMode === "studio" && state.activeCategory === "ui_kits" && state.uikSubMode === "builder") {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        if (ev.shiftKey) document.getElementById("uilRedoBtn")?.click();
        else document.getElementById("uilUndoBtn")?.click();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
        ev.preventDefault();
        document.getElementById("uilRedoBtn")?.click();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "d") {
        ev.preventDefault();
        document.getElementById("uilDupElBtn")?.click();
      } else if (ev.key === "Delete" || ev.key === "Backspace") {
        ev.preventDefault();
        document.getElementById("uilDelElBtn")?.click();
      } else if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(ev.key)) {
        const layout = getSelectedUiLayout();
        const el = layout && (layout.elements || []).find(x => x.id === state.uilSelectedElId);
        if (!el) return;
        ev.preventDefault();
        _pushUilHistory(layout);
        const step = ev.shiftKey ? 10 : 1;
        if (ev.key === "ArrowLeft") el.x = Number(el.x || 0) - step;
        if (ev.key === "ArrowRight") el.x = Number(el.x || 0) + step;
        if (ev.key === "ArrowUp") el.y = Number(el.y || 0) - step;
        if (ev.key === "ArrowDown") el.y = Number(el.y || 0) + step;
        renderUiLayoutInspector();
        drawUiLayoutCanvas();
      }
    }
  });
})();

async function saveActiveUiLayout(quiet = false) {
  const layout = getSelectedUiLayout();
  if (!layout) return null;
  const nextName = (document.getElementById("uilNameInput")?.value || "").trim() || layout.name;
  const kitSelEl = document.getElementById("uilKitSel");
  const nextKitId = kitSelEl ? (kitSelEl.value || "") : (layout.ui_kit_id || "");
  const r = await fetch(`/api/ui_layouts/${encodeURIComponent(layout.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: nextName,
      uiKitId: nextKitId,
      elements: layout.elements,
      gridSize: Number(document.getElementById("uilGridSizeSel").value || 16),
      snapToGrid: document.getElementById("uilSnapChk").checked,
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return null; }
  const d = await r.json();
  _uilDraftDirty = false;
  state.uiLayouts = state.uiLayouts.map(l => l.id === d.ui_layout.id ? d.ui_layout : l);
  renderUiLayoutSelectors();
  renderUiLayoutBuilder();
  if (!quiet) showToast(`Saved ${d.ui_layout.name} · QA ${d.ui_layout.qa?.score ?? 100}/100`, "ok");
  return d.ui_layout;
}

document.getElementById("uilSaveBtn").onclick = () => saveActiveUiLayout(false);
document.getElementById("uilExportBtn").onclick = async () => {
  const saved = await saveActiveUiLayout(true);
  if (!saved) { showToast("Create or select a layout first", "err"); return; }
  const engine = document.getElementById("uilExportEngine").value || "godot4";
  const r = await fetch(`/api/ui_layouts/${encodeURIComponent(saved.id)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ targetEngine: engine }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  document.getElementById("uilExportResult").innerHTML =
    `Exported (${esc(engine)}, ${esc(res.files_count)} files) → <code>${esc(res.pack_dir)}</code> · <a href="${esc(res.download_url)}" target="_blank" rel="noopener noreferrer" style="color:var(--accent)">Download ZIP</a>`;
  if (typeof openKitExportBanner === "function") {
    openKitExportBanner(`Exported ${saved.name} (${engine}: ${res.files_count} files) → ${res.pack_dir}`, res);
  }
  showToast(`Exported ${saved.name} (${engine})`, "ok");
};
document.getElementById("uilDeleteBtn").onclick = async () => {
  const layout = getSelectedUiLayout();
  if (!layout) return;
  if (!confirmDestructive(`Delete UI layout "${layout.name || layout.id}"?`)) return;
  const r = await fetch(`/api/ui_layouts/${encodeURIComponent(layout.id)}`, { method: "DELETE" });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  _uilDraftDirty = false;
  state.uiLayouts = state.uiLayouts.filter(l => l.id !== layout.id);
  state.selectedUiLayoutId = state.uiLayouts.length ? state.uiLayouts[0].id : "";
  renderUiLayoutSelectors();
  renderUiLayoutBuilder();
  showToast(`Deleted layout ${layout.name}`, "ok");
};

// Slice 36-39 Directional Character Clone, Batch Multi-Char, and Workbench Handoff
document.getElementById("dirOpenCloneBtn")?.addEventListener("click", () => {
  const kit = getSelectedDirKit();
  if (!kit) { showToast("Select a directional character kit first", "err"); return; }
  const nameInp = document.getElementById("dcCloneName");
  if (nameInp) nameInp.value = `${kit.name || kit.id} Variant`;
  if (typeof openStudioModal === "function") openStudioModal("dirCloneModal");
});

document.getElementById("dcSubmitBtn")?.addEventListener("click", async () => {
  const kit = getSelectedDirKit();
  if (!kit) { showToast("Select a directional character kit first", "err"); return; }
  const proj = getActiveProject();
  const btn = document.getElementById("dcSubmitBtn");
  btn.disabled = true;
  try {
    const r = await fetch(`/api/directional_characters/${encodeURIComponent(kit.id)}/clone`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: (document.getElementById("dcCloneName")?.value || "").trim() || `${kit.name || kit.id} Variant`,
        hueShiftDeg: Number(document.getElementById("dcHueShift")?.value ?? 45),
        saturationScale: Number(document.getElementById("dcSatScale")?.value ?? 1.0),
        lightnessDelta: Number(document.getElementById("dcLightDelta")?.value ?? 0.0),
        preserveDarkOutlines: document.getElementById("dcPreserveOutlines")?.checked ?? true,
        projectId: proj ? proj.id : "",
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    const cloned = d.directional_kit;
    if (cloned) {
      state.directionalKits = [cloned, ...state.directionalKits.filter(k => k.id !== cloned.id)];
      state.selectedDirKitId = cloned.id;
      renderDirCharSelector();
      renderDirCharEditor();
    }
    if (typeof closeStudioModal === "function") closeStudioModal("dirCloneModal");
    showToast(`Cloned palette variant ${(cloned && cloned.name) || kit.name}`, "ok");
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("dirOpenBatchBtn")?.addEventListener("click", () => {
  const list = document.getElementById("dbCharsList");
  const stills = state.assets.filter(a => a.kind === "still" && a.status === "ready");
  if (list) {
    list.innerHTML = stills.length
      ? stills.slice(0, 20).map((a, idx) => {
          const jid = a.job_id || state.selectedJobId || "";
          return `<label style="display:flex;align-items:center;gap:8px;padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--panel-2);font-size:12px;cursor:pointer">
            <input type="checkbox" class="db-char-cb" data-jid="${esc(jid)}" data-file="${esc(a.file)}" data-name="${esc(a.name)}" ${idx < 4 ? "checked" : ""}>
            <img src="${esc(a.preview_url)}" alt="" style="width:28px;height:28px;object-fit:contain;border-radius:4px;background:var(--bg)">
            <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(a.name)}</span>
            <span style="color:var(--dim);font-size:11px">${esc(jid.slice(0, 14))}</span>
          </label>`;
        }).join("")
      : `<span class="field-hint">Generate or load hero sprites in your project first to queue a batch.</span>`;
  }
  if (typeof openStudioModal === "function") openStudioModal("dirBatchModal");
});

document.getElementById("dbSubmitBtn")?.addEventListener("click", async () => {
  const checked = [...document.querySelectorAll(".db-char-cb:checked")];
  if (!checked.length) { showToast("Select at least one hero sprite", "err"); return; }
  const characters = checked.slice(0, 12).map(el => ({
    name: el.dataset.name || "hero",
    sourceJobId: el.dataset.jid || state.selectedJobId || "",
    sourceFile: el.dataset.file || "",
  })).filter(c => c.sourceJobId && c.sourceFile);
  if (!characters.length) { showToast("Selected sprites are missing source job metadata", "err"); return; }
  const proj = getActiveProject();
  const btn = document.getElementById("dbSubmitBtn");
  btn.disabled = true;
  try {
    const checkedActs = [...document.querySelectorAll(".dir-action-cb:checked")].map(c => c.value).filter(Boolean);
    const actions = checkedActs.length ? checkedActs : ["idle", "walk"];
    const r = await fetch("/api/directional_characters/batch_generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        characters,
        projectId: proj ? proj.id : "",
        directionMode: document.getElementById("dbDirMode")?.value || "4dir",
        actions,
        animMode: document.getElementById("dbAnimMode")?.value || "gpu_wan",
        tier: document.getElementById("dirCharTierSel")?.value || "fast8",
        heroFacing: document.getElementById("dirHeroFacingSel")?.value || "se",
        autoMirror: document.getElementById("dirAutoMirrorChk")?.checked ?? true,
        reuseHeroForDir: document.getElementById("dirReuseHeroChk")?.checked ?? true,
        cellSize: Number(document.getElementById("dbCellSize")?.value || 256),
        pixelCrisp: document.getElementById("dbPixelCrisp")?.checked ?? true,
        seed: Number(document.getElementById("dirCharSeed")?.value || 21101),
      }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const d = await r.json();
    const created = d.directional_kits || [];
    if (created.length) {
      const ids = new Set(created.map(k => k.id));
      state.directionalKits = [...created, ...state.directionalKits.filter(k => !ids.has(k.id))];
      state.selectedDirKitId = created[0].id;
      renderDirCharSelector();
      renderDirCharEditor();
    }
    if (typeof closeStudioModal === "function") closeStudioModal("dirBatchModal");
    showToast(`Queued ${d.count || created.length} directional character(s)${d.coalesced_stage_ab ? " (coalesced Stage A -> B)" : ""}`, "ok");
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("dirRefineWbBtn")?.addEventListener("click", () => {
  const kit = getSelectedDirKit();
  if (!kit) { showToast("Select a directional character kit first", "err"); return; }
  const clip = typeof _getActiveDirClip === "function" ? _getActiveDirClip(kit) : null;
  if (typeof openWorkbenchTarget === "function") {
    openWorkbenchTarget({
      target_type: clip ? "directional_clip" : "directional_direction",
      source_id: kit.id,
      item_id: clip ? clip.clip_name : (state.dirActiveFacing || "s"),
    });
  }
});

// --- Slice 61: Self-Contained Audio Lab (SFX + Audio QA + Godot 4 Pack Export) ---
function getSelectedAudioKit() {
  if (!state.audioKits || !state.audioKits.length) return null;
  const hit = state.audioKits.find(k => k.id === state.selectedAudioKitId);
  if (hit) return hit;
  const proj = typeof getActiveProject === "function" ? getActiveProject() : null;
  if (proj) {
    const byProj = state.audioKits.find(k => k.project_id === proj.id);
    if (byProj) return byProj;
  }
  return state.audioKits[0];
}

async function refreshAudioServiceStatus() {
  const badge = document.getElementById("audioServiceStatusBadge");
  if (!badge) return;
  try {
    const r = await fetch("/api/audio/status");
    if (!r.ok) return;
    const d = await r.json();
    for (const id of ["audioVoEngineSel", "avEngineSel"]) {
      const liteVoice = document.querySelector(`#${id} option[value="qwen3_tts_lite"]`);
      if (liteVoice) liteVoice.disabled = !d.engines?.qwen3_tts_lite?.installed;
    }
    const voices = d.engines?.qwen3_tts_lite;
    for (const [ids, items] of [
      [["audioVoLiteSpeaker", "avLiteSpeaker"], voices?.speakers],
      [["audioVoLiteLanguage", "avLiteLanguage"], voices?.languages],
    ]) {
      if (!Array.isArray(items) || !items.length) continue;
      for (const id of ids) {
        const select = document.getElementById(id);
        if (!select) continue;
        const previous = select.value;
        select.replaceChildren(...items.map(value => new Option(value, value)));
        if (items.includes(previous)) select.value = previous;
      }
    }
    const liteMusic = document.querySelector('#audioMusicEngineSel option[value="ace_step_lite"]');
    if (liteMusic) liteMusic.disabled = !d.engines?.ace_step_lite?.installed;
    updateLiteVoiceControls();
    if (d.reachable) {
      badge.textContent = `Audio Engine: Online (${d.loaded_model || "idle"})`;
      badge.className = "pill teal";
    } else {
      badge.textContent = "Audio Container: Offline (Procedural Fallback Ready)";
      badge.className = "pill";
    }
  } catch (_) {
    badge.textContent = "Audio Container: Offline (Procedural Fallback Ready)";
    badge.className = "pill";
  }
}

function renderAudioKitSelector() {
  const sel = document.getElementById("audioKitSelect");
  if (!sel) return;
  if (!state.audioKits || !state.audioKits.length) {
    sel.innerHTML = `<option value="">No audio kits generated yet</option>`;
    return;
  }
  const active = getSelectedAudioKit();
  if (active) state.selectedAudioKitId = active.id;
  sel.innerHTML = state.audioKits.map(k =>
    `<option value="${esc(k.id)}">${esc(k.name)} (${esc(k.category || "sfx")} · ${esc(k.engine || "")} · ${(k.takes || []).length} takes · ${esc(k.status)})</option>`
  ).join("");
  if (state.selectedAudioKitId) sel.value = state.selectedAudioKitId;
}

function setAudioSubMode(mode) {
  state.audioSubMode = mode || "sfx";
  const m = state.audioSubMode;
  document.getElementById("audioSubSfxBtn")?.classList.toggle("active", m === "sfx");
  document.getElementById("audioSubVoBtn")?.classList.toggle("active", m === "vo");
  document.getElementById("audioSubMusicBtn")?.classList.toggle("active", m === "music");
  const sfxP = document.getElementById("audioSfxPanel");
  const voP = document.getElementById("audioVoPanel");
  const musP = document.getElementById("audioMusicPanel");
  if (sfxP) sfxP.style.display = m === "sfx" ? "" : "none";
  if (voP) voP.style.display = m === "vo" ? "" : "none";
  if (musP) musP.style.display = m === "music" ? "" : "none";
}

function renderVoiceIdentitySelector() {
  const sel = document.getElementById("audioVoiceSel");
  if (!sel) return;
  const voices = state.voiceIdentities || [];
  const prev = sel.value;
  sel.innerHTML = `<option value="">Ad-hoc Voice (no saved identity)</option>` + voices.map(v =>
    `<option value="${esc(v.id)}">${esc(v.name)} (${esc(v.engine)} · ${v.reference_wav_rel ? "Anchor Locked" : "Prompt Design"})</option>`
  ).join("");
  if (prev && voices.some(v => v.id === prev)) sel.value = prev;
}

function renderAudioKitEditor() {
  const grid = document.getElementById("audioTakesGrid");
  const titleEl = document.getElementById("audioEditorTitle");
  if (!grid || !titleEl) return;
  const kit = getSelectedAudioKit();
  if (!kit) {
    titleEl.textContent = "Audio Lab & Takes";
    document.getElementById("audioEditorMeta").textContent = "Generate a sound effect, voice line, or music loop above to audition takes and export Godot 4 audio packs.";
    grid.innerHTML = `<div class="field-hint">No Audio Kit selected.</div>`;
    return;
  }
  titleEl.textContent = kit.name || kit.id;
  document.getElementById("audioEditorEngineBadge").textContent = `${kit.category || "sfx"} · ${kit.engine || "sfx"}`;
  const licEl = document.getElementById("audioEditorLicenseBadge");
  licEl.textContent = kit.license_tier ? "Engine terms · " + kit.license_tier : "Engine terms pending";
  licEl.className = kit.license_tier === "non_commercial_research" ? "pill err" : "pill";
  document.getElementById("audioEditorStatusBadge").textContent = kit.status || "ready";
  document.getElementById("audioEditorMeta").textContent = `${kit.license_note || ""} · ${kit.prompt || ""}`;

  const takes = kit.takes || [];
  if (!takes.length) {
    grid.innerHTML = `<div class="field-hint">${kit.status === "failed" ? `Failed: ${esc(kit.error || "Unknown error")}` : "Queued / generating takes..."}</div>`;
    return;
  }
  const ver = encodeURIComponent(kit.updated_at || "0");
  const activeVoiceId = document.getElementById("audioVoiceSel")?.value || "";
  grid.innerHTML = takes.map(t => {
    const qa = t.qa || {};
    const rev = t.review_state || "pending";
    const revCls = rev === "approved" ? "teal" : (rev === "rejected" ? "err" : "");
    const qaCls = qa.ok ? "teal" : "err";
    const playUrl = t.play_url ? `${t.play_url}?v=${ver}` : "";
    const targetVoice = t.voice_id || kit.voice_id || activeVoiceId;
    const lockBtn = (kit.category === "vo" && targetVoice)
      ? `<button type="button" class="btn btn-sm audio-lock-anchor-btn" data-kit="${esc(kit.id)}" data-take="${esc(t.take_id)}" data-voice="${esc(targetVoice)}">Lock Voice Anchor</button>`
      : "";
    const extraMeta = kit.category === "music"
      ? `${esc(t.bpm || kit.bpm || 120)} BPM · ${esc(t.musical_key || kit.musical_key || "")}${t.loop ? ` · Seam Δ ${(qa.metrics || {}).loop_seam_delta ?? "—"}` : ""}`
      : (kit.category === "vo"
        ? `Emotion: ${esc(t.emotion || kit.emotion || "neutral")}`
        : `Onset ${esc(t.trimmed_start_ms)}ms`);
    return `
      <div class="card" style="padding:10px">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px">
          <strong style="font-size:13px">${esc(t.name || t.cue_id)} · Take ${esc(t.variant)}</strong>
          <div style="display:flex;gap:4px">
            <span class="pill ${qaCls}">QA ${esc(qa.score ?? "—")}/100</span>
            <span class="pill ${revCls}">${esc(rev)}</span>
          </div>
        </div>
        <div class="field-hint" style="margin-bottom:8px">${esc(t.duration_s)}s · ${esc(t.lufs_est)} LUFS · Peak ${esc(t.peak_dbtp)} dBTP · ${extraMeta}</div>
        ${playUrl ? `<audio controls preload="none" src="${esc(playUrl)}" style="width:100%;height:34px;margin-bottom:8px"></audio>` : ""}
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button type="button" class="btn btn-teal btn-sm audio-rev-btn" data-kit="${esc(kit.id)}" data-take="${esc(t.take_id)}" data-state="approved">Approve</button>
          <button type="button" class="btn btn-danger btn-sm audio-rev-btn" data-kit="${esc(kit.id)}" data-take="${esc(t.take_id)}" data-state="rejected">Reject</button>
          ${lockBtn}
        </div>
      </div>
    `;
  }).join("");
}

document.getElementById("audioKitSelect")?.addEventListener("change", (e) => {
  state.selectedAudioKitId = e.target.value;
  renderAudioKitEditor();
});

document.getElementById("audioBatchExampleBtn")?.addEventListener("click", () => {
  document.getElementById("audioKitNameInput").value = "Action RPG Starter SFX";
  document.getElementById("audioPromptInput").value = [
    "sword_slash: Sharp steel sword swing slicing air cleanly",
    "shield_block: Heavy iron shield impact clang with brief resonance",
    "coin_pickup: Crisp bright arcade gold coin chime",
  ].join("\n");
});

document.getElementById("audioGenerateBtn")?.addEventListener("click", async () => {
  const name = document.getElementById("audioKitNameInput")?.value.trim() || "Game SFX Kit";
  const rawPrompt = document.getElementById("audioPromptInput")?.value.trim() || "";
  if (!rawPrompt) { showToast("Enter an SFX prompt first", "err"); return; }
  const proj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const engine = document.getElementById("audioEngineSel")?.value || "stable_audio_open_small";
  const durationS = Number(document.getElementById("audioDurationInput")?.value || 1.8);
  const variants = Number(document.getElementById("audioVariantsSel")?.value || 3);
  const dspPreset = document.getElementById("audioDspPresetSel")?.value || "none";
  const seed = Number(document.getElementById("audioSeedInput")?.value || 4201);
  const loop = !!document.getElementById("audioLoopChk")?.checked;
  const generateGpu = !!document.getElementById("audioUseGpuChk")?.checked;

  const lines = rawPrompt.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  const isBatch = lines.length > 1 || (lines.length === 1 && /^[A-Za-z0-9_-]{2,32}:\s+/.test(lines[0]));
  let url = "/api/audio_kits/generate_sfx";
  let payload = {
    name,
    prompt: rawPrompt,
    engine,
    durationS,
    variants,
    dspPreset,
    loop,
    seed,
    generateGpu,
    projectId: proj ? proj.id : "",
  };
  if (isBatch) {
    url = "/api/audio_kits/generate_sfx_batch";
    payload = {
      name,
      engine,
      variants,
      generateGpu,
      projectId: proj ? proj.id : "",
      cues: lines.map((ln, idx) => {
        const m = ln.match(/^([A-Za-z0-9_-]{1,40}):\s*(.+)$/);
        return m
          ? { name: m[1].trim(), prompt: m[2].trim(), durationS, dspPreset, loop }
          : { name: `cue_${idx + 1}`, prompt: ln, durationS, dspPreset, loop };
      }),
    };
  }
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedAudioKitId = res.audio_kit.id;
  state.audioKits = [res.audio_kit, ...(state.audioKits || []).filter(k => k.id !== res.audio_kit.id)];
  renderAudioKitSelector();
  renderAudioKitEditor();
  showToast(`Queued Audio Kit ${res.audio_kit.name} (${res.job_id})`, "ok");
});

document.getElementById("audioTakesGrid")?.addEventListener("click", async (e) => {
  const lockBtn = e.target.closest(".audio-lock-anchor-btn");
  if (lockBtn) {
    const r = await fetch(`/api/voice_identities/${encodeURIComponent(lockBtn.dataset.voice)}/lock_take`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kitId: lockBtn.dataset.kit, takeId: lockBtn.dataset.take }),
    });
    if (!r.ok) { showToast(await r.text(), "err"); return; }
    const res = await r.json();
    state.voiceIdentities = [res.voice_identity, ...(state.voiceIdentities || []).filter(v => v.id !== res.voice_identity.id)];
    renderVoiceIdentitySelector();
    showToast(`Locked voice reference anchor for ${res.voice_identity.name}`, "ok");
    return;
  }
  const btn = e.target.closest(".audio-rev-btn");
  if (!btn) return;
  const r = await fetch(`/api/audio_kits/${encodeURIComponent(btn.dataset.kit)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ takeId: btn.dataset.take, reviewState: btn.dataset.state }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.audioKits = (state.audioKits || []).map(k => k.id === res.audio_kit.id ? res.audio_kit : k);
  renderAudioKitEditor();
});

document.getElementById("audioSubSfxBtn")?.addEventListener("click", () => setAudioSubMode("sfx"));
document.getElementById("audioSubVoBtn")?.addEventListener("click", () => setAudioSubMode("vo"));
document.getElementById("audioSubMusicBtn")?.addEventListener("click", () => setAudioSubMode("music"));

document.getElementById("audioToggleNewVoiceBtn")?.addEventListener("click", () => {
  const box = document.getElementById("audioNewVoiceBox");
  if (box) box.style.display = box.style.display === "none" ? "" : "none";
});

document.getElementById("avSaveBtn")?.addEventListener("click", async () => {
  const name = document.getElementById("avNameInput")?.value.trim() || "";
  if (!name) { showToast("Enter a voice identity name", "err"); return; }
  const engine = document.getElementById("avEngineSel")?.value || "qwen3_tts_voicedesign";
  const lite = engine === "qwen3_tts_lite";
  const proj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const r = await fetch("/api/voice_identities", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      characterId: document.getElementById("avCharSel")?.value || "",
      engine,
      voiceDescription: lite ? "" : (document.getElementById("avDescInput")?.value.trim() || ""),
      defaultEmotion: lite ? "neutral" : (document.getElementById("avDefEmotionSel")?.value || "neutral"),
      speakerPreset: lite ? (document.getElementById("avLiteSpeaker")?.value || "Ryan") : undefined,
      language: lite ? (document.getElementById("avLiteLanguage")?.value || "English") : undefined,
      defaultDspPreset: document.getElementById("avDefDspSel")?.value || "none",
      projectId: proj ? proj.id : "",
    }),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.voiceIdentities = [res.voice_identity, ...(state.voiceIdentities || []).filter(v => v.id !== res.voice_identity.id)];
  renderVoiceIdentitySelector();
  const sel = document.getElementById("audioVoiceSel");
  if (sel) sel.value = res.voice_identity.id;
  _hydrateVoFormFromVoiceId(res.voice_identity.id);
  document.getElementById("audioNewVoiceBox").style.display = "none";
  showToast(`Saved voice identity ${res.voice_identity.name}`, "ok");
});

function _hydrateVoFormFromVoiceId(vid) {
  if (!vid) return;
  const v = (state.voiceIdentities || []).find(x => x.id === vid);
  if (!v) return;
  const setVal = (id, val) => {
    const el = document.getElementById(id);
    if (!el || val === undefined || val === null) return;
    if (el.tagName === "SELECT") {
      if (Array.from(el.options).some(o => o.value === String(val))) el.value = String(val);
    } else {
      el.value = String(val);
    }
  };
  setVal("audioVoEngineSel", v.engine);
  setVal("audioVoLiteSpeaker", v.speaker_preset);
  setVal("audioVoLiteLanguage", v.language);
  setVal("audioVoEmotionSel", v.default_emotion);
  setVal("audioVoStyleInput", v.default_delivery_style || "");
  setVal("audioVoExagInput", v.default_exaggeration);
  setVal("audioVoCfgInput", v.default_cfg_weight);
  setVal("audioVoDspSel", v.default_dsp_preset);
  updateLiteVoiceControls();
}

document.getElementById("audioVoiceSel")?.addEventListener("change", (e) => {
  _hydrateVoFormFromVoiceId(e.target.value);
});

function updateLiteVoiceControls() {
  const lite = document.getElementById("audioVoEngineSel")?.value === "qwen3_tts_lite";
  for (const id of ["audioVoLiteSpeakerRow", "audioVoLiteLangRow"]) {
    const row = document.getElementById(id);
    if (row) row.hidden = !lite;
  }
  for (const id of ["audioVoEmotionSel", "audioVoStyleInput", "audioVoExagInput", "audioVoCfgInput", "audioVoUseGpuChk"]) {
    const control = document.getElementById(id);
    if (control) control.disabled = lite;
  }
  const liteIdentity = document.getElementById("avEngineSel")?.value === "qwen3_tts_lite";
  for (const id of ["avLiteSpeakerRow", "avLiteLangRow"]) {
    const row = document.getElementById(id);
    if (row) row.hidden = !liteIdentity;
  }
  for (const id of ["avDescInput", "avDefEmotionSel"]) {
    const control = document.getElementById(id);
    if (control) control.disabled = liteIdentity;
  }
}
document.getElementById("audioVoEngineSel")?.addEventListener("change", updateLiteVoiceControls);
document.getElementById("avEngineSel")?.addEventListener("change", updateLiteVoiceControls);

document.getElementById("audioVoTagBar")?.addEventListener("click", (e) => {
  const btn = e.target.closest(".audio-vo-tag-btn");
  if (!btn) return;
  const ta = document.getElementById("audioVoTextInput");
  if (!ta) return;
  const tag = btn.dataset.tag || "";
  ta.value = ta.value ? `${ta.value.trimEnd()} ${tag} ` : `${tag} `;
  ta.focus();
});

document.getElementById("audioVoGenerateBtn")?.addEventListener("click", async () => {
  const name = document.getElementById("audioVoNameInput")?.value.trim() || "Dialogue Cue";
  const rawText = document.getElementById("audioVoTextInput")?.value.trim() || "";
  if (!rawText) { showToast("Enter dialogue line(s) first", "err"); return; }
  const proj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const voiceId = document.getElementById("audioVoiceSel")?.value || "";
  const engine = document.getElementById("audioVoEngineSel")?.value || "qwen3_tts_voicedesign";
  const lite = engine === "qwen3_tts_lite";
  const emotion = lite ? "neutral" : (document.getElementById("audioVoEmotionSel")?.value || "neutral");
  const deliveryStyle = lite ? "" : (document.getElementById("audioVoStyleInput")?.value.trim() || "");
  const exaggeration = Number(document.getElementById("audioVoExagInput")?.value || 0.5);
  const cfgWeight = Number(document.getElementById("audioVoCfgInput")?.value || 0.5);
  const dspPreset = document.getElementById("audioVoDspSel")?.value || "none";
  const variants = Number(document.getElementById("audioVoVariantsSel")?.value || 3);
  const generateGpu = engine !== "qwen3_tts_lite" && !!document.getElementById("audioVoUseGpuChk")?.checked;
  const liteOptions = lite ? {
    speakerPreset: document.getElementById("audioVoLiteSpeaker")?.value || "Ryan",
    language: document.getElementById("audioVoLiteLanguage")?.value || "English",
  } : {};

  const lines = rawText.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  const isBatch = lines.length > 1 || (lines.length === 1 && /^[A-Za-z0-9_-]{2,32}:\s+/.test(lines[0]));
  const payload = isBatch
    ? {
        name,
        voiceId,
        engine,
        ...liteOptions,
        variants,
        generateGpu,
        projectId: proj ? proj.id : "",
        lines: lines.map((ln, idx) => {
          const m = ln.match(/^([A-Za-z0-9_-]{1,40}):\s*(.+)$/);
          return m
            ? { name: m[1].trim(), text: m[2].trim(), emotion, deliveryStyle, exaggeration, dspPreset }
            : { name: `line_${idx + 1}`, text: ln, emotion, deliveryStyle, exaggeration, dspPreset };
        }),
      }
    : {
        name,
        text: rawText,
        voiceId,
        engine,
        ...liteOptions,
        emotion,
        deliveryStyle,
        exaggeration,
        cfgWeight,
        dspPreset,
        variants,
        generateGpu,
        projectId: proj ? proj.id : "",
      };

  const r = await fetch("/api/audio_kits/generate_vo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedAudioKitId = res.audio_kit.id;
  state.audioKits = [res.audio_kit, ...(state.audioKits || []).filter(k => k.id !== res.audio_kit.id)];
  renderAudioKitSelector();
  renderAudioKitEditor();
  showToast(`Queued Voice Line(s) (${res.job_id})`, "ok");
});

document.getElementById("audioMusicInstChk")?.addEventListener("change", (e) => {
  const wrap = document.getElementById("audioMusicLyricsWrap");
  if (wrap) wrap.style.display = e.target.checked ? "none" : "";
});

document.getElementById("audioMusicGenerateBtn")?.addEventListener("click", async () => {
  const name = document.getElementById("audioMusicNameInput")?.value.trim() || "BGM Track";
  const prompt = document.getElementById("audioMusicPromptInput")?.value.trim() || "";
  if (!prompt) { showToast("Enter a music prompt first", "err"); return; }
  const proj = typeof getActiveProject === "function" ? getActiveProject() : null;
  const payload = {
    name,
    prompt,
    engine: document.getElementById("audioMusicEngineSel")?.value || "ace_step_1_5",
    bpm: Number(document.getElementById("audioMusicBpmInput")?.value || 120),
    musicalKey: document.getElementById("audioMusicKeyInput")?.value.trim() || "C minor",
    durationS: Number(document.getElementById("audioMusicDurInput")?.value || 16),
    variants: Number(document.getElementById("audioMusicVariantsSel")?.value || 2),
    loopCrossfadeS: Number(document.getElementById("audioMusicXfInput")?.value || 0.8),
    instrumental: !!document.getElementById("audioMusicInstChk")?.checked,
    lyrics: document.getElementById("audioMusicLyricsInput")?.value.trim() || "",
    loop: !!document.getElementById("audioMusicLoopChk")?.checked,
    generateGpu: !!document.getElementById("audioMusicUseGpuChk")?.checked,
    projectId: proj ? proj.id : "",
  };
  const r = await fetch("/api/audio_kits/generate_music", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) { showToast(await r.text(), "err"); return; }
  const res = await r.json();
  state.selectedAudioKitId = res.audio_kit.id;
  state.audioKits = [res.audio_kit, ...(state.audioKits || []).filter(k => k.id !== res.audio_kit.id)];
  renderAudioKitSelector();
  renderAudioKitEditor();
  showToast(`Queued Music Track ${res.audio_kit.name} (${res.job_id})`, "ok");
});

document.getElementById("audioExportBtn")?.addEventListener("click", async () => {
  const kit = getSelectedAudioKit();
  if (!kit) { showToast("Select an Audio Kit first", "err"); return; }
  const targetEngine = document.getElementById("audioExportEngineSel")?.value || "godot4";
  const approvedOnly = !!document.getElementById("audioExportApprovedOnly")?.checked;
  const res = await _fetchExportWithNonCommercialConfirm(
    `/api/audio_kits/${encodeURIComponent(kit.id)}/export`,
    { targetEngine, approvedOnly }
  );
  if (!res) return;
  const resEl = document.getElementById("audioExportResult");
  if (resEl) {
    resEl.innerHTML = `Exported ${esc(res.exported_count)} cue(s) (${esc(res.target_engine)}) · <a href="${esc(res.download_url)}" download>Download ${esc(res.pack_id)}.zip</a>`;
  }
  showToast(`Exported ${res.pack_id}.zip`, "ok");
});

let _scBgmAudioEl = null;
window._stopSceneBgmPreviewOnly = () => {
  if (_scBgmAudioEl) {
    try { _scBgmAudioEl.pause(); _scBgmAudioEl.currentTime = 0; } catch (_) {}
    _scBgmAudioEl = null;
  }
  const btn = document.getElementById("scBgmPlayBtn");
  if (btn) btn.textContent = "Preview BGM";
};
window._stopSceneBgmAudio = () => {
  window._stopSceneBgmPreviewOnly();
  if (typeof window._stopScPlaytestBgm === "function") window._stopScPlaytestBgm();
};
document.getElementById("scBgmPlayBtn")?.addEventListener("click", () => {
  const btn = document.getElementById("scBgmPlayBtn");
  if (_scBgmAudioEl && !_scBgmAudioEl.paused) {
    window._stopSceneBgmPreviewOnly();
    return;
  }
  if (typeof window._stopScPlaytestBgm === "function") window._stopScPlaytestBgm();
  const bgmId = document.getElementById("scBgmKitSel")?.value || "";
  const activeSc = typeof getSelectedScene === "function" ? getSelectedScene() : null;
  const kid = bgmId || ((activeSc && activeSc.audio) ? activeSc.audio.bgm_kit_id : "");
  const kit = kid ? (state.audioKits || []).find(k => k.id === kid) : null;
  const take = kit && (kit.takes || [])[0];
  if (!take || !take.play_url) {
    showToast("Select or generate a Looping Music track in Audio Lab first", "warn");
    return;
  }
  _scBgmAudioEl = new Audio(take.play_url);
  _scBgmAudioEl.loop = true;
  _scBgmAudioEl.play().catch(() => {});
  if (btn) btn.textContent = "Stop BGM";
});

