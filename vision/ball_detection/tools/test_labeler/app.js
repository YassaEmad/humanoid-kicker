(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const canvas = $("canvas");
  const stage = $("stage");
  const ctx = canvas.getContext("2d");

  const MIN_SCALE = 0.03;
  const MAX_SCALE = 10.0;

  const S = {
    images: [],
    byName: new Map(),
    saved: {},              // name -> {boxes:[{cx,cy,w,h}], done}
    current: null,
    meta: null,
    img: null,
    imgLoaded: false,
    imgW: 0,
    imgH: 0,
    boxes: [],
    done: false,
    selected: -1,
    view: { scale: 1, ox: 0, oy: 0 },
    snapshots: [],
    snapIdx: -1,
    filter: "all",
    drag: null,
    spaceDown: false,
    loadToken: 0,
    dpr: 1,
    viewW: 0,
    viewH: 0,
    itemEls: new Map(),
  };

  let saveQueue = Promise.resolve();

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const cloneBoxes = (boxes = S.boxes) => boxes.map((b) => ({ cx: b.cx, cy: b.cy, w: b.w, h: b.h }));
  const sameBoxes = (a, b) => JSON.stringify(a) === JSON.stringify(b);

  function setSaveStatus(kind, text) {
    const el = $("saveStatus");
    el.className = "save " + kind;
    el.textContent = text;
  }

  function imgBoxPx(b) {
    const x1 = (b.cx - b.w / 2) * S.imgW;
    const y1 = (b.cy - b.h / 2) * S.imgH;
    const x2 = (b.cx + b.w / 2) * S.imgW;
    const y2 = (b.cy + b.h / 2) * S.imgH;
    return { x1, y1, x2, y2 };
  }

  function boxFromImgPx(x1, y1, x2, y2) {
    let a = clamp(Math.min(x1, x2), 0, S.imgW);
    let b = clamp(Math.max(x1, x2), 0, S.imgW);
    let c = clamp(Math.min(y1, y2), 0, S.imgH);
    let d = clamp(Math.max(y1, y2), 0, S.imgH);
    if (b - a < 1.0 || d - c < 1.0) return null;
    return {
      cx: ((a + b) / 2) / S.imgW,
      cy: ((c + d) / 2) / S.imgH,
      w: (b - a) / S.imgW,
      h: (d - c) / S.imgH,
    };
  }

  function toScreen(x, y) {
    return { x: S.view.ox + x * S.view.scale, y: S.view.oy + y * S.view.scale };
  }

  function toImg(px, py) {
    return { x: (px - S.view.ox) / S.view.scale, y: (py - S.view.oy) / S.view.scale };
  }

  function screenRect(b) {
    const r = imgBoxPx(b);
    const p1 = toScreen(r.x1, r.y1);
    const p2 = toScreen(r.x2, r.y2);
    return { x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y };
  }

  function handlePoints(r) {
    const mx = (r.x1 + r.x2) / 2;
    const my = (r.y1 + r.y2) / 2;
    return {
      nw: { x: r.x1, y: r.y1 },
      n: { x: mx, y: r.y1 },
      ne: { x: r.x2, y: r.y1 },
      e: { x: r.x2, y: my },
      se: { x: r.x2, y: r.y2 },
      s: { x: mx, y: r.y2 },
      sw: { x: r.x1, y: r.y2 },
      w: { x: r.x1, y: my },
    };
  }

  function getHandleAt(px, py) {
    if (S.selected < 0 || S.selected >= S.boxes.length) return null;
    const pts = handlePoints(screenRect(S.boxes[S.selected]));
    for (const [name, p] of Object.entries(pts)) {
      if (Math.abs(px - p.x) <= 7 && Math.abs(py - p.y) <= 7) return name;
    }
    return null;
  }

  function boxAt(px, py) {
    for (let i = S.boxes.length - 1; i >= 0; i--) {
      const r = screenRect(S.boxes[i]);
      if (px >= r.x1 - 2 && px <= r.x2 + 2 && py >= r.y1 - 2 && py <= r.y2 + 2) return i;
    }
    return -1;
  }

  function fitView() {
    if (!S.imgLoaded) return;
    const pad = 0.98;
    const scale = Math.min(S.viewW / S.imgW, S.viewH / S.imgH) * pad;
    S.view.scale = scale;
    S.view.ox = (S.viewW - S.imgW * scale) / 2;
    S.view.oy = (S.viewH - S.imgH * scale) / 2;
    updateZoomLabel();
  }

  function updateZoomLabel() {
    $("zoomLabel").textContent = Math.round(S.view.scale * 100) + "%";
  }

  function render() {
    ctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0);
    ctx.clearRect(0, 0, S.viewW, S.viewH);
    ctx.fillStyle = "#0d0f12";
    ctx.fillRect(0, 0, S.viewW, S.viewH);

    if (S.imgLoaded && S.img) {
      const p = toScreen(0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(S.img, p.x, p.y, S.imgW * S.view.scale, S.imgH * S.view.scale);
    }

    // Draw boxes
    for (let i = 0; i < S.boxes.length; i++) {
      if (i === S.selected) continue;
      drawBox(i, false);
    }
    if (S.selected >= 0 && S.selected < S.boxes.length) {
      drawBox(S.selected, true);
    }

    // Preview new box while dragging
    if (S.drag && S.drag.type === "new" && S.drag.curImg) {
      const a = toScreen(S.drag.startImg.x, S.drag.startImg.y);
      const b = toScreen(S.drag.curImg.x, S.drag.curImg.y);
      ctx.save();
      ctx.strokeStyle = "#4fc3f7";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(Math.min(a.x, b.x), Math.min(a.y, b.y), Math.abs(b.x - a.x), Math.abs(b.y - a.y));
      ctx.restore();
    }
  }

  function drawBox(i, selected) {
    const r = screenRect(S.boxes[i]);
    if (!isFinite(r.x1) || !isFinite(r.y1)) return;
    ctx.save();
    ctx.lineWidth = selected ? 3 : 2.5;
    ctx.strokeStyle = selected ? "#ffd54f" : "#00e676";
    ctx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);

    // index label
    const tag = String(i + 1);
    ctx.font = "bold 13px Segoe UI, Arial, sans-serif";
    const tw = ctx.measureText(tag).width + 8;
    const ty = r.y1 - 18 >= 0 ? r.y1 - 18 : r.y1 + 2;
    ctx.fillStyle = selected ? "#ffd54f" : "#008a4d";
    ctx.fillRect(r.x1, ty, tw, 17);
    ctx.fillStyle = selected ? "#1b1b1b" : "#ffffff";
    ctx.fillText(tag, r.x1 + 4, ty + 13);

    if (selected) {
      const pts = handlePoints(r);
      ctx.fillStyle = "#ffd54f";
      ctx.strokeStyle = "#3a2d00";
      ctx.lineWidth = 1;
      for (const p of Object.values(pts)) {
        ctx.fillRect(p.x - 4, p.y - 4, 8, 8);
        ctx.strokeRect(p.x - 4, p.y - 4, 8, 8);
      }
    }
    ctx.restore();
  }

  function resizeCanvas() {
    const rect = stage.getBoundingClientRect();
    S.dpr = window.devicePixelRatio || 1;
    S.viewW = Math.max(1, rect.width);
    S.viewH = Math.max(1, rect.height);
    canvas.width = Math.round(S.viewW * S.dpr);
    canvas.height = Math.round(S.viewH * S.dpr);
    if (S.imgLoaded) fitView();
    render();
  }

  function pushSnapshot() {
    S.snapshots = S.snapshots.slice(0, S.snapIdx + 1);
    S.snapshots.push(cloneBoxes());
    if (S.snapshots.length > 300) S.snapshots.shift();
    S.snapIdx = S.snapshots.length - 1;
  }

  function queueSaveCurrent() {
    const name = S.current;
    if (!name) return;
    const boxes = cloneBoxes();
    const done = S.done;
    S.saved[name] = { boxes: cloneBoxes(boxes), done };
    updateItem(name);
    updateProgress();
    updateToolbar();
    setSaveStatus("busy", "saving…");
    saveQueue = saveQueue
      .then(async () => {
        const res = await fetch("/api/label", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, boxes, done }),
        });
        if (!res.ok) throw new Error("HTTP " + res.status);
        const j = await res.json();
        if (!j.ok) throw new Error(j.error || "save failed");
        if (S.current === name) {
          const t = new Date().toLocaleTimeString();
          setSaveStatus("ok", "saved " + t);
        }
      })
      .catch((err) => {
        setSaveStatus("err", "SAVE ERROR: " + err.message);
      });
  }

  function afterBoxChange(pushed) {
    if (pushed) pushSnapshot();
    render();
    queueSaveCurrent();
  }

  function undo() {
    if (S.snapIdx <= 0) return;
    S.snapIdx--;
    S.boxes = cloneBoxes(S.snapshots[S.snapIdx]);
    if (S.selected >= S.boxes.length) S.selected = -1;
    render();
    queueSaveCurrent();
  }

  function redo() {
    if (S.snapIdx >= S.snapshots.length - 1) return;
    S.snapIdx++;
    S.boxes = cloneBoxes(S.snapshots[S.snapIdx]);
    if (S.selected >= S.boxes.length) S.selected = -1;
    render();
    queueSaveCurrent();
  }

  function deleteSelected() {
    if (S.selected < 0 || S.selected >= S.boxes.length) return;
    S.boxes.splice(S.selected, 1);
    S.selected = -1;
    afterBoxChange(true);
  }

  function markDone(done) {
    S.done = !!done;
    updateItem(S.current);
    updateProgress();
    updateToolbar();
    queueSaveCurrent();
  }

  function nextUnfinishedAfter(name) {
    const idx = S.images.findIndex((im) => im.name === name);
    if (idx < 0) return null;
    for (let k = 1; k <= S.images.length; k++) {
      const im = S.images[(idx + k) % S.images.length];
      const st = S.saved[im.name];
      if (!st || !st.done) return im.name;
    }
    return null;
  }

  function doneAndNext() {
    if (!S.current) return;
    if (S.boxes.length === 0) {
      if (!window.confirm("No boxes on this image. Mark it done with 0 balls?")) return;
    }
    markDone(true);
    const nxt = nextUnfinishedAfter(S.current);
    if (nxt) {
      selectImage(nxt);
    } else {
      setSaveStatus("ok", "all done");
      window.alert("All test images are marked done.");
    }
  }

  function navigate(delta) {
    if (!S.images.length) return;
    const idx = S.images.findIndex((im) => im.name === S.current);
    const ni = idx + delta;
    if (ni >= 0 && ni < S.images.length) selectImage(S.images[ni].name);
  }

  async function selectImage(name) {
    if (!S.byName.has(name)) return;
    if (S.current === name && S.imgLoaded) return;
    const meta = S.byName.get(name);
    S.current = name;
    S.meta = meta;
    S.img = null;
    S.imgLoaded = false;
    S.imgW = meta.width || 0;
    S.imgH = meta.height || 0;
    const st = S.saved[name];
    S.boxes = st ? cloneBoxes(st.boxes) : [];
    S.done = !!(st && st.done);
    S.selected = -1;
    S.snapshots = [cloneBoxes()];
    S.snapIdx = 0;
    S.drag = null;
    updateFileInfo();
    updateToolbar();
    highlightCurrent();
    $("loading").classList.add("show");
    const token = ++S.loadToken;
    const img = new Image();
    img.onload = () => {
      if (token !== S.loadToken) return;
      S.img = img;
      S.imgW = meta.width || img.naturalWidth;
      S.imgH = meta.height || img.naturalHeight;
      S.imgLoaded = true;
      $("loading").classList.remove("show");
      fitView();
      render();
      updateFileInfo();
    };
    img.onerror = () => {
      if (token !== S.loadToken) return;
      $("loading").textContent = "Failed to load image";
    };
    img.src = "/api/image?name=" + encodeURIComponent(name);
  }

  function updateFileInfo() {
    const idx = S.images.findIndex((im) => im.name === S.current);
    const parts = [];
    if (idx >= 0) parts.push(idx + 1 + " / " + S.images.length);
    if (S.current) parts.push(S.current);
    if (S.imgW) parts.push(S.imgW + "×" + S.imgH);
    parts.push("boxes: " + S.boxes.length);
    parts.push(S.done ? "DONE" : "not done");
    $("fileinfo").textContent = parts.join("  ·  ");
  }

  function updateToolbar() {
    $("btnUndo").disabled = S.snapIdx <= 0;
    $("btnRedo").disabled = S.snapIdx >= S.snapshots.length - 1;
    $("btnDelete").disabled = S.selected < 0;
    $("btnNotDone").disabled = !S.done;
  }

  function ensureItemEls() {
    const list = $("filelist");
    list.innerHTML = "";
    S.itemEls.clear();
    for (const im of S.images) {
      const el = document.createElement("div");
      el.className = "item";
      el.dataset.name = im.name;
      el.innerHTML = '<span class="st todo">○</span><span class="fn"></span><span class="cnt">0</span>';
      el.querySelector(".fn").textContent = im.stem;
      el.title = im.name;
      el.addEventListener("click", () => selectImage(im.name));
      list.appendChild(el);
      S.itemEls.set(im.name, el);
    }
  }

  function updateItem(name) {
    const el = S.itemEls.get(name);
    if (!el) return;
    const st = S.saved[name] || { boxes: [], done: false };
    const n = st.boxes.length;
    const stEl = el.querySelector(".st");
    if (st.done) {
      stEl.className = "st done";
      stEl.textContent = "✓";
      el.dataset.state = "done";
    } else if (n > 0) {
      stEl.className = "st boxes";
      stEl.textContent = "●";
      el.dataset.state = "inprog";
    } else {
      stEl.className = "st todo";
      stEl.textContent = "○";
      el.dataset.state = "todo";
    }
    el.querySelector(".cnt").textContent = n + "b";
    applyFilterTo(el);
  }

  function applyFilterTo(el) {
    const st = el.dataset.state || "todo";
    let show = true;
    if (S.filter === "todo") show = st !== "done";
    else if (S.filter === "inprog") show = st === "inprog";
    else if (S.filter === "done") show = st === "done";
    el.style.display = show ? "" : "none";
  }

  function updateProgress() {
    let done = 0;
    for (const im of S.images) {
      const st = S.saved[im.name];
      if (st && st.done) done++;
    }
    $("progressText").textContent = done + " / " + S.images.length + " done";
    $("progressBar").style.width = (S.images.length ? (100 * done / S.images.length) : 0) + "%";
    if (S.current) updateItem(S.current);
  }

  function highlightCurrent() {
    for (const [name, el] of S.itemEls) {
      el.classList.toggle("current", name === S.current);
    }
    const cur = S.itemEls.get(S.current);
    if (cur) cur.scrollIntoView({ block: "nearest" });
  }

  // -------- Pointer handling --------
  function evPos(e) {
    const r = canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("pointerdown", (e) => {
    if (!S.imgLoaded) return;
    const p = evPos(e);
    if (e.button === 1 || e.button === 2 || S.spaceDown) {
      e.preventDefault();
      S.drag = { type: "pan", startPx: p, origOx: S.view.ox, origOy: S.view.oy };
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
      canvas.style.cursor = "grabbing";
      return;
    }
    if (e.button !== 0) return;
    const handle = getHandleAt(p.x, p.y);
    if (handle !== null) {
      S.drag = { type: "resize", handle, origBox: { ...S.boxes[S.selected] } };
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
      return;
    }
    const hit = boxAt(p.x, p.y);
    if (hit >= 0) {
      S.selected = hit;
      S.drag = { type: "move", idx: hit, startPx: p, origBox: { ...S.boxes[hit] } };
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
      render();
      updateToolbar();
      updateFileInfo();
      return;
    }
    S.selected = -1;
    const ip = toImg(p.x, p.y);
    S.drag = { type: "new", startPx: p, startImg: ip, curImg: ip };
    try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    render();
    updateToolbar();
  });

  canvas.addEventListener("pointermove", (e) => {
    const p = evPos(e);
    if (!S.drag) {
      if (S.imgLoaded) {
        const h = getHandleAt(p.x, p.y);
        if (h === "nw" || h === "se") canvas.style.cursor = "nwse-resize";
        else if (h === "ne" || h === "sw") canvas.style.cursor = "nesw-resize";
        else if (h === "n" || h === "s") canvas.style.cursor = "ns-resize";
        else if (h === "e" || h === "w") canvas.style.cursor = "ew-resize";
        else if (boxAt(p.x, p.y) >= 0) canvas.style.cursor = "move";
        else canvas.style.cursor = S.spaceDown ? "grab" : "crosshair";
      }
      return;
    }
    const d = S.drag;
    if (d.type === "pan") {
      S.view.ox = d.origOx + (p.x - d.startPx.x);
      S.view.oy = d.origOy + (p.y - d.startPx.y);
      render();
      return;
    }
    if (d.type === "new") {
      const ip = toImg(p.x, p.y);
      d.curImg = { x: clamp(ip.x, 0, S.imgW), y: clamp(ip.y, 0, S.imgH) };
      render();
      return;
    }
    if (d.type === "move") {
      const dxPx = (p.x - d.startPx.x) / S.view.scale;
      const dyPx = (p.y - d.startPx.y) / S.view.scale;
      const ob = d.origBox;
      const bw = ob.w * S.imgW;
      const bh = ob.h * S.imgH;
      let x1 = (ob.cx - ob.w / 2) * S.imgW + dxPx;
      let y1 = (ob.cy - ob.h / 2) * S.imgH + dyPx;
      x1 = clamp(x1, 0, Math.max(0, S.imgW - bw));
      y1 = clamp(y1, 0, Math.max(0, S.imgH - bh));
      S.boxes[d.idx] = boxFromImgPx(x1, y1, x1 + bw, y1 + bh) || { ...ob };
      render();
      return;
    }
    if (d.type === "resize") {
      const ip = toImg(p.x, p.y);
      const ob = d.origBox;
      let x1 = (ob.cx - ob.w / 2) * S.imgW;
      let y1 = (ob.cy - ob.h / 2) * S.imgH;
      let x2 = (ob.cx + ob.w / 2) * S.imgW;
      let y2 = (ob.cy + ob.h / 2) * S.imgH;
      const x = clamp(ip.x, 0, S.imgW);
      const y = clamp(ip.y, 0, S.imgH);
      const h = d.handle;
      if (h.includes("w")) x1 = x;
      if (h.includes("e")) x2 = x;
      if (h.includes("n")) y1 = y;
      if (h.includes("s")) y2 = y;
      const minPx = 3;
      if (x2 - x1 < minPx) {
        if (h.includes("w")) x1 = Math.max(0, x2 - minPx); else x2 = Math.min(S.imgW, x1 + minPx);
      }
      if (y2 - y1 < minPx) {
        if (h.includes("n")) y1 = Math.max(0, y2 - minPx); else y2 = Math.min(S.imgH, y1 + minPx);
      }
      const nb = boxFromImgPx(x1, y1, x2, y2);
      if (nb) S.boxes[S.selected] = nb;
      render();
      return;
    }
  });

  function endDrag(e) {
    if (!S.drag) return;
    const d = S.drag;
    S.drag = null;
    try { if (e && e.pointerId !== undefined) canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    if (d.type === "pan") {
      canvas.style.cursor = S.spaceDown ? "grab" : "crosshair";
      return;
    }
    if (d.type === "new") {
      if (d.curImg) {
        const a = toScreen(d.startImg.x, d.startImg.y);
        const b = toScreen(d.curImg.x, d.curImg.y);
        if (Math.abs(b.x - a.x) >= 4 && Math.abs(b.y - a.y) >= 4) {
          const nb = boxFromImgPx(d.startImg.x, d.startImg.y, d.curImg.x, d.curImg.y);
          if (nb && nb.w > 0 && nb.h > 0) {
            S.boxes.push(nb);
            S.selected = S.boxes.length - 1;
            afterBoxChange(true);
            updateFileInfo();
            return;
          }
        }
      }
      render();
      return;
    }
    if (d.type === "move" || d.type === "resize") {
      const idx = d.type === "move" ? d.idx : S.selected;
      const cur = S.boxes[idx];
      if (cur && !sameBoxes([cur], [d.origBox])) {
        afterBoxChange(true);
        updateFileInfo();
      } else {
        render();
      }
    }
  }
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!S.imgLoaded) return;
      e.preventDefault();
      const p = evPos(e);
      const factor = Math.exp(-e.deltaY * 0.0012);
      const newScale = clamp(S.view.scale * factor, MIN_SCALE, MAX_SCALE);
      const ip = toImg(p.x, p.y);
      S.view.scale = newScale;
      S.view.ox = p.x - ip.x * newScale;
      S.view.oy = p.y - ip.y * newScale;
      updateZoomLabel();
      render();
    },
    { passive: false }
  );

  function zoomAtCenter(factor) {
    if (!S.imgLoaded) return;
    const cx = S.viewW / 2;
    const cy = S.viewH / 2;
    const ip = toImg(cx, cy);
    const newScale = clamp(S.view.scale * factor, MIN_SCALE, MAX_SCALE);
    S.view.scale = newScale;
    S.view.ox = cx - ip.x * newScale;
    S.view.oy = cy - ip.y * newScale;
    updateZoomLabel();
    render();
  }

  // -------- Keyboard --------
  window.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.code === "Space") {
      S.spaceDown = true;
      canvas.style.cursor = "grab";
      e.preventDefault();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
      e.preventDefault();
      redo();
      return;
    }
    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      deleteSelected();
      return;
    }
    if (e.key === "Escape") {
      S.selected = -1;
      render();
      updateToolbar();
      return;
    }
    if (e.key === "ArrowLeft" || e.key.toLowerCase() === "a") {
      e.preventDefault();
      navigate(-1);
      return;
    }
    if (e.key === "ArrowRight" || e.key.toLowerCase() === "d") {
      e.preventDefault();
      navigate(1);
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      doneAndNext();
      return;
    }
    if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      zoomAtCenter(1.25);
      return;
    }
    if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      zoomAtCenter(0.8);
      return;
    }
    if (e.key === "0") {
      e.preventDefault();
      fitView();
      render();
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      S.spaceDown = false;
      if (!S.drag) canvas.style.cursor = "crosshair";
    }
  });

  // -------- Buttons --------
  $("btnUndo").addEventListener("click", undo);
  $("btnRedo").addEventListener("click", redo);
  $("btnDelete").addEventListener("click", deleteSelected);
  $("btnZoomIn").addEventListener("click", () => zoomAtCenter(1.25));
  $("btnZoomOut").addEventListener("click", () => zoomAtCenter(0.8));
  $("btnFit").addEventListener("click", () => { fitView(); render(); });
  $("btnPrev").addEventListener("click", () => navigate(-1));
  $("btnNext").addEventListener("click", () => navigate(1));
  $("btnDoneNext").addEventListener("click", doneAndNext);
  $("btnNotDone").addEventListener("click", () => markDone(false));

  for (const btn of document.querySelectorAll(".filters button")) {
    btn.addEventListener("click", () => {
      S.filter = btn.dataset.filter;
      for (const b of document.querySelectorAll(".filters button")) b.classList.toggle("active", b === btn);
      for (const [name, el] of S.itemEls) applyFilterTo(el);
    });
  }

  // -------- Boot --------
  async function boot() {
    resizeCanvas();
    const ro = new ResizeObserver(() => resizeCanvas());
    ro.observe(stage);
    window.addEventListener("resize", resizeCanvas);

    const res = await fetch("/api/images");
    const data = await res.json();
    S.images = data.images || [];
    S.saved = data.state || {};
    S.images.forEach((im) => S.byName.set(im.name, im));
    ensureItemEls();
    for (const im of S.images) updateItem(im.name);
    updateProgress();

    // Start on first image, or first unfinished if any? Always start at first image;
    // saved state persists on server so user can resume where they left off via list.
    const firstUnfinished = S.images.find((im) => !(S.saved[im.name] && S.saved[im.name].done));
    const start = (S.images.find((im) => S.current === im.name) || firstUnfinished || S.images[0]);
    if (start) {
      await selectImage(start.name);
      highlightCurrent();
    }
  }

  boot().catch((err) => {
    $("fileinfo").textContent = "Startup error: " + err.message;
    setSaveStatus("err", "startup error");
  });
})();
