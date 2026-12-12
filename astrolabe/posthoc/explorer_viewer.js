window.createStructureViewer = function createStructureViewer(canvas) {
  "use strict";
  const ctx = canvas.getContext("2d");
  const palettes = [
    ["#056573", "#185594", "#008985", "#34467e", "#0b759f", "#084653"],
    ["#d5601a", "#ed9228", "#bb4120", "#b26c13", "#ed7520", "#a84e16"]
  ];
  const layers = ["Primary", "Secondary"];
  const pointers = new Map();
  const events = new AbortController();
  const originalTouchAction = canvas.style.touchAction;
  const tip = document.createElement("div");
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  tip.style.cssText = "position:fixed;z-index:9999;pointer-events:none;white-space:pre-line;" +
    "max-width:calc(100vw - 28px);overflow-wrap:anywhere;padding:7px 10px;border-radius:6px;" +
    "background:#102f42;color:white;font:12px/1.5 system-ui;font-variant-numeric:tabular-nums";
  document.body.append(tip);

  let points = [], notices = [];
  let extent = 1, yaw = 0, pitch = 0, zoom = 1, frame = 0;

  function setModels(primary, secondary = null) {
    points = [];
    notices = [];
    const low = [Infinity, Infinity, Infinity];
    const high = [-Infinity, -Infinity, -Infinity];
    const chains = new Map();
    const models = primary ? [primary, secondary] : [];
    models.forEach((model, layer) => {
      if (!model) return;
      if (model.truncated) {
        notices.push(layers[layer] + ": " + model.count + "/" + model.total +
          " points · model 1/" + model.models);
      }
      const colors = palettes[layer];
      for (const row of model.points) {
        for (let axis = 0; axis < 3; axis++) {
          low[axis] = Math.min(low[axis], row[axis]);
          high[axis] = Math.max(high[axis], row[axis]);
        }
        const chain = row[3];
        if (!chains.has(chain)) chains.set(chain, chains.size);
        points.push({row, layer, color: colors[chains.get(chain) % colors.length]});
      }
    });
    // One camera origin for both files; never register or recenter individual layers.
    const center = low.map((value, i) => (value + high[i]) / 2);
    extent = 0;
    for (const p of points) {
      p.x = p.row[0] - center[0];
      p.y = p.row[1] - center[1];
      p.z = p.row[2] - center[2];
      extent = Math.max(extent, Math.hypot(p.x, p.y, p.z));
    }
    canvas.style.touchAction = points.length ? "none" : originalTouchAction;
    reset();
  }

  function draw() {
    frame = 0;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const intrinsic = w === canvas.width && h === canvas.height;
    const ratio = intrinsic ? 1 : Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * ratio)) canvas.width = Math.round(w * ratio);
    if (canvas.height !== Math.round(h * ratio)) canvas.height = Math.round(h * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!points.length) return;

    const side = Math.min(w, h);
    const scale = 0.46 * side * zoom / (extent || 1);
    const size = Math.max(1.6, Math.min(5, side / (3.4 * Math.sqrt(points.length))));
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cx = Math.cos(pitch), sx = Math.sin(pitch);
    for (const p of points) {
      const z = cy * p.z - sy * p.x;
      p.left = w / 2 + scale * (cy * p.x + sy * p.z);
      p.top = h / 2 - scale * (cx * p.y - sx * z);
      p.depth = sx * p.y + cx * z;
    }
    points.sort((a, b) => a.depth - b.depth);
    for (const p of points) {
      const radius = size * Math.sqrt(zoom) + (p.layer ? 1.6 : 0);
      if (p.left < -radius || p.left > w + radius || p.top < -radius || p.top > h + radius) continue;
      ctx.globalAlpha = 0.8 + 0.2 * p.depth / (extent || 1);
      ctx.beginPath();
      ctx.arc(p.left, p.top, radius, 0, Math.PI * 2);
      if (!p.layer) {
        ctx.fillStyle = p.color;
        ctx.fill();
      }
      ctx.strokeStyle = p.layer ? p.color : "#083849";
      ctx.lineWidth = p.layer ? 1.6 : 0.55;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.font = "12px system-ui";
    notices.forEach((text, i) => {
      ctx.fillStyle = "#fff6e6";
      ctx.fillRect(4, 4 + 20 * i, ctx.measureText(text).width + 12, 20);
      ctx.fillStyle = "#863a12";
      ctx.fillText(text, 10, 18 + 20 * i, w - 16);
    });
  }

  function redraw() {
    tip.hidden = true;
    if (!frame && !events.signal.aborted) frame = requestAnimationFrame(draw);
  }

  function reset() {
    for (const id of pointers.keys()) canvas.releasePointerCapture(id);
    pointers.clear();
    yaw = pitch = 0;
    zoom = 1;
    redraw();
  }

  function inspect(event) {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left, y = event.clientY - rect.top;
    let hit = null, best = 64;
    for (const p of points) {
      const distance = (p.left - x) ** 2 + (p.top - y) ** 2;
      if (distance <= best) {
        best = distance;
        hit = p;
      }
    }
    tip.hidden = !hit;
    if (!hit) return;
    const [px, py, pz, chain, residue, atom] = hit.row;
    tip.textContent = [layers[hit.layer], "Chain " + (chain || "—"), residue, atom].join(" · ") +
      "\n" + [px, py, pz].map(v => v.toFixed(3)).join("   ");
    tip.style.left = Math.max(4, Math.min(event.clientX + 12, innerWidth - tip.offsetWidth - 4)) + "px";
    tip.style.top = Math.max(4, Math.min(event.clientY + 12, innerHeight - tip.offsetHeight - 4)) + "px";
  }

  function magnify(factor) {
    zoom = Math.min(10, Math.max(0.25, zoom * factor));
    redraw();
  }

  function move(event) {
    const previous = pointers.get(event.pointerId);
    if (!previous) {
      if (!pointers.size) inspect(event);
      return;
    }
    pointers.set(event.pointerId, event);
    if (pointers.size === 1) {
      yaw += (event.clientX - previous.clientX) * 0.01;
      pitch += (event.clientY - previous.clientY) * 0.01;
      redraw();
    } else {
      const other = [...pointers.values()].find(p => p.pointerId !== event.pointerId);
      const span = p => Math.max(1, Math.hypot(p.clientX - other.clientX, p.clientY - other.clientY));
      magnify(span(event) / span(previous));
    }
  }

  const on = (name, fn) => canvas.addEventListener(name, fn, {signal: events.signal});
  on("pointerdown", event => {
    if (!points.length || event.button !== 0 || pointers.size >= 2) return;
    tip.hidden = true;
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, event);
  });
  on("pointermove", move);
  on("pointerup", event => {
    if (pointers.delete(event.pointerId) && !pointers.size) inspect(event);
  });
  on("pointercancel", event => pointers.delete(event.pointerId));
  on("lostpointercapture", event => pointers.delete(event.pointerId));
  on("pointerleave", event => { if (event.pointerType !== "touch") tip.hidden = true; });
  on("dblclick", reset);
  on("wheel", event => {
    if (!points.length) return;
    event.preventDefault();
    magnify(Math.exp(-event.deltaY * (event.deltaMode ? 0.04 : 0.0015)));
  });
  const observer = new ResizeObserver(redraw);
  observer.observe(canvas);

  function destroy() {
    events.abort();
    observer.disconnect();
    cancelAnimationFrame(frame);
    tip.remove();
    setModels(null);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  return {setModels, reset, destroy};
};
