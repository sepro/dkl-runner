export {}; // makes this file a module, so names like "frames" do not collide with browser globals

// DKL AI run viewer (spec Phase 4, Section 14).
// Reads a static export folder (dkl-export-viewer) and draws many runs at once on the level.

type Mode = "leader" | "follow" | "group" | "full" | "fixed";
type ColorBy = "generation" | "fitness" | "max_x" | "rank" | "stop" | "single";

interface RunInfo {
  key: number;
  generation: number | null;
  individual: number | null;
  fitness: number | null;
  max_x: number | null;
  stop: string | null;
  rank: number | null;
  offset: number;
  count: number;
  last_frame: number;
}
interface Meta { experiment_id: string; origin: [number, number]; size: [number, number]; runs: number; source: string }
interface SpritePlace { x: number; y: number; w: number; h: number }
interface Ghost { run: RunInfo; x: number; y: number; sprite: number; dx: number; dy: number }
interface Keyframe { time: number; mode: Mode; zoom: number; target: number | null; center: [number, number] | null }

const EMU_FPS = 60;
const MARKER_FRAMES = 2 * EMU_FPS;
const NATIVE_W = 160;
const NATIVE_H = 144;
const STOP_COLORS: Record<string, string> = {
  S05: "#43a047", S03: "#e53935", S01: "#e53935", S02: "#e53935",
  S04: "#8e24aa", S08: "#1e88e5", S06: "#9e9e9e", S07: "#616161",
};
const STOP_LABELS: Record<string, string> = {
  S05: "finished", S03: "hit", S01: "hit (partner)", S04: "pit", S06: "no progress", S08: "bonus", S07: "too long",
};
// Color map stops (matplotlib), interpolated linearly.
const COLORMAPS: Record<string, string[]> = {
  viridis: ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"],
  plasma: ["#0d0887", "#4c02a1", "#7e03a8", "#a92395", "#cc4778", "#e56b5d", "#f89540", "#fdc328", "#f0f921"],
  magma: ["#000004", "#1d1147", "#51127c", "#822681", "#b73779", "#e75263", "#fc8961", "#fec287", "#fcfdbf"],
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("view");
const ctx = canvas.getContext("2d")!;

// --- data ------------------------------------------------------------------------------------

const dataUrl = "data/";
let meta: Meta;
let runs: RunInfo[] = [];
let frames: Uint16Array, xs: Int16Array, ys: Int16Array, sprites: Uint16Array, dxs: Int8Array, dys: Int8Array;
let background: HTMLImageElement;
let atlasPixels: Uint8ClampedArray;
let atlasWidth = 0;
let places: SpritePlace[] = [];

async function load(): Promise<void> {
  const get = (name: string) => fetch(dataUrl + name).then((r) => {
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    return r;
  });
  meta = await (await get("meta.json")).json();
  runs = await (await get("runs.json")).json();
  places = await (await get("sprites.json")).json();
  const buffer = await (await get("frames.bin")).arrayBuffer();
  const view = new DataView(buffer);
  const rows = buffer.byteLength / 10;
  frames = new Uint16Array(rows); xs = new Int16Array(rows); ys = new Int16Array(rows);
  sprites = new Uint16Array(rows); dxs = new Int8Array(rows); dys = new Int8Array(rows);
  for (let i = 0; i < rows; i++) {
    const o = i * 10;
    frames[i] = view.getUint16(o, true); xs[i] = view.getInt16(o + 2, true); ys[i] = view.getInt16(o + 4, true);
    sprites[i] = view.getUint16(o + 6, true); dxs[i] = view.getInt8(o + 8); dys[i] = view.getInt8(o + 9);
  }
  background = await image(dataUrl + "background.png");
  const atlas = await image(dataUrl + "sprites.png");
  const scratch = document.createElement("canvas");
  scratch.width = atlas.width; scratch.height = atlas.height;
  const sctx = scratch.getContext("2d")!;
  sctx.drawImage(atlas, 0, 0);
  atlasPixels = sctx.getImageData(0, 0, atlas.width, atlas.height).data;
  atlasWidth = atlas.width;
}

function image(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`cannot load ${src}`));
    img.src = src;
  });
}

// --- state -----------------------------------------------------------------------------------

const state = {
  time: 0, // emulator frames
  playing: false,
  speed: 1,
  genFrom: 0,
  genTo: 0,
  bestK: 0,
  stops: new Set<string>(),
  colorBy: "generation" as ColorBy,
  colormap: "viridis",
  brightness: 0.6,
  mode: "leader" as Mode,
  zoomSlider: 0.6,
  target: null as number | null,
  cam: { cx: 0, cy: 0, zoom: 1 },
  keyframes: [] as Keyframe[],
  hover: null as Ghost | null,
};

let selected: RunInfo[] = [];
let maxFrame = 1;

function applyFilters(): void {
  selected = runs.filter((r) => {
    const g = r.generation ?? 0;
    if (g < state.genFrom || g > state.genTo) return false;
    if (state.bestK > 0 && (r.rank ?? 0) >= state.bestK) return false;
    return state.stops.has(r.stop ?? "none");
  });
  maxFrame = Math.max(1, ...selected.map((r) => r.last_frame)) + MARKER_FRAMES;
  const timeline = $<HTMLInputElement>("timeline");
  timeline.max = String(maxFrame);
  state.time = Math.min(state.time, maxFrame);
  computeColors();
  $("summary").textContent = `${meta.experiment_id} · ${selected.length} of ${runs.length} runs shown · ` +
    `generations ${state.genFrom}–${state.genTo}`;
}

// --- colors ----------------------------------------------------------------------------------

const colorOf = new Map<number, string>();
let colorRange: [number, number] | null = null;

function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function colormap(name: string, t: number): string {
  const stops = COLORMAPS[name];
  const p = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(p));
  const a = hexToRgb(stops[i]), b = hexToRgb(stops[i + 1]), f = p - i;
  const c = a.map((v, k) => Math.round(v + f * (b[k] - v)));
  return `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

function attribute(run: RunInfo): number {
  switch (state.colorBy) {
    case "generation": return run.generation ?? 0;
    case "fitness": return run.fitness ?? run.max_x ?? 0;
    case "max_x": return run.max_x ?? 0;
    case "rank": return -(run.rank ?? 0);
    default: return 0;
  }
}

function computeColors(): void {
  colorOf.clear();
  colorRange = null;
  if (state.colorBy === "single") { selected.forEach((r) => colorOf.set(r.key, "#ffd54f")); return; }
  if (state.colorBy === "stop") { selected.forEach((r) => colorOf.set(r.key, STOP_COLORS[r.stop ?? ""] ?? "#ffffff")); return; }
  const values = selected.map(attribute);
  let lo = Math.min(...values), hi = Math.max(...values);
  if (!(hi > lo)) hi = lo + 1;
  colorRange = [lo, hi];
  selected.forEach((r) => colorOf.set(r.key, colormap(state.colormap, (attribute(r) - lo) / (hi - lo))));
}

// --- ghosts ----------------------------------------------------------------------------------

function ghostAt(run: RunInfo, time: number): Ghost | null {
  if (time > run.last_frame) return null;
  let lo = run.offset, hi = run.offset + run.count - 1;
  while (lo < hi) { // last row with frame <= time
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid] <= time) lo = mid; else hi = mid - 1;
  }
  let x = xs[lo], y = ys[lo];
  // A jump of more than 64 px between two rows (4 frames) is a move between the main map and
  // a bonus-room panel: show it as a jump, not a slide across the screen.
  const jump = lo + 1 < run.offset + run.count &&
    (Math.abs(xs[lo + 1] - xs[lo]) > 64 || Math.abs(ys[lo + 1] - ys[lo]) > 64);
  if (lo + 1 < run.offset + run.count && !jump) {
    const span = frames[lo + 1] - frames[lo];
    const t = span ? (time - frames[lo]) / span : 0;
    x += t * (xs[lo + 1] - xs[lo]); y += t * (ys[lo + 1] - ys[lo]);
  }
  return { run, x, y, sprite: sprites[lo] || sprites[Math.min(lo + 1, run.offset + run.count - 1)], dx: dxs[lo], dy: dys[lo] };
}

const ghostCache = new Map<string, HTMLCanvasElement>();

function ghostCanvas(sprite: number, color: string, scale: number): HTMLCanvasElement | null {
  const place = places[sprite - 1];
  if (!place) return null;
  const key = `${sprite}|${color}|${scale}`;
  const cached = ghostCache.get(key);
  if (cached) return cached;
  const [r, g, b] = hexToRgb(color);
  const shades = [[0, 0, 0], [Math.min(255, r * 1.5), Math.min(255, g * 1.5), Math.min(255, b * 1.5)], [r, g, b], [r / 2, g / 2, b / 2]];
  const w = place.w * scale + 2, h = place.h * scale + 2;
  const out = document.createElement("canvas");
  out.width = w; out.height = h;
  const octx = out.getContext("2d")!;
  const img = octx.createImageData(w, h);
  const mask = new Uint8Array(w * h);
  for (let y = 0; y < place.h; y++) for (let x = 0; x < place.w; x++) {
    const index = Math.round(atlasPixels[((place.y + y) * atlasWidth + place.x + x) * 4] / 85);
    if (!index) continue;
    for (let sy = 0; sy < scale; sy++) for (let sx = 0; sx < scale; sx++) {
      const px = 1 + x * scale + sx, py = 1 + y * scale + sy, o = (py * w + px) * 4;
      mask[py * w + px] = 1;
      img.data.set([shades[index][0], shades[index][1], shades[index][2], 255], o);
    }
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { // 1 px outline
    if (mask[y * w + x]) continue;
    let near = false;
    for (let dy = -1; dy <= 1 && !near; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx >= 0 && ny >= 0 && nx < w && ny < h && mask[ny * w + nx]) { near = true; break; }
    }
    if (near) img.data.set([0, 0, 0, 255], (y * w + x) * 4);
  }
  octx.putImageData(img, 0, 0);
  if (ghostCache.size > 6000) ghostCache.clear();
  ghostCache.set(key, out);
  return out;
}

// --- camera (same rules as dkl_movie.camera) -------------------------------------------------

function bounds(): [number, number, number, number] {
  return [meta.origin[0], meta.origin[1], meta.origin[0] + meta.size[0], meta.origin[1] + meta.size[1]];
}
function zoomLimits(): [number, number] {
  const [x0, , x1] = bounds();
  return [canvas.width / (x1 - x0), Math.min(canvas.width / NATIVE_W, canvas.height / NATIVE_H)];
}
function sliderZoom(): number {
  const [lo, hi] = zoomLimits();
  return lo * Math.pow(hi / lo, state.zoomSlider);
}
function clampCam(c: { cx: number; cy: number; zoom: number }) {
  const [x0, y0, x1, y1] = bounds();
  const hw = canvas.width / c.zoom / 2, hh = canvas.height / c.zoom / 2;
  c.cx = hw * 2 >= x1 - x0 ? (x0 + x1) / 2 : Math.min(Math.max(c.cx, x0 + hw), x1 - hw);
  c.cy = hh * 2 >= y1 - y0 ? (y0 + y1) / 2 : Math.min(Math.max(c.cy, y0 + hh), y1 - hh);
  return c;
}

function cameraGoal(ghosts: Ghost[]): { cx: number; cy: number; zoom: number } {
  const [x0, y0, x1, y1] = bounds();
  const [minZoom, maxZoom] = zoomLimits();
  if (state.mode === "full") return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, zoom: minZoom };
  if (state.mode === "fixed") return { ...state.cam };
  if (state.mode === "group" && ghosts.length) {
    const gx = ghosts.map((g) => g.x), gy = ghosts.map((g) => g.y);
    const spanX = Math.max(...gx) - Math.min(...gx) + 120, spanY = Math.max(...gy) - Math.min(...gy) + 100;
    const zoom = Math.min(maxZoom, Math.max(minZoom, Math.min(canvas.width / spanX, canvas.height / spanY)));
    return { cx: (Math.max(...gx) + Math.min(...gx)) / 2, cy: (Math.max(...gy) + Math.min(...gy)) / 2, zoom };
  }
  const leader = ghosts.reduce<Ghost | null>((best, g) => (!best || g.x > best.x ? g : best), null);
  const target = state.mode === "follow" ? ghosts.find((g) => g.run.key === state.target) ?? leader : leader;
  if (!target) return { ...state.cam };
  return { cx: target.x, cy: target.y - 16, zoom: sliderZoom() };
}

// --- drawing ---------------------------------------------------------------------------------

function worldToScreen(wx: number, wy: number): [number, number] {
  const c = state.cam;
  return [(wx - c.cx) * c.zoom + canvas.width / 2, (wy - c.cy) * c.zoom + canvas.height / 2];
}

function draw(ghosts: Ghost[]): void {
  const c = state.cam;
  ctx.imageSmoothingEnabled = c.zoom < 1;
  ctx.fillStyle = "#141414";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const sw = canvas.width / c.zoom, sh = canvas.height / c.zoom;
  ctx.drawImage(background, c.cx - sw / 2 - meta.origin[0], c.cy - sh / 2 - meta.origin[1], sw, sh, 0, 0, canvas.width, canvas.height);
  ctx.fillStyle = `rgba(0,0,0,${1 - state.brightness})`;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  for (const run of selected) { // death and finish markers, fading out
    const age = state.time - run.last_frame;
    if (age <= 0 || age > MARKER_FRAMES) continue;
    const last = run.offset + run.count - 1;
    const [px, py] = worldToScreen(xs[last], ys[last] - 12);
    const size = Math.max(4, 5 * Math.min(c.zoom, 3));
    ctx.globalAlpha = 1 - age / MARKER_FRAMES;
    ctx.strokeStyle = colorOf.get(run.key) ?? "#fff";
    ctx.lineWidth = Math.max(2, size / 2);
    ctx.beginPath();
    if (run.stop === "S05") { ctx.moveTo(px, py + size); ctx.lineTo(px, py - 3 * size); ctx.lineTo(px + 2 * size, py - 2.4 * size); ctx.lineTo(px, py - 1.8 * size); }
    else { ctx.moveTo(px - size, py - size); ctx.lineTo(px + size, py + size); ctx.moveTo(px - size, py + size); ctx.lineTo(px + size, py - size); }
    ctx.stroke();
  }

  const following = state.mode === "follow" ? state.target : null;
  const ordered = [...ghosts].sort((a, b) => Number(a.run.key === following) - Number(b.run.key === following));
  const scale = Math.max(1, Math.round(c.zoom));
  for (const g of ordered) {
    const isTarget = g.run.key === following;
    ctx.globalAlpha = isTarget ? 1 : following !== null ? 0.35 : 0.8;
    const color = colorOf.get(g.run.key) ?? "#fff";
    const sprite = c.zoom >= 1 ? ghostCanvas(g.sprite, color, scale) : null;
    if (sprite) {
      const [px, py] = worldToScreen(g.x + g.dx, g.y + g.dy);
      ctx.drawImage(sprite, Math.round(px) - 1, Math.round(py) - 1);
    } else {
      const [px, py] = worldToScreen(g.x, g.y - 12);
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(px, py, Math.max(2, 10 * c.zoom), 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
  drawHud(ghosts);
}

function drawHud(ghosts: Ghost[]): void {
  const s = Math.max(12, Math.round(canvas.height / 40));
  ctx.font = `${s}px "IBM Plex Mono", monospace`;
  const box = (text: string, x: number, y: number) => {
    const w = ctx.measureText(text).width;
    ctx.fillStyle = "rgba(0,0,0,0.65)"; ctx.fillRect(x - 6, y - s, w + 12, s + 8);
    ctx.fillStyle = "#fff"; ctx.fillText(text, x, y);
  };
  const seconds = state.time / EMU_FPS;
  box(`game time ${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(1).padStart(4, "0")}   ${ghosts.length} still running`, 12, s + 10);
  if (state.mode === "follow" && state.target !== null) {
    const run = runs.find((r) => r.key === state.target);
    if (run) box(`run ${run.key}  gen ${run.generation}  max x ${Math.round(run.max_x ?? 0)}  end ${run.stop}`, 12, 2 * s + 22);
  }
  if (colorRange) { // color bar
    const w = 180, x = canvas.width - w - 16, y = canvas.height - 30;
    ctx.fillStyle = "rgba(0,0,0,0.65)"; ctx.fillRect(x - 8, y - s - 10, w + 16, s + 36);
    for (let i = 0; i < w; i++) { ctx.fillStyle = colormap(state.colormap, i / (w - 1)); ctx.fillRect(x + i, y, 1, 10); }
    ctx.fillStyle = "#fff";
    ctx.fillText(state.colorBy, x, y - 4);
  }
}

// --- loop ------------------------------------------------------------------------------------

let lastTick = performance.now();
function frame(now: number): void {
  const dt = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;
  if (state.playing) {
    state.time += dt * EMU_FPS * state.speed;
    if (state.time >= maxFrame) { state.time = maxFrame; state.playing = false; $("play").textContent = "▶"; }
  }
  const ghosts = selected.map((r) => ghostAt(r, state.time)).filter((g): g is Ghost => g !== null);
  const goal = clampCam(cameraGoal(ghosts));
  const a = state.mode === "fixed" ? 1 : 1 - Math.exp(-dt / 0.3);
  state.cam = clampCam({
    cx: state.cam.cx + a * (goal.cx - state.cam.cx),
    cy: state.cam.cy + a * (goal.cy - state.cam.cy),
    zoom: state.cam.zoom + a * (goal.zoom - state.cam.zoom),
  });
  draw(ghosts);
  $<HTMLInputElement>("timeline").value = String(Math.round(state.time));
  const sec = state.time / EMU_FPS;
  $("clock").textContent = `${Math.floor(sec / 60)}:${(sec % 60).toFixed(1).padStart(4, "0")}`;
  lastGhosts = ghosts;
  requestAnimationFrame(frame);
}
let lastGhosts: Ghost[] = [];

// --- interaction -----------------------------------------------------------------------------

function resize(): void {
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.round(rect.width * devicePixelRatio);
  canvas.height = Math.round(rect.height * devicePixelRatio);
}

function pick(clientX: number, clientY: number): Ghost | null {
  const rect = canvas.getBoundingClientRect();
  const mx = (clientX - rect.left) * devicePixelRatio, my = (clientY - rect.top) * devicePixelRatio;
  let best: Ghost | null = null, bestDist = 18 * devicePixelRatio;
  for (const g of lastGhosts) {
    const [px, py] = worldToScreen(g.x, g.y - 12);
    const d = Math.hypot(px - mx, py - my);
    if (d < bestDist) { best = g; bestDist = d; }
  }
  return best;
}

function setMode(mode: Mode): void {
  state.mode = mode;
  $<HTMLSelectElement>("cameraMode").value = mode;
}

function bind(): void {
  const play = $("play");
  play.onclick = () => { state.playing = !state.playing; if (state.time >= maxFrame) state.time = 0; play.textContent = state.playing ? "⏸" : "▶"; };
  $("back").onclick = () => { state.time = Math.max(0, state.time - 4); };
  $("forward").onclick = () => { state.time = Math.min(maxFrame, state.time + 4); };
  $<HTMLInputElement>("timeline").oninput = (e) => { state.time = Number((e.target as HTMLInputElement).value); };
  $<HTMLSelectElement>("speed").onchange = (e) => { state.speed = Number((e.target as HTMLSelectElement).value); };
  const gens = runs.map((r) => r.generation ?? 0);
  state.genFrom = Math.min(...gens); state.genTo = Math.max(...gens);
  const from = $<HTMLInputElement>("genFrom"), to = $<HTMLInputElement>("genTo");
  from.value = String(state.genFrom); to.value = String(state.genTo);
  from.min = to.min = String(state.genFrom); from.max = to.max = String(state.genTo);
  from.onchange = () => { state.genFrom = Number(from.value); applyFilters(); };
  to.onchange = () => { state.genTo = Number(to.value); applyFilters(); };
  $<HTMLInputElement>("bestK").onchange = (e) => { state.bestK = Number((e.target as HTMLInputElement).value); applyFilters(); };
  const stops = [...new Set(runs.map((r) => r.stop ?? "none"))].sort();
  stops.forEach((s) => state.stops.add(s));
  $("stops").innerHTML = stops.map((s) =>
    `<label><input type="checkbox" data-stop="${s}" checked><span class="swatch" style="background:${STOP_COLORS[s] ?? "#fff"}"></span>${STOP_LABELS[s] ?? s}</label>`).join("");
  $("stops").querySelectorAll("input").forEach((box) => box.addEventListener("change", (e) => {
    const input = e.target as HTMLInputElement;
    if (input.checked) state.stops.add(input.dataset.stop!); else state.stops.delete(input.dataset.stop!);
    applyFilters();
  }));
  $<HTMLSelectElement>("colorBy").onchange = (e) => { state.colorBy = (e.target as HTMLSelectElement).value as ColorBy; computeColors(); };
  $<HTMLSelectElement>("colormap").onchange = (e) => { state.colormap = (e.target as HTMLSelectElement).value; computeColors(); };
  $<HTMLInputElement>("brightness").oninput = (e) => { state.brightness = Number((e.target as HTMLInputElement).value); };
  $<HTMLSelectElement>("cameraMode").onchange = (e) => { state.mode = (e.target as HTMLSelectElement).value as Mode; };
  $<HTMLInputElement>("zoom").oninput = (e) => {
    state.zoomSlider = Number((e.target as HTMLInputElement).value);
    if (state.mode === "fixed") state.cam.zoom = sliderZoom();
  };

  canvas.addEventListener("mousemove", (e) => {
    if (dragging) {
      setMode("fixed");
      state.cam.cx -= (e.movementX * devicePixelRatio) / state.cam.zoom;
      state.cam.cy -= (e.movementY * devicePixelRatio) / state.cam.zoom;
      return;
    }
    const g = pick(e.clientX, e.clientY);
    const tip = $("tooltip");
    tip.hidden = !g;
    if (g) {
      const r = g.run;
      tip.textContent = `run ${r.key}\ngeneration ${r.generation}\nfitness ${r.fitness?.toFixed(0) ?? "-"}\nmax x ${Math.round(r.max_x ?? 0)}\nend ${STOP_LABELS[r.stop ?? ""] ?? r.stop}`;
      const rect = canvas.getBoundingClientRect();
      tip.style.left = `${e.clientX - rect.left + 14}px`;
      tip.style.top = `${e.clientY - rect.top + 14}px`;
    }
  });
  let dragging = false, moved = false;
  canvas.addEventListener("mousedown", () => { dragging = true; moved = false; });
  window.addEventListener("mouseup", () => { dragging = false; });
  canvas.addEventListener("mousemove", () => { if (dragging) moved = true; });
  canvas.addEventListener("click", (e) => {
    if (moved) return;
    const g = pick(e.clientX, e.clientY);
    if (g) { state.target = g.run.key; setMode("follow"); }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    setMode("fixed");
    const [lo, hi] = zoomLimits();
    state.cam.zoom = Math.min(hi, Math.max(lo, state.cam.zoom * Math.exp(-e.deltaY * 0.0015)));
    state.zoomSlider = Math.log(state.cam.zoom / lo) / Math.log(hi / lo);
    $<HTMLInputElement>("zoom").value = String(state.zoomSlider);
  }, { passive: false });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { state.target = null; setMode("leader"); }
    if (e.key === " " && document.activeElement === document.body) { e.preventDefault(); play.click(); }
  });
  window.addEventListener("resize", resize);

  $("addKeyframe").onclick = () => {
    state.keyframes.push({
      time: Number((state.time / EMU_FPS).toFixed(2)), mode: state.mode, zoom: Number(state.cam.zoom.toFixed(3)),
      target: state.mode === "follow" ? state.target : null,
      center: state.mode === "fixed" ? [Math.round(state.cam.cx), Math.round(state.cam.cy)] : null,
    });
    $("addKeyframe").textContent = `Add camera keyframe (${state.keyframes.length})`;
  };
  $("exportConfig").onclick = () => {
    $("exportBox").hidden = false;
    $<HTMLTextAreaElement>("configText").value = JSON.stringify(movieConfig(), null, 2);
  };
  $("copyConfig").onclick = async () => {
    try { await navigator.clipboard.writeText($<HTMLTextAreaElement>("configText").value); $("copied").textContent = "copied"; }
    catch { $("copied").textContent = "select the text and copy it"; }
  };
}

function movieConfig(): object {
  // Same schema as dkl_movie.config.MovieConfig, so the MP4 renderer can use it (Section 11).
  const keyframes = state.keyframes.length ? state.keyframes : [{ time: 0, mode: state.mode, zoom: state.cam.zoom, target: state.target, center: null }];
  return {
    data: { experiment_id: meta.experiment_id, source: meta.source },
    selection: {
      generation_range: [state.genFrom, state.genTo],
      best_k_per_generation: state.bestK || null,
      stops: [...state.stops].filter((s) => s !== "none"),
    },
    color: { attribute: state.colorBy, colormap: state.colormap, background_brightness: state.brightness },
    camera: { mode: state.mode, zoom: Number(state.cam.zoom.toFixed(3)), target: state.target, keyframes },
    output: { width: 1920, height: 1080, fps: 30, speed: state.speed, file: "movie.mp4" },
  };
}

// --- start -----------------------------------------------------------------------------------

load().then(() => {
  resize();
  bind();
  applyFilters();
  const [x0, y0] = bounds();
  state.cam = { cx: x0 + 200, cy: y0 + 200, zoom: sliderZoom() };
  // Optional start view from the URL, e.g. ?mode=full&t=40 (links and screenshots).
  const params = new URLSearchParams(location.search);
  const mode = params.get("mode");
  if (mode) { state.mode = mode as Mode; $<HTMLSelectElement>("cameraMode").value = mode; }
  const seconds = Number(params.get("t") ?? 0);
  if (seconds > 0) state.time = Math.min(maxFrame, seconds * 60);
  if (mode || seconds > 0) {
    // Start at the goal view, without the smooth camera move (a shared link shows it at once).
    const ghosts = selected.map((r) => ghostAt(r, state.time)).filter((g): g is Ghost => g !== null);
    state.cam = clampCam(cameraGoal(ghosts));
  }
  requestAnimationFrame(frame);
}).catch((error: Error) => {
  $("summary").textContent = `Could not load the export from "${dataUrl}": ${error.message}`;
});
