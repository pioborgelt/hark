// Background particle field: short white dashes on a loose grid that align
// into a ring around a focus point. The focus follows the pointer; without
// one it drifts slowly on its own, so the field is never completely still.

const canvas = document.getElementById("bgField");
const ctx = canvas.getContext("2d");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const SPACING = 30;
const RING = 195; // radius of the ring around the focus
const WIDTH = 130; // how far the ring's influence spreads
const IDLE_MS = 2500; // after this long without pointer movement, drift again
const CONTENT_HALF = 440; // half width of the .page column

let w = 0;
let h = 0;
let dpr = 1;
let particles = [];

const focus = { x: 0, y: 0 };
const pointer = { x: 0, y: 0, last: -Infinity };
let presence = 0; // 0 = drifting, 1 = following the pointer

function resize() {
  // Mobile browsers fire resize while the URL bar slides in and out. Only
  // rebuild the field when the width changes or the height grows a lot,
  // otherwise every scroll would reshuffle the particles.
  const nw = window.innerWidth;
  const nh = window.innerHeight;
  if (particles.length && nw === w && nh <= h) return;
  h = nh + 140; // headroom for the URL bar collapsing
  w = nw;
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  particles = [];
  for (let y = -SPACING; y < h + SPACING; y += SPACING) {
    for (let x = -SPACING; x < w + SPACING; x += SPACING) {
      particles.push({
        x: x + (Math.random() - 0.5) * SPACING * 0.8,
        y: y + (Math.random() - 0.5) * SPACING * 0.8,
        phase: Math.random() * Math.PI * 2,
        len: 2.5 + Math.random() * 2.5,
        color: 1 + Math.floor(Math.random() * (COLORS.length - 1)),
      });
    }
  }
  if (focus.x === 0 && focus.y === 0) {
    focus.x = w * 0.5;
    focus.y = h * 0.4;
  }
}

function driftPoint(t) {
  // Wandering path built from two sine pairs, so it never looks like a
  // simple back-and-forth. Phones get a wider, quicker path because there is
  // usually no pointer to follow and the screen is narrow.
  const phone = w < 760;
  const ax = phone ? 0.42 : 0.34;
  const ay = phone ? 0.3 : 0.24;
  const s = phone ? 1.6 : 1.25;
  return {
    x: w * (0.5 + ax * (0.7 * Math.sin(t * 0.00019 * s) + 0.3 * Math.sin(t * 0.00047 * s + 2.1))),
    y: h * (0.45 + ay * (0.7 * Math.sin(t * 0.00027 * s + 1.3) + 0.3 * Math.cos(t * 0.00061 * s))),
  };
}

// index 0 is the quiet white of the far field; the rest only show up on and
// near the ring: cobalt (the page accent), violet, cyan, coral and amber
const COLORS = [
  [255, 255, 255],
  [104, 148, 255],
  [160, 120, 255],
  [80, 210, 230],
  [255, 120, 110],
  [255, 196, 90],
];
const BUCKETS = 8;
const paths = Array.from({ length: COLORS.length * BUCKETS }, () => []);

function frame(t) {
  const following = t - pointer.last < IDLE_MS;
  presence += ((following ? 1 : 0) - presence) * 0.04;

  const d = driftPoint(t);
  const tx = d.x + (pointer.x - d.x) * presence;
  const ty = d.y + (pointer.y - d.y) * presence;
  focus.x += (tx - focus.x) * 0.08;
  focus.y += (ty - focus.y) * 0.08;

  // ring breathes a little on its own
  const ring = RING * (1 + 0.08 * Math.sin(t * 0.0012));

  for (const b of paths) b.length = 0;

  for (const p of particles) {
    const wob = Math.sin(t * 0.0008 + p.phase);
    const px = p.x + wob * 1.5;
    const py = p.y + Math.cos(t * 0.0007 + p.phase) * 1.5;

    const dx = px - focus.x;
    const dy = py - focus.y;
    const dist = Math.hypot(dx, dy) || 1;
    const off = (dist - ring) / WIDTH;
    const k = Math.exp(-off * off); // 1 on the ring, 0 far away

    // keep the field quieter behind the content column so text stays readable
    const edge = Math.abs(px - w / 2) / CONTENT_HALF;
    const calm = edge < 1 ? 0.35 : Math.min(1, 0.35 + (edge - 1) * 2.6);

    const alpha = (0.04 + 0.04 * (wob * 0.5 + 0.5) + k * 0.5) * calm;
    const bucket = Math.min(BUCKETS - 1, Math.floor(alpha * BUCKETS / 0.65));

    // dashes point away from the focus; on the ring they get longer and get
    // pushed out slightly, which is what makes the ring readable
    const ux = dx / dist;
    const uy = dy / dist;
    const push = k * 10;
    const cx = px + ux * push;
    const cy = py + uy * push;
    const half = (p.len * (0.6 + k * 1.4)) / 2;

    const color = k > 0.22 ? p.color : 0;
    paths[color * BUCKETS + bucket].push(cx - ux * half, cy - uy * half, cx + ux * half, cy + uy * half);
  }

  ctx.clearRect(0, 0, w, h);
  ctx.lineCap = "round";
  ctx.lineWidth = 1.2;
  for (let i = 0; i < paths.length; i++) {
    const segs = paths[i];
    if (!segs.length) continue;
    const [r, g, b] = COLORS[Math.floor(i / BUCKETS)];
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${(((i % BUCKETS) + 0.5) / BUCKETS) * 0.65})`;
    ctx.beginPath();
    for (let j = 0; j < segs.length; j += 4) {
      ctx.moveTo(segs[j], segs[j + 1]);
      ctx.lineTo(segs[j + 2], segs[j + 3]);
    }
    ctx.stroke();
  }

  if (!reduceMotion) requestAnimationFrame(frame);
}

window.addEventListener("resize", resize);
window.addEventListener(
  "pointermove",
  (e) => {
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    pointer.last = performance.now();
  },
  { passive: true },
);

resize();
requestAnimationFrame(frame);
