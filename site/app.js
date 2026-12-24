{
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const svgEl = (tag, attrs, text) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
const still = matchMedia('(prefers-reduced-motion: reduce)');

/* Bytes read and written per value, counted from hotpath/kernels: 2 bytes in fp16, 4 in fp32.
   Steps that touch only one number per row are left out. */
const KERNELS = {
  K1: { name: 'Add and normalise', width: 2048, unit: 'value',
    slow: ['PyTorch, one step at a time', [['Add the residual', 4, 2], ['Convert to fp32', 2, 4], ['Square', 4, 4], ['Average each row', 4, 0], ['Scale', 4, 4], ['Convert to fp16', 4, 2], ['Multiply by weight', 2, 2]]],
    fast: ['Hotpath, one kernel', [['All of it, in one trip', 4, 4]]],
    note: 'K1 adds the residual and applies RMSNorm to rows of 2,048 values, the size used by Qwen3-1.7B.' },
  K3: { name: 'SwiGLU gate', width: 6144, unit: 'value',
    slow: ['PyTorch, one step at a time', [['Apply SiLU', 2, 2], ['Multiply by the gate', 4, 2]]],
    fast: ['Hotpath, one kernel', [['Both, in one trip', 4, 2]]],
    note: 'K3 is the gate in the middle of each feed-forward block, on rows of 6,144 values.' },
  K2: { name: '4-bit multiply', width: 2048 * 6144, fixed: true,
    slow: ['Ordinary fp16 weights', [['Read weights and multiply', 2, 0]]],
    fast: ['Hotpath, 4-bit weights', [['Read, unpack and multiply', 0.5 + 2 / 128, 0]]],
    note: 'K2 multiplies by a 2,048 by 6,144 weight matrix. The count is for one token at a time, as when a model writes text. Inputs and outputs are tiny in comparison and left out.' },
};
let kernel = 'K1', frame = 0, gbps = null;
const rows = () => 2 ** +$('rows').value;
const size = b => b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(1) + ' MB' : (b / 1e3).toFixed(1) + ' KB';
const scale = () => KERNELS[kernel].width * (KERNELS[kernel].fixed ? 1 : rows());
const total = steps => steps.reduce((s, [, r, w]) => s + r + w, 0) * scale();

for (const id in KERNELS) {
  const label = el('label'), input = el('input'), span = el('span', '', KERNELS[id].name);
  Object.assign(input, { type: 'radio', name: 'kernel', value: id, id: 'k-' + id, checked: id === kernel });
  input.onchange = () => { kernel = id; draw(); };
  label.append(input, span); $('kernels').append(label);
}

/* progress runs from 0 to 1 over the slow lane's bytes; both lanes move bytes at the same speed */
function draw(progress = 1) {
  cancelAnimationFrame(progress === 1 ? frame : 0);
  const k = KERNELS[kernel], all = total(k.slow[1]);
  $('rowsOut').textContent = k.fixed ? '1' : rows().toLocaleString('en');
  $('rows').disabled = !!k.fixed;
  const box = $('race'); box.replaceChildren();
  for (const [title, steps] of [k.slow, k.fast]) {
    const lane = el('div', 'lane'), list = el('div'), sum = el('div', 'total');
    let left = progress * all, moved = 0;
    const widest = Math.max(...k.slow[1].map(s => s[1] + s[2]), ...k.fast[1].map(s => s[1] + s[2]));
    for (const [name, r, w] of steps) {
      const step = el('div', 'step'), bar = el('div', 'bar');
      step.append(el('span', '', name), bar);
      for (const [cls, bytes] of [['read', r], ['write', w]]) {
        const want = bytes * scale(), done = Math.max(0, Math.min(left, want));
        left -= done; moved += done;
        if (!bytes) continue;
        const part = el('i', cls); part.style.width = 100 * done / scale() / widest + '%'; bar.append(part);
      }
      list.append(step);
    }
    const trips = steps.length === 1 ? '1 trip' : steps.length + ' trips';
    sum.append(el('p', 'big', size(moved)), el('span', '', `moved in ${trips}`));
    lane.append(el('h3', '', title), list, sum); box.append(lane);
  }
  const key = el('div', 'key');
  for (const [cls, text] of [['read', 'Read from memory'], ['write', 'Written to memory']].slice(0, k.fixed ? 1 : 2)) { const s = el('span'); s.append(el('i', cls), text); key.append(s); }
  box.append(key);
  const ratio = total(k.slow[1]) / total(k.fast[1]);
  box.setAttribute('aria-label', `${k.slow[0]} moves ${size(all)}. ${k.fast[0]} moves ${size(total(k.fast[1]))}, ${ratio.toFixed(1)} times less.`);
  $('raceNote').textContent = `${k.note} Hotpath moves ${ratio.toFixed(1)}x fewer bytes. These are counts from the code, not measured speedups: torch.compile can also combine steps, and arithmetic takes time too.` +
    (gbps ? ` At the ${gbps.toFixed(0)} GB/s we measured on a T4, moving the bytes alone takes ${(all / gbps / 1e3).toFixed(1)} µs against ${(total(k.fast[1]) / gbps / 1e3).toFixed(1)} µs.` : '');
}
$('rows').oninput = () => draw();
$('play').onclick = () => {
  cancelAnimationFrame(frame);
  if (still.matches) return draw();
  const start = performance.now();
  const tick = now => { const t = Math.min(1, (now - start) / 3500); draw(t); if (t < 1) frame = requestAnimationFrame(tick); };
  frame = requestAnimationFrame(tick);
};
draw();

/* 4-bit playground: the same rounding and packing as hotpath.kernels.w4.quantize, with a group of 8 */
const inputs = [0.8, -0.5, 1.2, 0.3, -0.9, 0.6, -0.2, 1.0];
let weights = [0.42, -0.77, 0.15, 0.61, -0.33, 0.08, 0.94, -0.52];
const cells = weights.map((_, i) => {
  const cell = el('div', 'w'), slider = el('input'), now = el('b'), stored = el('small', 'bits'), back = el('small');
  Object.assign(slider, { type: 'range', min: -4, max: 4, step: 0.01, id: 'w' + i }); slider.setAttribute('aria-label', 'Weight ' + (i + 1));
  slider.oninput = () => { weights[i] = +slider.value; pack(); };
  cell.append(slider, now, stored, back); return { cell, slider, now, stored, back };
});
const bytes = [0, 1, 2, 3].map(() => el('div', 'byte'));
/* a pair of weights and its byte stay together on narrow screens, where the grid has four columns */
const place = () => {
  const narrow = innerWidth <= 720, order = narrow ? [[0, 4, 0, 2], [4, 8, 2, 4]] : [[0, 8, 0, 4]];
  $('weights').replaceChildren(...order.flatMap(([a, b, c, d]) => [...cells.slice(a, b).map(x => x.cell), ...bytes.slice(c, d)]));
};
addEventListener('resize', place); place();
function pack() {
  const step = Math.max(Math.max(...weights.map(Math.abs)) / 7, 2 ** -14);
  const stored = weights.map(w => Math.max(-8, Math.min(7, Math.round(w / step))) + 8);
  const back = stored.map(v => (v - 8) * step), dot = v => v.reduce((s, x, i) => s + x * inputs[i], 0);
  cells.forEach((c, i) => {
    c.slider.value = weights[i]; c.now.textContent = weights[i].toFixed(2);
    c.stored.textContent = stored[i].toString(2).padStart(4, '0'); c.back.textContent = 'back: ' + back[i].toFixed(2);
  });
  bytes.forEach((b, j) => { const v = stored[2 * j] | stored[2 * j + 1] << 4; b.textContent = `one byte: 0x${v.toString(16).padStart(2, '0')}`; });
  const exact = dot(weights), ours = dot(back), box = $('answers'); box.replaceChildren();
  for (const [value, label] of [[exact.toFixed(3), 'exact answer'], [ours.toFixed(3), 'answer from 4-bit weights'], [Math.abs(ours - exact).toFixed(3), 'error'], ['16 → 4 bytes', `plus one 2-byte scale (${step.toFixed(3)})`]]) {
    const d = el('div'); d.append(el('p', 'big', value), el('span', '', label)); box.append(d);
  }
}
$('shuffle').onclick = () => { weights = weights.map(() => Math.round((Math.random() * 2 - 1) * 100) / 100); pack(); };
$('outlier').onclick = () => { weights[2] = 4; pack(); };
pack();

/* charts of measured results */
const tip = $('tip');
function hover(node, value, label) {
  node.classList.add('hit'); node.setAttribute('tabindex', '0'); node.setAttribute('role', 'img'); node.setAttribute('aria-label', `${label}: ${value}`);
  const show = (x, y) => { tip.replaceChildren(el('b', '', value), label); tip.hidden = false; const w = tip.offsetWidth; tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, x + 14)) + 'px'; tip.style.top = Math.max(8, y - tip.offsetHeight - 10) + 'px'; };
  node.onpointermove = e => show(e.clientX, e.clientY); node.onpointerleave = node.onblur = () => { tip.hidden = true; };
  node.onfocus = () => { const r = node.getBoundingClientRect(); show(r.left, r.top); };
}
const redraws = [];
const chart = (box, paint) => { const svg = svgEl('svg', {}); box.append(svg); const go = () => paint(svg, svg.clientWidth || box.clientWidth); redraws.push(go); go(); };
let lastWidth = innerWidth; addEventListener('resize', () => { if (innerWidth !== lastWidth) { lastWidth = innerWidth; redraws.forEach(f => f()); } });
const table = (head, body) => { const t = el('table'), h = el('tr'); head.forEach(x => h.append(el('th', '', x))); t.append(h); body.forEach(r => { const tr = el('tr'); r.forEach(x => tr.append(el('td', '', x))); t.append(tr); }); return t; };

function sameCode(p) {
  $('trustText').textContent = `Before comparing anything, the same kernel was timed against itself ${p.same_code.length} times on the ${p.gpu}. The true answer is always 1. Each line is one 95% interval, so about 1 in 20 should miss it by chance. ${p.false_alarms} of ${p.same_code.length} did.`;
  chart($('same'), (svg, W) => {
    const H = 230, top = 12, base = H - 34, all = p.same_code.flat(), reach = Math.max(...all.map(v => Math.abs(v - 1))) * 1.1;
    const y = v => top + (1 + reach - v) / (2 * reach) * (base - top), left = 58, x = i => left + (i + .5) * (W - left) / p.same_code.length;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.height = H + 'px'; svg.replaceChildren();
    for (const v of [1 - reach * .8, 1, 1 + reach * .8]) { svg.append(svgEl('line', { x1: left, x2: W, y1: y(v), y2: y(v), stroke: 'var(--line)' }), svgEl('text', { x: 0, y: y(v) + 4 }, v === 1 ? 'equal' : (v > 1 ? '+' : '−') + Math.abs((v - 1) * 100).toFixed(1) + '%')); }
    p.same_code.forEach(([r, lo, hi], i) => {
      const miss = lo > 1 || hi < 1, c = miss ? 'var(--red)' : 'var(--ink)', g = svgEl('g', {});
      g.append(svgEl('line', { x1: x(i), x2: x(i), y1: y(lo), y2: y(hi), stroke: c, 'stroke-width': 2 }), svgEl('circle', { cx: x(i), cy: y(r), r: 4, fill: c }), svgEl('rect', { x: x(i) - (W - left) / p.same_code.length / 2, y: top, width: (W - left) / p.same_code.length, height: base - top, fill: 'transparent' }));
      if (miss) svg.append(svgEl('text', { x: Math.min(x(i), W - 80), y: H - 10, 'text-anchor': 'middle' }, 'false alarm'));
      hover(g, r.toFixed(4), `${miss ? 'false alarm' : 'no difference found'}, interval ${lo.toFixed(4)} to ${hi.toFixed(4)}`); svg.append(g);
    });
  });
  $('sameTable').querySelector('div').append(table(['Trial', 'Ratio', 'Low', 'High'], p.same_code.map((r, i) => [i + 1, ...r.map(v => v.toFixed(4))])));
  $('formats').append(table(['Version', 'fp32', 'fp16', 'bf16'], Object.entries(p.formats).map(([n, f]) => [n, ...['float32', 'float16', 'bfloat16'].map(k => f[k] ? '✓ exact' : '✗ fails')])));
}

const VERDICT = { faster: '▲ faster', slower: '▼ slower', 'no clear difference': '= no clear difference' };
/* one row per case, one interval per repeat, on a log scale where equal steps mean equal ratios */
function ratios(box, cases, source) {
  chart(box, (svg, W) => {
    const wide = W > 640, rowH = wide ? 44 : 66, left = wide ? 230 : 0, right = wide ? 170 : 0, H = cases.length * rowH + 36, all = cases.flatMap(c => c.repeats.flatMap(r => [r.low, r.high]));
    const lo = Math.log(Math.min(.9, ...all)), hi = Math.log(Math.max(1.1, ...all)), x = v => left + 8 + (Math.log(v) - lo) / (hi - lo) * (W - left - right - 16);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.height = H + 'px'; svg.replaceChildren();
    const ticks = (hi - lo < 1 ? [.6, .8, 1, 1.25, 1.5, 2] : [.25, .5, 1, 2, 4, 8, 16]).filter(v => Math.log(v) >= lo && Math.log(v) <= hi);
    for (const v of ticks) svg.append(svgEl('line', { x1: x(v), x2: x(v), y1: 0, y2: H - 28, stroke: v === 1 ? 'var(--ink)' : 'var(--line)' }), svgEl('text', { x: x(v), y: H - 8, 'text-anchor': 'middle' }, v === 1 ? 'same speed' : v + 'x'));
    cases.forEach((c, i) => {
      const y = i * rowH + (wide ? 22 : 44), label = c.primary ? c.label + ' (main test)' : c.label;
      svg.append(svgEl('text', { x: 0, y: wide ? y + 4 : i * rowH + 18, style: 'fill:var(--ink)' }, label), svgEl('text', { x: W, y: wide ? y + 4 : i * rowH + 18, 'text-anchor': 'end' }, VERDICT[c.verdict] || c.verdict));
      c.repeats.forEach((r, j) => { const yy = y + (j - 1) * 9, col = c.verdict === 'faster' ? 'var(--red)' : 'var(--ink)', g = svgEl('g', {}); g.append(svgEl('line', { x1: x(r.low), x2: x(r.high), y1: yy, y2: yy, stroke: col, 'stroke-width': 2 }), svgEl('circle', { cx: x(r.speedup), cy: yy, r: 4, fill: col }), svgEl('rect', { x: x(r.speedup) - 14, y: yy - 5, width: 28, height: 10, fill: 'transparent' })); hover(g, r.speedup.toFixed(3) + 'x', `${c.label}, run ${j + 1}, interval ${r.low.toFixed(3)} to ${r.high.toFixed(3)}`); svg.append(g); });
    });
  });
  const more = el('details'), wrap = el('div', 'scroll'); wrap.append(table(['Case', 'Verdict', 'Run 1', 'Run 2', 'Run 3'], cases.map(c => [c.label, c.verdict, ...c.repeats.map(r => `${r.speedup.toFixed(3)} [${r.low.toFixed(3)}, ${r.high.toFixed(3)}]`)])));
  more.append(el('summary', '', 'Show the numbers as a table'), wrap); box.append(more);
  const p = el('p', 'note', 'Raw data: '), a = el('a', '', source); a.href = 'https://github.com/hrushh22/Hotpath/blob/main/' + source; p.append(a); box.append(p);
}

function results(data) {
  if (data.speed) for (const base of ['compile', 'eager']) {
    const box = el('div'); $('speed').append(el('h3', '', base === 'compile' ? 'Kernels against torch.compile' : 'Kernels against plain PyTorch'), box);
    ratios(box, data.speed.rows.map(r => ({ label: `${r.kernel}, ${r.rows} token${r.rows > 1 ? 's' : ''}`, primary: r.primary && base === 'compile', ...r['vs_' + base] })), data.speed.source);
  }
  if (data.model) { const box = el('div'); $('model').append(el('h3', '', 'Inside Qwen3-1.7B, against the original model'), box); ratios(box, Object.entries(data.model.summary).map(([label, v]) => ({ label, ...v })), data.model.source); }
  const waiting = { speed: ['Kernel speed', 'Each kernel against PyTorch, with and without torch.compile, on a T4.'], model: ['Inside a real model', 'Qwen3-1.7B with the kernels swapped in, with a check that its output stays the same.'], tuner: ['Build tuner', 'How much speed a generic llama.cpp build leaves behind on each machine.'], serving: ['Serving', 'llama.cpp against vLLM with 1, 4 and 16 users at once.'] };
  const missing = Object.keys(waiting).filter(k => !data[k]);
  if (missing.length) $('pending').append(el('h3', '', 'Not measured yet'));
  for (const k of missing) { const d = el('div', 'wait'); d.append(el('strong', '', waiting[k][0]), el('span', '', waiting[k][1])); $('pending').append(d); }
}
fetch('data.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(data => {
  if (data.probe) { gbps = data.probe.gb_per_s; draw(); sameCode(data.probe); }
  results(data);
}).catch(() => { $('pending').append(el('p', '', 'The results could not be loaded. The raw files are in the GitHub repository.')); });
}
