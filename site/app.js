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
const sourceNote = files => { const p = el('p', 'note', 'Raw data: '); files.forEach((f, i) => { const a = el('a', '', f.split('/').pop()); a.href = 'https://github.com/hrushh22/Hotpath/blob/main/' + f; if (i) p.append(', '); p.append(a); }); return p; };
const interval = (v, digits) => v[1] === null ? v[0].toFixed(digits) : `${v[0].toFixed(digits)} [${v[1].toFixed(digits)}, ${v[2].toFixed(digits)}]`;

/* a row of choices; calls back with the chosen key now and on every change */
function choose(box, legend, options, pick) {
  const set = el('fieldset'); set.append(el('legend', '', legend));
  options.forEach(([key, text], i) => {
    const label = el('label'), input = el('input');
    Object.assign(input, { type: 'radio', name: legend, value: key, checked: !i }); input.onchange = () => pick(key);
    label.append(input, el('span', '', text)); set.append(label);
  });
  box.append(set); pick(options[0][0]);
}

/* horizontal bars from zero, with the value written out */
function bars(box, items, limit) {
  const most = limit || Math.max(...items.map(i => i.value));
  for (const { label, value, text, strong } of items) {
    const row = el('div', 'step result'), bar = el('div', 'bar'), fill = el('i', strong ? 'write' : 'read');
    fill.style.width = 100 * value / most + '%'; bar.append(fill); row.append(el('span', '', label), bar, el('b', '', text)); box.append(row);
  }
}

/* one row per case, one interval per repeat, on a log scale where equal steps mean equal ratios */
function ratios(box, cases, sources) {
  chart(box, (svg, W) => {
    const wide = W > 640, rowH = wide ? 44 : 66, left = wide ? 230 : 0, right = wide ? 170 : 0, H = cases.length * rowH + 36, all = cases.flatMap(c => c.repeats.flatMap(r => [r.low, r.high]));
    const lo = Math.log(Math.min(.9, ...all)), hi = Math.log(Math.max(1.1, ...all)), x = v => left + 8 + (Math.log(v) - lo) / (hi - lo) * (W - left - right - 16);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.height = H + 'px'; svg.replaceChildren();
    const ticks = (hi - lo < 1 ? [.6, .8, 1, 1.25, 1.5, 2] : [.25, .5, 1, 2, 4, 8, 16]).filter(v => Math.log(v) >= lo && Math.log(v) <= hi);
    for (const v of ticks) svg.append(svgEl('line', { x1: x(v), x2: x(v), y1: 0, y2: H - 28, stroke: v === 1 ? 'var(--ink)' : 'var(--line)' }), svgEl('text', { x: x(v), y: H - 8, 'text-anchor': 'middle' }, v === 1 ? 'same speed' : v + 'x'));
    cases.forEach((c, i) => {
      const y = i * rowH + (wide ? 22 : 44), label = c.primary ? c.label + ' (main test)' : c.label;
      svg.append(svgEl('text', { x: 0, y: wide ? y + 4 : i * rowH + 18, style: 'fill:var(--ink)' }, label), svgEl('text', { x: W, y: wide ? y + 4 : i * rowH + 18, 'text-anchor': 'end' }, VERDICT[c.verdict] || c.verdict));
      c.repeats.forEach((r, j) => { const yy = y + (j - (c.repeats.length - 1) / 2) * 9, col = c.verdict === 'faster' ? 'var(--red)' : 'var(--ink)', g = svgEl('g', {}); g.append(svgEl('line', { x1: x(r.low), x2: x(r.high), y1: yy, y2: yy, stroke: col, 'stroke-width': 2 }), svgEl('circle', { cx: x(r.speedup), cy: yy, r: 4, fill: col }), svgEl('rect', { x: x(r.speedup) - 14, y: yy - 5, width: 28, height: 10, fill: 'transparent' })); hover(g, r.speedup.toFixed(3) + 'x', `${c.label}, run ${j + 1}, interval ${r.low.toFixed(3)} to ${r.high.toFixed(3)}`); svg.append(g); });
    });
  });
  const more = el('details'), wrap = el('div', 'scroll');
  wrap.append(table(['Case', 'Verdict', 'Speedup in each run'], cases.map(c => [c.label, c.verdict, c.repeats.map(r => interval([r.speedup, r.low, r.high], 3)).join(', ')])));
  more.append(el('summary', '', 'Show the numbers as a table'), wrap); box.append(more, sourceNote(sources));
}

const AGAINST = { compile: 'torch.compile', eager: 'plain PyTorch', bitsandbytes: 'bitsandbytes', fp16: 'fp16 weights', unpack: 'unpacking first' };
function whyPanel(box, { writing, launch_us: launch }) {
  const o = writing.original, f = writing.fused, w = writing.w4, n = x => x.toFixed(1), extra = launch['matrix multiply, K2'] - launch['matrix multiply, PyTorch fp16'];
  box.append(el('h3', '', 'Why the gain disappears while writing'), el('p', '', `Python sets the pace here, not the GPU. The original model takes ${n(o.ms_per_token)} ms for each token. Starting its ${o.launches_per_token.toLocaleString('en')} GPU operations takes that whole time, while the GPU works for ${n(o.gpu_ms_per_token)} ms and waits for the rest.`),
    el('p', '', `K2 takes ${n(extra)} µs longer to start than PyTorch's multiply. A token needs 196 of them, which adds ${n(extra * 196 / 1000)} ms. Measured, adding K2 to the other two kernels costs ${n(w.ms_per_token - f.ms_per_token)} ms.`));
  box.append(table(['Version', 'Time per token', 'Until the last launch', 'GPU busy', 'GPU operations', 'GPU clock'], [['Original', o], ['K1 and K3', f], ['All three, 4-bit', w]].map(([name, v]) => [name, n(v.ms_per_token) + ' ms', n(v.launching_ms_per_token) + ' ms', n(v.gpu_ms_per_token) + ' ms', v.launches_per_token.toLocaleString('en'), v.clock_mhz + ' MHz'])));
}

function speedPanel(box, { rows, sources }) {
  const out = el('div'), kept = redraws.length;
  box.append(el('h3', '', 'Each kernel against existing code'));
  const present = Object.keys(AGAINST).filter(b => rows.some(r => r['vs_' + b]));
  choose(box, 'Compare with', present.map(b => [b, AGAINST[b]]), base => {
    redraws.length = kept; out.replaceChildren(); if (!out.isConnected) box.append(out);
    const cases = rows.filter(r => r['vs_' + base]);
    ratios(out, cases.map(r => ({ label: `${r.kernel}, ${r.rows} token${r.rows > 1 ? 's' : ''}`, primary: r.primary && ['compile', 'bitsandbytes'].includes(base), ...r['vs_' + base] })), sources);
    const c = cases.find(r => r.primary) || cases[0];
    out.append(el('p', 'note', `PyTorch's profiler counted ${launches(c.launches[base])} for ${AGAINST[base]} and ${c.launches.hotpath} for ${c.kernel}.`));
  });
}
function limitPanel(box, { rows }, peak) {
  box.append(el('h3', '', 'How close each kernel gets to the memory limit'), el('p', '', `The T4 moved ${peak.toFixed(0)} GB/s in our own bandwidth test. A full bar means that memory speed is all that holds the kernel back. A short bar means something else does: starting the kernel, or arithmetic.`));
  bars(box, rows.map(r => ({ label: `${r.kernel}, ${r.rows} token${r.rows > 1 ? 's' : ''}${r.primary ? ' (main test)' : ''}`, value: Math.min(r.gb_per_s, peak), text: `${r.gb_per_s.toFixed(0)} GB/s`, strong: r.primary })), peak);
}

const settings = c => `${c.variant} build, micro-batch ${c.ubatch}, ${c.threads} threads, flash attention ${c.flash_attn}`;
const gain = f => f.winner.variant === f.baseline.variant
  ? `The winner is the default build, so all of the gain comes from the settings. The defaults were ${f.baseline.threads} threads and flash attention "${f.baseline.flash_attn}".`
  : f.against_baseline_same_settings && f.verdict === 'no clear difference'
    ? `The defaults were already good here. With the same settings on both, the winning build is ${f.against_baseline_same_settings.speedup.toFixed(2)}x the default build.`
  : f.against_baseline_same_settings
    ? `With the same settings on both, the winning build is ${f.against_baseline_same_settings.speedup.toFixed(2)}x the default build. The rest of the gain comes from the settings.`
    : 'The build and the settings both changed, and the split between them was not measured.';
function tunerPanel(box, { machines, sources }) {
  box.append(el('h3', '', 'What tuning llama.cpp is worth on each machine'));
  const many = m => machines.filter(o => o.name === m.name && o.plan === m.plan).length > 1;
  const names = [...new Set(machines.map(m => m.name))], groups = names.map(n => [n, machines.filter(m => m.name === n)]);
  const picker = el('div'), models = el('div'), out = el('div'); let group;
  box.append(picker);
  const paint = i => {
    const f = group[i], r = f.against_baseline, cmp = f.search_comparison; out.replaceChildren();
    if (!f.winner || !r) { out.append(el('p', '', 'No recommendation: ' + f.problems.join('; '))); return; }
    const facts = el('div', 'answers'), w = f.workload;
    for (const [big, small] of [[r.speedup.toFixed(2) + 'x', `the speed of the default build and settings, ${VERDICT[f.verdict]}. 95% interval ${r.low.toFixed(2)} to ${r.high.toFixed(2)}`], [f.winner_seconds.toFixed(1) + ' s', `to read ${w.mix_prompt} tokens and write ${w.mix_gen}`], ...(cmp ? [[(100 * cmp.halving.seconds / cmp.full.seconds).toFixed(0) + '%', `of the full search's time, ${cmp.same_pick ? 'and it picked the same setup' : 'and it picked a different setup'}`]] : [])]) { const d = el('div'); d.append(el('p', 'big', big), el('span', '', small)); facts.append(d); }
    out.append(el('p', '', `Recommended: ${settings(f.winner)}.` + (f.tied.length ? ` ${f.tied.length} other setup${f.tied.length > 1 ? 's are' : ' is'} statistically tied with it.` : '')), facts, el('p', '', gain(f)));
    if (f.builds.length) out.append(el('p', '', 'Best time of each build in the full search. Shorter is better.'));
    bars(out, f.builds.map(b => ({ label: b.config.variant + (b.config.variant === f.baseline.variant ? ' (default)' : ''), value: b.seconds, text: b.seconds.toFixed(2) + ' s', strong: b.config.variant === f.winner.variant })));
    if (f.weaker.length) {
      out.append(el('p', 'next', 'Builds with fewer CPU features, with the default settings: how many times longer than the default build they take.'));
      bars(out, f.weaker.map(w => ({ label: w.variant, value: w.slower, text: interval([w.slower, w.low, w.high], 1) + 'x' })));
    }
    out.append(sourceNote(sources));
  };
  choose(picker, 'Machine', groups.map(([name], i) => [i, name]), i => {
    group = groups[i][1].flatMap(m => m.models.map(f => ({ run: many(m) ? `, run ${m.repeat}` : '', weaker: m.weaker.filter(w => w.model === f.model), ...f })));
    models.replaceChildren(); choose(models, 'Model', group.map((f, j) => [j, f.model.replace('.gguf', '') + f.run]), paint);
  });
  box.append(models, out);
}

const PLACES = { any: 'left to the system', 'one-cpu': 'kept on one CPU', interleave: 'memory spread over both' };
function placementPanel(box, { machine, models, prompt, gen, sources }) {
  box.append(el('h3', '', 'One CPU or both?'), el('p', '', `The ${machine} server has two CPUs, each with 16 cores and its own memory. Using both adds cores, but data then has to cross between them.`));
  const out = el('div');
  choose(box, 'Model on the server', models.map((m, i) => [i, m.model.replace('.gguf', '')]), i => {
    const m = models[i], r = m.repeats[0]; out.replaceChildren();
    if (r) out.append(el('p', '', `Main test: 16 threads kept on one CPU run at ${r.speedup.toFixed(2)}x [${r.low.toFixed(2)}, ${r.high.toFixed(2)}] the speed of 32 threads left to the system. ${VERDICT[m.verdict]}.`));
    out.append(el('p', '', `Seconds to read ${prompt} tokens and write ${gen}. Shorter is better.`));
    bars(out, m.arms.map((a, j) => ({ label: `${a.threads} threads, ${PLACES[a.placement]}`, value: a.seconds, text: a.seconds.toFixed(2) + ' s', strong: !j })));
    out.append(sourceNote(sources));
  });
  box.append(out);
}

const METRICS = { throughput: ['Tokens per second', 'Higher is better.', 0], ttft_p50: ['First token, typical', 'Milliseconds until the first token, median. Lower is better.', 0], ttft_p95: ['First token, slowest 5%', 'Milliseconds until the first token, 95th percentile. Lower is better.', 0], latency_p50: ['Full answer, typical', 'Seconds for a whole answer, median. Lower is better.', 2], latency_p95: ['Full answer, slowest 5%', 'Seconds for a whole answer, 95th percentile. Lower is better.', 2] };
function servingPanel(box, { runs, primary, sources }) {
  box.append(el('h3', '', 'Two servers, the same model and the same requests'));
  if (primary && !primary.repeats.length) box.append(el('p', '', 'Main test, fp16 with 16 requests at a time: ' + primary.verdict + '.'));
  else if (primary) box.append(el('p', '', `Main test, fp16 with 16 requests at a time: vLLM reaches ${primary.repeats.map(r => r.speedup.toFixed(2) + 'x').join(' and ')} llama.cpp's throughput in the two passes. Verdict for vLLM: ${primary.verdict}.`));
  box.append(el('p', '', "A likely reason is the GPU's age. FlashAttention 2 doesn't support the T4, so vLLM used its Triton attention code, and Triton doesn't use this GPU's matrix units. We didn't test that cause directly, and a newer GPU could reverse the result."));
  const out = el('div'); let metric = 'throughput', weights = '';
  const paint = () => {
    if (!weights) return; out.replaceChildren(el('p', '', METRICS[metric][1]));
    const shown = runs.filter(r => r.format === weights), most = Math.max(...shown.flatMap(r => Object.values(r.levels).map(l => l[metric][0] || 0)));
    for (const level of Object.keys(shown[0].levels)) {
      out.append(el('h4', '', `${level} request${level > 1 ? 's' : ''} at a time`));
      bars(out, shown.filter(r => r.levels[level][metric][0] !== null).sort((a, b) => a.server.localeCompare(b.server) || a.pass - b.pass).map(r => { const l = r.levels[level]; return { label: `${r.server === 'vllm' ? 'vLLM' : r.server}, pass ${r.pass}`, value: l[metric][0], text: interval(l[metric], METRICS[metric][2]) + (l.failed ? `, ${l.failed} of ${l.requests} failed` : ''), strong: r.server === 'vllm' }; }), most);
    }
    if (weights !== 'fp16') out.append(el('p', 'note', 'Here each server uses its own 4-bit format, so a difference is not down to the server alone.'));
    out.append(sourceNote(sources));
  };
  const names = { fp16: 'fp16', q4: '4-bit', q8: '8-bit' };
  choose(box, 'Measure', Object.entries(METRICS).map(([k, v]) => [k, v[0]]), k => { metric = k; paint(); });
  choose(box, 'Weights', [...new Set(runs.map(r => r.format))].sort((a, b) => (b === 'fp16') - (a === 'fp16')).map(f => [f, names[f]]), f => { weights = f; paint(); });
  box.append(out);
}

function servingCpuPanel(box, { runs, primary, sources }) {
  box.append(el('h3', '', 'Several people asking at once, on a CPU'), el('p', '', 'llama.cpp server with its defaults, and with the setup the tuner picked for a single request.'));
  if (primary) box.append(el('p', '', primary.repeats.length ? `Main test, 16 requests at a time: the tuned server reaches ${primary.repeats.map(r => r.speedup.toFixed(2) + 'x').join(' and ')} the default's throughput in the two passes. ${VERDICT[primary.verdict]}.` : `Main test, 16 requests at a time: ${primary.verdict}.`));
  const out = el('div');
  choose(box, 'Measure on the CPU', Object.entries(METRICS).map(([k, v]) => [k, v[0]]), metric => {
    out.replaceChildren(el('p', '', METRICS[metric][1]));
    const most = Math.max(...runs.flatMap(r => Object.values(r.levels).map(l => l[metric][0] || 0)));
    for (const level of Object.keys(runs[0].levels)) {
      out.append(el('h4', '', `${level} request${level > 1 ? 's' : ''} at a time`));
      bars(out, runs.filter(r => r.levels[level][metric][0] !== null).sort((a, b) => a.setup.localeCompare(b.setup) || a.pass - b.pass).map(r => { const l = r.levels[level]; return { label: `${r.setup === 'tuned' ? 'Tuned' : 'Default'}, pass ${r.pass}`, value: l[metric][0], text: interval(l[metric], METRICS[metric][2]) + (l.failed ? `, ${l.failed} of ${l.requests} failed` : ''), strong: r.setup === 'tuned' }; }), most);
    }
    out.append(sourceNote(sources));
  });
  box.append(out);
}

const MODEL_ROWS = { 'fused, read prompt': 'K1 and K3, reading', 'fused, generate': 'K1 and K3, writing', 'w4, read prompt': 'All three, reading', 'w4, generate': 'All three, writing' };
const launches = n => `${n} GPU launch${n === 1 ? '' : 'es'}`;
function results(data) {
  if (data.speed) { speedPanel($('speed'), data.speed); if (data.probe) limitPanel($('speed'), data.speed, data.probe.gb_per_s); }
  if (data.model) { const box = $('model'); box.append(el('h3', '', 'Inside Qwen3-1.7B, against the original model')); ratios(box, Object.entries(data.model.summary).map(([label, v]) => ({ label: MODEL_ROWS[label], primary: label.endsWith('generate'), ...v })), data.model.sources); if (data.model.why) whyPanel(box, data.model.why); }
  if (data.tuner) tunerPanel($('tuner'), data.tuner);
  if (data.placement) placementPanel($('placement'), data.placement);
  if (data.serving_cpu) servingCpuPanel($('servingCpu'), data.serving_cpu);
  if (data.serving) servingPanel($('serving'), data.serving);
  const waiting = { speed: ['Kernel speed', 'K1 and K3 against torch.compile, and K2 against bitsandbytes, on a T4.'], model: ['Inside a real model', 'Qwen3-1.7B with the kernels swapped in, with a check that its output stays the same.'], tuner: ['Build tuner', 'How much faster the best build and settings are than the llama.cpp defaults, on each machine.'], serving: ['Serving', 'llama.cpp against vLLM with 1, 4 and 16 requests at a time.'] };
  const missing = Object.keys(waiting).filter(k => !data[k]);
  if (missing.length) $('pending').append(el('h3', '', 'Not measured yet'));
  for (const k of missing) { const d = el('div', 'wait'); d.append(el('strong', '', waiting[k][0]), el('span', '', waiting[k][1])); $('pending').append(d); }
}
fetch('data.json').then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(data => {
  if (data.probe) { gbps = data.probe.gb_per_s; draw(); sameCode(data.probe); }
  results(data);
}).catch(() => { $('pending').append(el('p', '', 'The results could not be loaded. The raw files are in the GitHub repository.')); });
}
