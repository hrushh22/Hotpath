// Records docs/demo.gif from the real site: node scripts/record_demo.mjs
// Needs Google Chrome and uv. Build the site data first with `python -m hotpath.publish site`.
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';

const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
export const sleep = ms => new Promise(done => setTimeout(done, ms));

/** Serve a folder and open it in a headless Chrome. `act` gets { run, shot, errors }. */
export async function withPage(root, { width, height, dark = false }, act) {
  const server = createServer((request, response) => {
    const name = normalize(new URL(request.url, 'http://x').pathname).replace(/^\/$/, '/index.html');
    try { const body = readFileSync(join(root, name)); response.writeHead(200, { 'content-type': TYPES[extname(name)] || 'text/plain' }); response.end(body); } catch { response.writeHead(404); response.end(); }
  });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  const profile = mkdtempSync(join(tmpdir(), 'hotpath-chrome-'));
  const chrome = spawn(CHROME, ['--headless=new', '--disable-gpu', '--hide-scrollbars', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
  try {
    const port = await new Promise((done, fail) => {
      let text = ''; const late = setTimeout(() => fail(new Error('Chrome did not start: ' + text)), 30000);
      chrome.stderr.on('data', part => { text += part; const found = text.match(/ws:\/\/127\.0\.0\.1:(\d+)/); if (found) { clearTimeout(late); done(found[1]); } });
    });
    const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page');
    const socket = new WebSocket(page.webSocketDebuggerUrl), waiting = new Map(), errors = []; let last = 0;
    await new Promise((done, fail) => { socket.onopen = done; socket.onerror = fail; });
    socket.onmessage = ({ data }) => {
      const m = JSON.parse(data);
      if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
      if (m.id) { const [done, fail] = waiting.get(m.id); waiting.delete(m.id); if (m.error) fail(new Error(m.error.message)); else done(m.result); }
    };
    const send = (method, params = {}) => new Promise((done, fail) => { waiting.set(++last, [done, fail]); socket.send(JSON.stringify({ id: last, method, params })); });
    const run = async code => { const r = await send('Runtime.evaluate', { expression: code, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || 'page error'); return r.result.value; };
    const shot = async (path, full = false) => writeFileSync(path, Buffer.from((await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: full, ...(full ? { clip: { x: 0, y: 0, width, height: await run('document.documentElement.scrollHeight'), scale: 1 } } : {}) })).data, 'base64'));
    await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width < 600 });
    await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: dark ? 'dark' : 'light' }] });
    await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/` });
    await sleep(2500);
    return await act({ run, shot, errors });
  } finally {
    const gone = new Promise(done => chrome.once('exit', done));
    chrome.kill(); await gone; server.close(); server.closeAllConnections();
    rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
}

const GIF = `
import sys
from pathlib import Path
from PIL import Image
frames = [Image.open(p).convert("RGB") for p in sorted(Path(sys.argv[1]).glob("*.png"))]
colours = frames[len(frames) // 2].quantize(48)
frames = [f.quantize(palette=colours, dither=Image.Dither.NONE) for f in frames]
frames[0].save(sys.argv[2], save_all=True, append_images=frames[1:], duration=140, loop=0, optimize=True)
`;

if (import.meta.main) {
  const folder = mkdtempSync(join(tmpdir(), 'hotpath-frames-')); let count = 0;
  await withPage('site', { width: 960, height: 660 }, async ({ run, shot }) => {
    const frame = async (repeat = 1) => { for (let i = 0; i < repeat; i++) await shot(join(folder, String(count++).padStart(4, '0') + '.png')); };
    const show = id => run(`document.querySelector('${id}').scrollIntoView({ block: 'start', behavior: 'instant' })`);
    await show('.controls');
    for (const kernel of ['K1', 'K2']) {
      await run(`document.getElementById('k-${kernel}').click()`); await frame(4);
      await run(`document.getElementById('play').click()`);
      for (let i = 0; i < 22; i++) { await frame(); await sleep(110); }
      await sleep(1200); await frame(8);
    }
    await show('#pack'); await frame(6);
    for (let i = 0; i <= 12; i++) { await run(`(() => { const w = document.getElementById('w1'); w.value = ${(-0.77 + i * 0.25).toFixed(2)}; w.oninput(); })()`); await frame(); }
    await frame(5);
    await run(`document.getElementById('outlier').click()`); await frame(12);
  });
  const done = spawnSync('uv', ['run', '--no-project', '--with', 'pillow==12.*', 'python', '-c', GIF, folder, 'docs/demo.gif'], { stdio: 'inherit' });
  rmSync(folder, { recursive: true, force: true });
  if (done.status) process.exit(done.status ?? 1);
  console.log(`${count} frames in docs/demo.gif`);
}
