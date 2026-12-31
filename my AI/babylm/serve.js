#!/usr/bin/env node
'use strict';
// BabyLM playground — serve a trained checkpoint to the browser.
//   node serve.js                          # loads checkpoints/babylm.json
//   node serve.js --ckpt other.json --port 8123
// Open http://localhost:8123 and the trained model writes for you, live.

const http = require('http');
const fs = require('fs');
const path = require('path');
const url = require('url');
const { GPT } = require('./model');

const args = process.argv.slice(2);
const arg = (n, d) => { const i = args.indexOf('--' + n); return i !== -1 && args[i + 1] !== undefined ? args[i + 1] : d; };

const CKPT = arg('ckpt', 'checkpoints/babylm.json');
const PORT = parseInt(arg('port', '8123'), 10);

const model = GPT.load(CKPT);
if (!model.vocab) throw new Error('checkpoint has no vocab — retrain with the fixed save()');
const charOf = i => model.vocab[i] ?? ' ';
const indexOf = c => { const i = model.vocab.indexOf(c); return i === -1 ? model.vocab.indexOf(' ') : i; };

console.log(`🧠 loaded ${CKPT} · ${model.paramCount().toLocaleString()} params · step ${model.step}`);

const PAGE = `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BabyLM playground</title>
<style>
  :root{--bg:#0b0e14;--card:#11151d;--border:#1e2633;--text:#dbe4f0;--muted:#7d8aa0;--accent:#4da3ff;--gold:#ffd166;--green:#7ee787}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);font-family:ui-sans-serif,system-ui,sans-serif;min-height:100vh;display:flex;align-items:center;justify-content:center}
  main{max-width:720px;width:100%;padding:24px}
  h1{font-size:26px;letter-spacing:1px;margin:0 0 4px;background:linear-gradient(90deg,var(--accent),var(--green));-webkit-background-clip:text;background-clip:text;color:transparent}
  .sub{color:var(--muted);font-size:13px;margin:0 0 16px}
  .card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:16px}
  .row{display:flex;gap:8px;margin-bottom:10px}
  input,button{background:#0d1119;border:1px solid var(--border);border-radius:9px;color:var(--text);padding:10px 12px;font-size:14px}
  input{flex:1}
  button{cursor:pointer}
  button:hover{border-color:var(--accent)}
  #go{border-color:rgba(126,231,135,.5);color:var(--green);font-weight:700}
  #out{font-family:Georgia,serif;font-size:15.5px;line-height:1.65;min-height:120px;white-space:pre-wrap;word-break:break-word;background:#0d1119;border:1px solid var(--border);border-radius:10px;padding:12px}
  .meta{color:var(--muted);font-size:12px;margin-top:10px}
  .meta b{color:var(--gold)}
</style></head>
<body><main>
  <h1>BabyLM playground</h1>
  <p class="sub">Your CLI-trained model, served live. The weights you grew in the terminal now write in the browser.</p>
  <div class="card">
    <div class="row">
      <input id="prompt" value="first citizen:" placeholder="Seed text…">
      <input id="n" value="300" title="characters to generate" style="max-width:80px">
      <button id="go">✍️ Write</button>
    </div>
    <div class="row">
      <span style="font-size:12px;color:var(--muted)">creativity</span>
      <input type="range" id="temp" min="0.3" max="1.5" step="0.05" value="0.8" style="flex:1">
      <b id="tv" style="min-width:34px;text-align:right">0.80</b>
    </div>
    <div id="out">Press ✍️ Write and the model continues your seed.</div>
    <div class="meta">Loaded checkpoint: <b>__META__</b></div>
  </div>
<script>
  const $ = id => document.getElementById(id);
  $('temp').oninput = () => $('tv').textContent = parseFloat($('temp').value).toFixed(2);
  $('go').onclick = async () => {
    $('go').disabled = true; $('go').textContent = 'Thinking…';
    $('out').textContent = '';
    try {
      const r = await fetch('/api/generate', { method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ prompt: $('prompt').value, n: parseInt($('n').value)||300, temp: parseFloat($('temp').value) }) });
      const j = await r.json();
      if (j.error) $('out').textContent = '⚠️ ' + j.error;
      else $('out').textContent = $('prompt').value + j.text;
    } catch (e){ $('out').textContent = '⚠️ ' + e.message; }
    $('go').disabled = false; $('go').textContent = '✍️ Write';
  };
</script>
</main></body></html>`.replace('__META__', `${CKPT} · step ${model.step} · ${model.paramCount().toLocaleString()} params`);

const server = http.createServer((req, res) => {
  const u = url.parse(req.url, true);
  if (req.method === 'GET' && (u.pathname === '/' || u.pathname === '/index.html')){
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(PAGE);
    return;
  }
  if (req.method === 'POST' && u.pathname === '/api/generate'){
    let body = '';
    req.on('data', c => body += c);
    req.on('end', () => {
      try {
        const { prompt = '', n = 300, temp = 0.8 } = JSON.parse(body);
        const ids = [...String(prompt).toLowerCase().slice(-model.cfg.CTX)].map(indexOf);
        const text = model.generate(null, charOf, ids, Math.min(2000, Math.max(10, n)), Math.max(0.1, Math.min(2, temp)));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ text }));
      } catch (e){
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: e.message }));
      }
    });
    return;
  }
  res.writeHead(404); res.end('not found');
});

server.listen(PORT, () => console.log(`🌐 playground → http://localhost:${PORT}`));
