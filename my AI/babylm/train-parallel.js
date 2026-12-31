#!/usr/bin/env node
'use strict';
// BabyLM parallel trainer — data-parallel gradient computation across CPU cores.
// Each worker thread processes one training sequence per step; the main thread
// sums gradients and applies the optimizer (same pattern as real ML frameworks).
//
//   node train-parallel.js                       # Tiny Shakespeare, auto cores
//   node train-parallel.js --steps 20000 --workers 6
//   node train-parallel.js --resume checkpoints/babylm.json

const fs = require('fs');
const os = require('os');
const path = require('path');
const { Worker } = require('worker_threads');
const { GPT } = require('./model');

const args = process.argv.slice(2);
const arg = (name, def) => {
  const i = args.indexOf('--' + name);
  return i !== -1 && args[i + 1] !== undefined ? args[i + 1] : def;
};

const SIZE = arg('size', 's');
const STEPS = parseInt(arg('steps', '8000'), 10);
const DATA = arg('data', null);
const RESUME = arg('resume', null);
const OUT = arg('out', 'checkpoints/babylm.json');
const LR = parseFloat(arg('lr', '3e-3'));
const LOG_EVERY = parseInt(arg('log', '200'), 10);
const VAL_EVERY = parseInt(arg('val', '2000'), 10);
const WORKERS = Math.max(1, Math.min(parseInt(arg('workers', String(Math.min(os.cpus().length - 1, 8))), 10), 12));

const CFG = SIZE === 'm'
  ? { D: 64, H: 4, CTX: 48, M: 160, LAYERS: 3 }
  : { D: 48, H: 2, CTX: 32, M: 128, LAYERS: 2 };
const BATCH = WORKERS;   // one sequence per worker per step

const fmt = n => n.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');

async function getData(){
  if (DATA) return { text: fs.readFileSync(DATA, 'utf8'), label: DATA };
  console.log('⬇  downloading Tiny Shakespeare (1.1 MB, real)…');
  const r = await fetch('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt');
  if (!r.ok) throw new Error('download failed: ' + r.status);
  return { text: await r.text(), label: 'Tiny Shakespeare' };
}

function prep(text){
  const clean = text.toLowerCase().replace(/[^a-z' \n]/g, ' ').replace(/\n+/g, '\n').replace(/ +/g, ' ').trim();
  const vocab = [...new Set(clean)].sort();
  const idx = new Map(vocab.map((c, i) => [c, i]));
  const codes = [...clean].map(c => idx.get(c));
  const cut = Math.floor(codes.length * 0.97);
  return { vocab, train: codes.slice(0, cut), val: codes.slice(cut) };
}

function sample(codes, CTX){
  const s = Math.floor(Math.random() * (codes.length - CTX - 1));
  const seq = [];
  for (let t = 0; t <= CTX; t++) seq.push(codes[s + t]);
  return seq;
}

function makeWorker(cfg){
  return new Promise((resolve, reject) => {
    const w = new Worker(path.join(__dirname, 'worker.js'));
    w.once('message', m => m.type === 'ready' ? resolve(w) : reject(new Error('bad worker init')));
    w.on('error', reject);
    w.postMessage({ type: 'init', cfg });
  });
}

// ship params, compute grads for one sequence, receive grads back
function stepOn(worker, params, seq){
  return new Promise(resolve => {
    const onGrad = m => {
      if (m.type === 'grad'){ worker.off('message', onGrad); resolve(m.grads); }
    };
    worker.on('message', onGrad);
    worker.postMessage({ type: 'step', params, seq });
  });
}

(async () => {
  const { text, label } = await getData();
  const { vocab, train, val } = prep(text);
  const cfg = { ...CFG, V: vocab.length, LR };

  const model = RESUME ? GPT.load(RESUME) : new GPT(cfg);
  const charOf = i => vocab[i] ?? ' ';

  console.log(`✅ ${label}: ${fmt(train.length)} train chars · vocab ${vocab.length}`);
  console.log(`🧠 ${fmt(model.paramCount())} params · D=${cfg.D} heads=${cfg.H} ctx=${cfg.CTX} layers=${cfg.LAYERS}`);
  console.log(`⚡ ${WORKERS} worker threads · batch ${BATCH} · target ${fmt(STEPS)} steps\n`);

  const workers = [];
  for (let i = 0; i < WORKERS; i++) workers.push(await makeWorker(cfg));

  const t0 = Date.now();
  let bestVal = Infinity;

  for (let n = 0; n < STEPS; n++){
    const paramsPlain = {};
    for (const k in model.params) paramsPlain[k] = model.params[k];
    const seqs = [];
    for (let b = 0; b < BATCH; b++) seqs.push(sample(train, cfg.CTX));

    const gradSets = await Promise.all(workers.map((w, i) => stepOn(w, paramsPlain, seqs[i])));

    // sum gradients from all workers
    for (const k in model.grads){
      const G = model.grads[k];
      G.fill(0);
      for (const gs of gradSets){
        const g = gs[k];
        for (let i = 0; i < G.length; i++) G[i] += g[i];
      }
    }
    model.adamStep();

    if ((n + 1) % LOG_EVERY === 0 || n === 0){
      const secs = (Date.now() - t0) / 1000;
      const sps = fmt(Math.round((n + 1) * BATCH * cfg.CTX / secs));
      let trainLoss = 0;
      for (const seq of seqs) trainLoss += model.forward(seq);
      console.log(`step ${String(n + 1).padStart(6)} · loss ${(trainLoss / BATCH).toFixed(3)} · ${sps} chars/s`);
    }
    if ((n + 1) % VAL_EVERY === 0){
      let sum = 0;
      for (let b = 0; b < 8; b++) sum += model.forward(sample(val, cfg.CTX));
      const vl = sum / 8;
      const mark = vl < bestVal ? '  ← new best, checkpointing' : '';
      if (vl < bestVal){ bestVal = vl; model.save(OUT, vocab); }
      console.log(`   📊 validation loss ${vl.toFixed(3)} (best ${bestVal.toFixed(3)})${mark}`);
    }
  }

  model.save(OUT, vocab);
  console.log(`\n💾 saved ${OUT} (step ${model.step})`);

  const ids = [...'first citizen:'].map(c => vocab.indexOf(c) === -1 ? vocab.indexOf(' ') : vocab.indexOf(c));
  console.log('\n— sample from the trained model —');
  console.log('first citizen:' + model.generate(null, charOf, ids, 300, 0.8));

  for (const w of workers) await w.terminate();
})().catch(e => { console.error('❌', e.message); process.exit(1); });
