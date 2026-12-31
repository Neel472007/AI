#!/usr/bin/env node
'use strict';
// BabyLM trainer — real data, real checkpoints, real progress logs.
//   node train.js                    # train on Tiny Shakespeare (downloads it)
//   node train.js --data my.txt      # train on your own file
//   node train.js --steps 20000 --size m
//   node train.js --resume checkpoints/babylm.json

const fs = require('fs');
const { GPT } = require('./model');

// ---------- tiny arg parser ----------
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
const VAL_EVERY = parseInt(arg('val', '1000'), 10);

const CFG = SIZE === 'm'
  ? { D: 64, H: 4, CTX: 48, M: 160, LAYERS: 3 }
  : { D: 48, H: 2, CTX: 32, M: 128, LAYERS: 2 };

const fmt = n => n.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');

// ---------- data ----------
async function getData(){
  if (DATA){
    const text = fs.readFileSync(DATA, 'utf8');
    return { text, label: DATA };
  }
  const url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt';
  console.log('⬇  downloading Tiny Shakespeare (1.1 MB, real)…');
  const r = await fetch(url);
  if (!r.ok) throw new Error('download failed: ' + r.status);
  return { text: await r.text(), label: 'Tiny Shakespeare' };
}

function prep(text){
  const clean = text.toLowerCase().replace(/[^a-z' \n]/g, ' ').replace(/\n+/g, '\n').replace(/ +/g, ' ').trim();
  const vocab = [...new Set(clean)].sort();
  const idx = new Map(vocab.map((c, i) => [c, i]));
  const codes = [...clean].map(c => idx.get(c));
  const cut = Math.floor(codes.length * 0.97);       // 3% held out for validation
  return { vocab, codes, train: codes.slice(0, cut), val: codes.slice(cut) };
}

function sample(codes, CTX){
  const s = Math.floor(Math.random() * (codes.length - CTX - 1));
  const seq = [];
  for (let t = 0; t <= CTX; t++) seq.push(codes[s + t]);
  return seq;
}

function valLoss(model, codes, batches){
  let sum = 0;
  for (let b = 0; b < batches; b++) sum += model.forward(sample(codes, model.cfg.CTX));
  return sum / batches;
}

// ---------- main ----------
(async () => {
  const { text, label } = await getData();
  const { vocab, train, val } = prep(text);
  if (train.length < CFG.CTX + 2) throw new Error('data too small');
  console.log(`✅ ${label}: ${fmt(train.length)} train chars, ${fmt(val.length)} val chars, vocab ${vocab.length}`);

  const cfg = { ...CFG, V: vocab.length, LR };
  const model = RESUME ? GPT.load(RESUME) : new GPT(cfg);
  if (RESUME) console.log(`↩  resumed from ${RESUME} at step ${model.step}`);
  console.log(`🧠 model: ${fmt(model.paramCount())} params · D=${cfg.D} heads=${cfg.H} ctx=${cfg.CTX} MLP=${cfg.M} layers=${cfg.LAYERS}`);
  console.log(`🎯 target: ${fmt(STEPS)} steps · lr ${LR}\n`);

  const charOf = i => vocab[i] ?? ' ';
  const t0 = Date.now();
  let bestVal = Infinity;

  for (let n = 0; n < STEPS; n++){
    const batch = [];
    for (let b = 0; b < 4; b++) batch.push(sample(train, cfg.CTX));
    let loss = 0;
    for (const seq of batch){ loss += model.forward(seq); model.backward(seq); }
    model.adamStep();

    if ((n + 1) % LOG_EVERY === 0 || n === 0){
      const secs = (Date.now() - t0) / 1000;
      const sps = fmt(Math.round((n + 1) * 4 * cfg.CTX / secs));
      console.log(`step ${String(n + 1).padStart(6)} · loss ${(loss / 4).toFixed(3)} · ${sps} chars/s`);
    }
    if ((n + 1) % VAL_EVERY === 0){
      const vl = valLoss(model, val, 8);
      const mark = vl < bestVal ? '  ← new best, checkpointing' : '';
      if (vl < bestVal){ bestVal = vl; model.save(OUT, vocab); }
      console.log(`   📊 validation loss ${vl.toFixed(3)} (best ${bestVal.toFixed(3)})${mark}`);
    }
  }

  model.save(OUT, vocab);
  console.log(`\n💾 saved ${OUT} (step ${model.step})`);

  // final sample
  const prompt = 'first citizen:';
  const ids = [...prompt].map(c => { const i = vocab.indexOf(c); return i === -1 ? vocab.indexOf(' ') : i; });
  const sampleText = model.generate(null, charOf, ids, 300, 0.8);
  console.log('\n— sample from the trained model —');
  console.log(prompt + sampleText);
})().catch(e => { console.error('❌', e.message); process.exit(1); });
