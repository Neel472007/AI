'use strict';
// BabyLM worker — computes gradients for one training sequence per step.
// The main thread ships the current params; this worker returns gradients.
const { parentPort } = require('worker_threads');
const { GPT } = require('./model');

let model = null;

parentPort.on('message', m => {
  if (m.type === 'init'){
    model = new GPT(m.cfg);
    parentPort.postMessage({ type: 'ready' });
    return;
  }
  if (m.type === 'step'){
    for (const k in m.params) model.params[k].set(m.params[k]);
    for (const k in model.grads) model.grads[k].fill(0);
    model.forward(m.seq);
    model.backward(m.seq);
    parentPort.postMessage({ type: 'grad', grads: model.grads });
  }
});
