# BabyLM-core — a real GPT in dependency-free Node.js

Same architecture as GPT (token+positional embeddings → causal multi-head
self-attention + MLP blocks with residuals → softmax head), trained by AdamW
with gradient clipping on next-token prediction. No ML libraries — every
forward and backward pass is hand-written, ~700 lines.

## Quick start

```bash
node train.js                          # train on real Tiny Shakespeare (auto-downloads 1.1 MB)
node train.js --data mybook.txt        # train on any .txt you own
node train-parallel.js                 # same, but uses all CPU cores (~3-4x faster)
node train-parallel.js --resume checkpoints/babylm.json --steps 20000
```

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--size s\|m` | `s` | Small (48K params, fast) or Medium (72K, 4 heads, 3 layers) |
| `--steps N` | `8000` | Training steps (1 step = 1 batch of 4 sequences × 32 chars) |
| `--lr X` | `3e-3` | Learning rate |
| `--workers N` | cores−1 | Parallel gradient workers (train-parallel.js only) |
| `--resume FILE` | — | Continue training from a checkpoint |
| `--out FILE` | `checkpoints/babylm.json` | Where checkpoints are saved |

## What "trained well" looks like

- Loss ~3.4 = random noise · ~2.5 = words emerging · ~2.0 = grammar · ~1.5 = style
- **Validation loss ≤ training loss** means the model generalizes (not memorizing)
- Checkpoints are saved automatically whenever validation improves

## Files

- `model.js` — the GPT class: forward, hand-derived backward, AdamW, generate, save/load
- `worker.js` — gradient worker thread (one training sequence per message)
- `train.js` — single-threaded trainer CLI
- `train-parallel.js` — data-parallel trainer (workers compute gradients, main thread reduces)
- `../llm.html` — the same architecture training live in the browser

## The honest ceiling

This file trains a ~50–100K parameter model on ~1 MB of text. Frontier LLMs are
~1T parameters on ~50 TB of text — the *identical math*, a million times bigger.
The gap is compute and data, not ideas.
