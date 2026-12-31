'use strict';
// BabyLM-core — a real GPT-style transformer in dependency-free Node.js.
// Architecture: token+positional embeddings -> N blocks (multi-head causal
// self-attention + MLP, both with identity residuals) -> softmax head.
// Training: next-token cross-entropy, AdamW with grad clipping.

const fs = require('fs');

class GPT {
  // cfg: { V, D, H, CTX, M, LAYERS, LR }
  constructor(cfg){
    this.cfg = cfg;
    this.params = {}; this.grads = {}; this.adam = {};
    this.step = 0;
    const { V, D, CTX, M, LAYERS, H } = cfg;
    this.DH = D / H;
    this.T('tok', V, D, 0.18);
    this.T('pos', CTX, D, 0.12);
    for (let l = 0; l < LAYERS; l++){
      this.T(`Wq${l}`, D, D, 0.09); this.T(`bq${l}`, 1, D, 0);
      this.T(`Wk${l}`, D, D, 0.09); this.T(`bk${l}`, 1, D, 0);
      this.T(`Wv${l}`, D, D, 0.09); this.T(`bv${l}`, 1, D, 0);
      this.T(`Wo${l}`, D, D, 0.09); this.T(`bo${l}`, 1, D, 0);
      this.T(`W1${l}`, D, M, 0.11); this.T(`b1${l}`, 1, M, 0);
      this.T(`W2${l}`, D, M, 0.11); this.T(`b2${l}`, 1, D, 0);
    }
    this.T('Wout', V, D, 0.07); this.T('bout', 1, V, 0);
    this.tmp = new Float32Array(Math.max(D, M, V) + 1);
  }

  T(name, rows, cols, scale){
    const n = rows * cols;
    const w = new Float32Array(n);
    if (scale) for (let i = 0; i < n; i++) w[i] = gauss() * scale;
    this.params[name] = w;
    this.grads[name] = new Float32Array(n);
    this.adam[name] = { m: new Float32Array(n), v: new Float32Array(n) };
  }

  paramCount(){
    let n = 0;
    for (const k in this.params) n += this.params[k].length;
    return n;
  }

  // W[rows x cols] · x -> out  (x is dense here — no sparsity guards)
  mv(W, x, out, rows, cols){
    for (let r = 0; r < rows; r++){
      let s = 0; const off = r * cols;
      for (let c = 0; c < cols; c++) s += W[off + c] * x[c];
      out[r] = s;
    }
  }
  // W^T · x -> out (gradient routing)
  mvT(W, x, out, rows, cols){
    for (let c = 0; c < cols; c++){
      let s = 0;
      for (let r = 0; r < rows; r++) s += W[r * cols + c] * x[r];
      out[c] = s;
    }
  }

  forward(ids){
    const { V, D, H, CTX, M, LAYERS } = this.cfg, DH = this.DH;
    const act = { x0: [], q: [], k: [], v: [], att: [], attOut: [], proj: [], y1: [], mlp: [], relu: [], y2: [], p: [] };
    for (let l = 0; l < LAYERS; l++){ act.q.push([]); act.k.push([]); act.v.push([]); act.att.push([]); act.attOut.push([]); act.proj.push([]); act.y1.push([]); act.mlp.push([]); act.relu.push([]); act.y2.push([]); }
    for (let t = 0; t < CTX; t++){
      const x = new Float32Array(D);
      for (let d = 0; d < D; d++) x[d] = this.params.tok[ids[t] * D + d] + this.params.pos[t * D + d];
      act.x0.push(x);
    }
    let cur = act.x0;
    const scale = 1 / Math.sqrt(DH);
    for (let l = 0; l < LAYERS; l++){
      for (let t = 0; t < CTX; t++){
        const x = cur[t];
        const q = new Float32Array(D), k = new Float32Array(D), v = new Float32Array(D);
        this.mv(this.params[`Wq${l}`], x, this.tmp, D, D); for (let d = 0; d < D; d++) q[d] = this.tmp[d] + this.params[`bq${l}`][d];
        this.mv(this.params[`Wk${l}`], x, this.tmp, D, D); for (let d = 0; d < D; d++) k[d] = this.tmp[d] + this.params[`bk${l}`][d];
        this.mv(this.params[`Wv${l}`], x, this.tmp, D, D); for (let d = 0; d < D; d++) v[d] = this.tmp[d] + this.params[`bv${l}`][d];
        act.q[l].push(q); act.k[l].push(k); act.v[l].push(v);
      }
      for (let t = 0; t < CTX; t++){
        const Aall = [], out = new Float32Array(D);
        for (let h = 0; h < H; h++){
          const o = h * DH, scores = [];
          let mx = -Infinity;
          for (let s = 0; s <= t; s++){
            let dot = 0;
            for (let d = 0; d < DH; d++) dot += act.q[l][t][o + d] * act.k[l][s][o + d];
            dot *= scale; scores.push(dot); if (dot > mx) mx = dot;
          }
          let Z = 0;
          for (let s = 0; s < scores.length; s++){ scores[s] = Math.exp(scores[s] - mx); Z += scores[s]; }
          for (let s = 0; s < scores.length; s++) scores[s] /= Z;
          Aall.push(scores);
          for (let s = 0; s <= t; s++) for (let d = 0; d < DH; d++) out[o + d] += scores[s] * act.v[l][s][o + d];
        }
        act.att[l].push(Aall); act.attOut[l].push(out);
        const proj = new Float32Array(D);
        this.mv(this.params[`Wo${l}`], out, this.tmp, D, D);
        for (let d = 0; d < D; d++) proj[d] = this.tmp[d] + this.params[`bo${l}`][d];
        act.proj[l].push(proj);
      }
      for (let t = 0; t < CTX; t++){
        const y1 = new Float32Array(D), m = new Float32Array(M), a = new Float32Array(M), y2 = new Float32Array(D);
        for (let d = 0; d < D; d++) y1[d] = cur[t][d] + act.proj[l][t][d];
        this.mv(this.params[`W1${l}`], y1, this.tmp, M, D);
        for (let i = 0; i < M; i++){ m[i] = this.tmp[i] + this.params[`b1${l}`][i]; a[i] = m[i] > 0 ? m[i] : 0; }
        this.mv(this.params[`W2${l}`], a, this.tmp, D, M);
        for (let d = 0; d < D; d++) y2[d] = y1[d] + this.tmp[d] + this.params[`b2${l}`][d];
        act.y1[l].push(y1); act.mlp[l].push(m); act.relu[l].push(a); act.y2[l].push(y2);
      }
      cur = act.y2[l];
    }
    let loss = 0;
    for (let t = 0; t < CTX; t++){
      const logits = new Float32Array(V), p = new Float32Array(V);
      this.mv(this.params.Wout, cur[t], this.tmp, V, D);
      let mx = -Infinity;
      for (let i = 0; i < V; i++){ logits[i] = this.tmp[i] + this.params.bout[i]; if (logits[i] > mx) mx = logits[i]; }
      let Z = 0;
      for (let i = 0; i < V; i++){ p[i] = Math.exp(logits[i] - mx); Z += p[i]; }
      for (let i = 0; i < V; i++) p[i] /= Z;
      act.p.push(p);
      loss += -Math.log(Math.max(1e-9, p[ids[t + 1]]));
    }
    this.lastAct = act;
    return loss / CTX;
  }

  backward(ids){
    const { V, D, H, CTX, M, LAYERS } = this.cfg, DH = this.DH;
    const act = this.lastAct;
    const dCur = new Float32Array(CTX * D);
    for (let t = 0; t < CTX; t++){
      const p = act.p[t], target = ids[t + 1];
      const dl = new Float32Array(V);
      for (let i = 0; i < V; i++) dl[i] = p[i] - (i === target ? 1 : 0);
      const top = act.y2[LAYERS - 1][t];
      this.mvT(this.params.Wout, dl, this.tmp, V, D);
      for (let d = 0; d < D; d++) dCur[t * D + d] += this.tmp[d];
      const gW = this.grads.Wout, gB = this.grads.bout;
      for (let i = 0; i < V; i++){
        if (!dl[i]) continue;
        gB[i] += dl[i];
        for (let d = 0; d < D; d++) if (top[d]) gW[i * D + d] += dl[i] * top[d];
      }
    }
    const scale = 1 / Math.sqrt(DH);
    for (let l = LAYERS - 1; l >= 0; l--){
      const inputActs = l === 0 ? act.x0 : act.y2[l - 1];
      const dY2 = new Float32Array(CTX * D), dY1 = new Float32Array(CTX * D), dX = new Float32Array(CTX * D);
      for (let t = 0; t < CTX; t++){
        const off = t * D;
        for (let d = 0; d < D; d++) dY2[off + d] += dCur[off + d];
        const do2 = new Float32Array(D);
        for (let d = 0; d < D; d++) do2[d] = dY2[off + d];
        this.mvT(this.params[`W2${l}`], do2, this.tmp, D, M);
        const da = new Float32Array(M);
        for (let i = 0; i < M; i++) da[i] = act.mlp[l][t][i] > 0 ? this.tmp[i] : 0;
        this.mvT(this.params[`W1${l}`], da, this.tmp, M, D);
        for (let d = 0; d < D; d++){
          dY1[off + d] += this.tmp[d] + do2[d];   // MLP input + residual
          if (do2[d]){
            this.grads[`b2${l}`][d] += do2[d];
            const base = d * M, a = act.relu[l][t];
            for (let i = 0; i < M; i++) if (a[i]) this.grads[`W2${l}`][base + i] += do2[d] * a[i];
          }
        }
        for (let i = 0; i < M; i++){
          if (!da[i]) continue;
          this.grads[`b1${l}`][i] += da[i];
          const y1 = act.y1[l][t];
          for (let d = 0; d < D; d++) if (y1[d]) this.grads[`W1${l}`][i * D + d] += da[i] * y1[d];
        }
      }
      for (let t = 0; t < CTX; t++){
        const off = t * D;
        const dProj = new Float32Array(D);
        for (let d = 0; d < D; d++) dProj[d] = dY1[off + d];
        this.mvT(this.params[`Wo${l}`], dProj, this.tmp, D, D);
        const dAttOut = new Float32Array(D);
        for (let d = 0; d < D; d++){
          dAttOut[d] = this.tmp[d];
          dX[off + d] += dProj[d];                 // identity residual: y1 = x + attn(x)
        }
        for (let i = 0; i < D; i++){
          if (!dProj[i]) continue;
          this.grads[`bo${l}`][i] += dProj[i];
          for (let d = 0; d < D; d++) if (dAttOut[d]) this.grads[`Wo${l}`][i * D + d] += dProj[i] * dAttOut[d];
        }
        const dQ = new Float32Array(D), dK = new Float32Array(CTX * D), dV = new Float32Array(CTX * D);
        for (let h = 0; h < H; h++){
          const o = h * DH, A = act.att[l][t][h];
          for (let s = 0; s <= t; s++)
            for (let d = 0; d < DH; d++) if (dAttOut[o + d]) dV[s * D + o + d] += A[s] * dAttOut[o + d];
          for (let s = 0; s <= t; s++){
            let dA = 0, dotSum = 0;
            for (let d = 0; d < DH; d++) dA += dAttOut[o + d] * act.v[l][s][o + d];
            for (let s2 = 0; s2 <= t; s2++){
              let dA2 = 0;
              for (let d = 0; d < DH; d++) dA2 += dAttOut[o + d] * act.v[l][s2][o + d];
              dotSum += dA2 * A[s2];
            }
            const dSc = A[s] * (dA - dotSum) * scale;
            for (let d = 0; d < DH; d++){
              dQ[o + d] += dSc * act.k[l][s][o + d];
              dK[s * D + o + d] += dSc * act.q[l][t][o + d];
            }
          }
        }
        const x = inputActs[t];
        this.mvT(this.params[`Wq${l}`], dQ, this.tmp, D, D);
        for (let d = 0; d < D; d++) dX[off + d] += this.tmp[d];
        for (let d = 0; d < D; d++){
          if (dQ[d]){
            this.grads[`bq${l}`][d] += dQ[d];
            for (let c = 0; c < D; c++) if (x[c]) this.grads[`Wq${l}`][d * D + c] += dQ[d] * x[c];
          }
        }
        for (let s = 0; s < CTX; s++){
          const ko = s * D;
          const dkv = new Float32Array(D), dvv = new Float32Array(D);
          let anyK = false, anyV = false;
          for (let d = 0; d < D; d++){
            if (dK[ko + d]){ dkv[d] = dK[ko + d]; anyK = true; }
            if (dV[ko + d]){ dvv[d] = dV[ko + d]; anyV = true; }
          }
          const xs = inputActs[s];
          if (anyK){
            this.mvT(this.params[`Wk${l}`], dkv, this.tmp, D, D);
            for (let d = 0; d < D; d++) dX[s * D + d] += this.tmp[d];
            for (let d = 0; d < D; d++){
              if (dkv[d]){
                this.grads[`bk${l}`][d] += dkv[d];
                for (let c = 0; c < D; c++) if (xs[c]) this.grads[`Wk${l}`][d * D + c] += dkv[d] * xs[c];
              }
            }
          }
          if (anyV){
            this.mvT(this.params[`Wv${l}`], dvv, this.tmp, D, D);
            for (let d = 0; d < D; d++) dX[s * D + d] += this.tmp[d];
            for (let d = 0; d < D; d++){
              if (dvv[d]){
                this.grads[`bv${l}`][d] += dvv[d];
                for (let c = 0; c < D; c++) if (xs[c]) this.grads[`Wv${l}`][d * D + c] += dvv[d] * xs[c];
              }
            }
          }
        }
      }
      if (l === 0){
        for (let t = 0; t < CTX; t++){
          const id = ids[t];
          for (let d = 0; d < D; d++){
            this.grads.tok[id * D + d] += dX[t * D + d];
            this.grads.pos[t * D + d] += dX[t * D + d];
          }
        }
      } else {
        dCur.set(dX);
      }
    }
  }

  adamStep(){
    const { LR } = this.cfg, b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0.01;
    const t = ++this.step;
    for (const name in this.params){
      const P = this.params[name], G = this.grads[name], A = this.adam[name];
      let norm = 0;
      for (let i = 0; i < G.length; i++) norm += G[i] * G[i];
      norm = Math.sqrt(norm);
      const clip = norm > 5 ? 5 / norm : 1;
      const decay = /[W]/.test(name) ? wd : 0;   // decay matrices, not biases
      const c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
      for (let i = 0; i < P.length; i++){
        const g = G[i] * clip;
        A.m[i] = b1 * A.m[i] + (1 - b1) * g;
        A.v[i] = b2 * A.v[i] + (1 - b2) * g * g;
        P[i] -= LR * ((A.m[i] / c1) / (Math.sqrt(A.v[i] / c2) + eps) + decay * P[i]);
        G[i] = 0;
      }
    }
  }

  generate(data, charOf, promptIds, n, temp){
    const { CTX, V } = this.cfg;
    let ids = promptIds.slice(-CTX);
    while (ids.length < CTX) ids.unshift(charOf(' '));
    let out = '';
    for (let i = 0; i < n; i++){
      this.forward(ids.concat([ids[ids.length - 1]]));
      const p = this.lastAct.p[CTX - 1];
      const logits = new Float64Array(V);
      let mx = -Infinity;
      for (let j = 0; j < V; j++){ logits[j] = Math.log(Math.max(1e-9, p[j])); if (logits[j] > mx) mx = logits[j]; }
      let Z = 0;
      for (let j = 0; j < V; j++){ logits[j] = Math.exp((logits[j] - mx) / temp); Z += logits[j]; }
      let r = Math.random() * Z, next = V - 1;
      for (let j = 0; j < V; j++){ r -= logits[j]; if (r <= 0){ next = j; break; } }
      out += charOf(next);
      ids = ids.slice(1).concat([next]);
    }
    return out;
  }

  save(file, vocab){
    const obj = { cfg: this.cfg, step: this.step, params: {} };
    if (vocab) obj.vocab = vocab;               // char list: index i <-> vocab[i]
    for (const k in this.params) obj.params[k] = Buffer.from(this.params[k].buffer).toString('base64');
    fs.mkdirSync(require('path').dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(obj));
  }

  static load(file){
    const obj = JSON.parse(fs.readFileSync(file, 'utf8'));
    const m = new GPT(obj.cfg);
    m.step = obj.step || 0;
    m.vocab = obj.vocab || null;
    for (const k in obj.params){
      const buf = Buffer.from(obj.params[k], 'base64');
      m.params[k] = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    }
    return m;
  }
}

function gauss(){
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

module.exports = { GPT };
