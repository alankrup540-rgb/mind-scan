// Runs mathllm.bin (int8 "MLM1" file) in plain JavaScript. Adds switch-off and recording.
const CHARS = "\n =+-*/^.0123456789lngsqex";
function loadModel(buf) {
  const h = new Int32Array(buf.slice(4, 32)), [V, D, L, H, FF, BLOCK] = h; let o = 32;
  const f = n => { const a = new Float32Array(buf.slice(o, o + 4 * n)); o += 4 * n; return a; };
  const q = (r, c) => { const n = r * c, b = new Int8Array(buf, o, n); o += n + (4 - n % 4) % 4; const s = f(r), w = new Float32Array(n);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) w[i * c + j] = b[i * c + j] * s[i]; return w; };
  const m = { V, D, L, H, FF, BLOCK, hd: D / H, pos: f(BLOCK * D), tok: q(V, D), layers: [] };
  for (let l = 0; l < L; l++) m.layers.push({ n1: f(D), wq: q(D, D), wk: q(D, D), wv: q(D, D), wo: q(D, D), n2: f(D), w1: q(FF, D), w2: q(D, FF) });
  m.nf = f(D); return m;
}
function matvec(w, x, y, R, C) {
  for (let r = 0, p = 0; r < R; r++) { let a = 0, b = 0, c = 0, d = 0;
    for (let i = 0; i < C; i += 4, p += 4) { a += w[p] * x[i]; b += w[p + 1] * x[i + 1]; c += w[p + 2] * x[i + 2]; d += w[p + 3] * x[i + 3]; }
    y[r] = a + b + c + d; }
}
class Brain {
  constructor(m) { this.m = m; const { D, L, BLOCK, FF, V, H } = m; this.k = new Float32Array(L * BLOCK * D); this.v = new Float32Array(L * BLOCK * D);
    this.x = new Float32Array(D); this.h = new Float32Array(D); this.q = new Float32Array(D); this.t = new Float32Array(D); this.a = new Float32Array(D); this.o = new Float32Array(D);
    this.f = new Float32Array(FF); this.lo = new Float32Array(V); this.headCut = new Uint8Array(L * H); this.neuCut = new Uint8Array(L * FF); this.pos = 0; }
  reset() { this.pos = 0; }
  norm(w) { const { x, h } = this, D = x.length; let s = 0; for (let i = 0; i < D; i++) s += x[i] * x[i]; s = 1 / Math.sqrt(s / D + 1e-5); for (let i = 0; i < D; i++) h[i] = x[i] * s * w[i]; }
  best() { let b = 0; for (let i = 1; i < this.m.V - 1; i++) if (this.lo[i] > this.lo[b]) b = i; return b; }
  // Reads one character. With rec, stores what every neuron and head did, and each layer's best guess so far.
  step(tok, rec) {
    const { m, x, h, q, t, a, o, f, k, v } = this, { D, L, H, FF, BLOCK, V, hd } = m, p = this.pos++, rt = Math.sqrt(hd);
    for (let i = 0; i < D; i++) x[i] = m.tok[tok * D + i] + m.pos[p * D + i];
    for (let l = 0; l < L; l++) { const Y = m.layers[l], base = l * BLOCK * D;
      this.norm(Y.n1); matvec(Y.wq, h, q, D, D); matvec(Y.wk, h, t, D, D); k.set(t, base + p * D); matvec(Y.wv, h, t, D, D); v.set(t, base + p * D);
      a.fill(0);
      for (let e = 0; e < H; e++) { if (this.headCut[l * H + e]) continue; const s = new Float32Array(p + 1), z = e * hd; let mx = -1e30, sum = 0;
        for (let j = 0; j <= p; j++) { let c = 0; const g = base + j * D + z; for (let i = 0; i < hd; i++) c += q[z + i] * k[g + i]; s[j] = c / rt; if (s[j] > mx) mx = s[j]; }
        for (let j = 0; j <= p; j++) sum += s[j] = Math.exp(s[j] - mx);
        let n = 0; for (let j = 0; j <= p; j++) { s[j] /= sum; const g = base + j * D + z; for (let i = 0; i < hd; i++) a[z + i] += s[j] * v[g + i]; }
        if (rec) { for (let i = 0; i < hd; i++) n += a[z + i] ** 2; rec.head[l * H + e] = Math.sqrt(n); rec.att[l * H + e] = s; } }
      matvec(Y.wo, a, o, D, D); for (let i = 0; i < D; i++) x[i] += o[i];
      this.norm(Y.n2); matvec(Y.w1, h, f, FF, D); for (let i = 0; i < FF; i++) if (f[i] < 0 || this.neuCut[l * FF + i]) f[i] = 0;
      if (rec) rec.neu.set(f, l * FF);
      matvec(Y.w2, f, o, D, FF); for (let i = 0; i < D; i++) x[i] += o[i];
      if (rec && l < L - 1) { this.norm(m.nf); matvec(m.tok, h, this.lo, V, D); rec.guess.push(CHARS[this.best()]); } }
    this.norm(m.nf); matvec(m.tok, h, this.lo, V, D); const b = this.best();
    if (rec) { let s = 0; for (let i = 0; i < V - 1; i++) s += Math.exp(this.lo[i] - this.lo[b]); rec.sure = 1 / s; rec.guess.push(CHARS[b]); rec.out = CHARS[b]; }
    return b;
  }
  ask(prompt) { this.reset(); let n = 0, s = ""; for (const c of prompt) n = this.step(CHARS.indexOf(c)); while (n && this.pos < this.m.BLOCK - 1) { s += CHARS[n]; n = this.step(n); } return s; }
  // Exam mark: true if the full answer is exactly right. Stops at the first wrong character.
  check(prompt, ans) { this.reset(); let n = 0; for (const c of prompt) n = this.step(CHARS.indexOf(c)); for (const c of ans + "\n") { const w = CHARS.indexOf(c); if (n !== w) return false; if (w) n = this.step(w); } return true; }
}
const backwards = p => /^\d+[+*-]\d+=$/.test(p);
const unrev = s => (s[0] === "-" ? "-" : "") + [...s.replace("-", "")].reverse().join("");
if (typeof module !== "undefined") module.exports = { loadModel, Brain, CHARS, backwards, unrev };
