"""Brain experiments on the trained math model (weights in ../model).

  python tools/study.py

1. Switch off each of the 56 attention heads, one at a time, and score every skill.
2. For each skill, rank neurons by how much that skill relies on them MORE than the other skills do
   (picking set), then delete the top K and score on NEW questions (test set). Random neurons = control.
"""
import json, os, random, struct, sys, time
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); LAB = os.path.join(HERE, "..", "model"); sys.path.insert(0, LAB)
from common import PAD, enc, kind_of, make_sample
from model import Net, rms



def read_bin(path):
    """mathllm.bin (int8 weights plus one scale per row) -> normal torch weights."""
    b = open(path, "rb").read(); V, d, layers, heads, ff, block, _ = struct.unpack("<7i", b[4:32]); o = 32; sd = {}
    def flt(*shape):
        nonlocal o; n = int(np.prod(shape)); a = np.frombuffer(b, "<f4", n, o); o += 4 * n; return torch.tensor(a.reshape(shape))
    def quant(r, c):
        nonlocal o; q = torch.tensor(np.frombuffer(b, np.int8, r * c, o).reshape(r, c)).float(); o += r * c + (-r * c) % 4; return q * flt(r)[:, None]
    sd["pos"] = flt(block, d); sd["tok.weight"] = quant(V, d)
    for i in range(layers):
        p = f"layers.{i}."; sd[p + "n1"] = flt(d)
        for n in ("wq", "wk", "wv", "wo"): sd[p + n + ".weight"] = quant(d, d)
        sd[p + "n2"] = flt(d); sd[p + "w1.weight"] = quant(ff, d); sd[p + "w2.weight"] = quant(d, ff)
    sd["nf"] = flt(d); return dict(d=d, layers=layers, heads=heads, ff=ff), sd


cfg, weights = read_bin(os.path.join(LAB, "mathllm.bin"))
net = Net(**cfg); net.load_state_dict(weights); net.eval()
for p in net.parameters(): p.requires_grad_(False)
NL, NH, FF = cfg["layers"], cfg["heads"], cfg["ff"]
KINDS = ["+", "-", "*", "div", "sq", "ln", "lg", "lb", "ex", "a^x", "lin"]
NAMES = ["add", "subtr", "times", "divide", "root", "ln", "log10", "log b", "e^x", "b^x=n", "solve x"]
LIVE = os.path.join(HERE, "..", "results")


def questions(seed, per, avoid=()):
    r, out, seen = random.Random(seed), {k: [] for k in KINDS}, set(avoid)
    while any(len(v) < per for v in out.values()):
        p, a = make_sample(r); k = kind_of(p)
        if len(out[k]) < per and p not in seen and len(p) + len(a) <= 41: seen.add(p); out[k].append((p, a))
    return out, seen


def batch(qs):
    rows = [(enc(p + a), len(p), KINDS.index(k)) for k in KINDS for p, a in qs[k]]
    T = max(len(i) for i, _, _ in rows) - 1
    X = torch.full((len(rows), T), PAD); Y = X.clone(); M = torch.zeros(len(rows), T, dtype=torch.bool)
    for n, (i, pl, _) in enumerate(rows):
        L = len(i) - 1; X[n, :L] = torch.tensor(i[:-1]); Y[n, :L] = torch.tensor(i[1:]); M[n, pl - 1:L] = True
    return X, Y, M, torch.tensor([k for _, _, k in rows])


def run(X, head=None, nmask=None, acts=None, heads=()):
    B, T = X.shape; x = net.tok(X) + net.pos[:T]; hd = net.d // NH
    for l, L in enumerate(net.layers):
        h = rms(x, L.n1); q, k, v = (f(h).view(B, T, NH, hd).transpose(1, 2) for f in (L.wq, L.wk, L.wv))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if head and head[0] == l: a = a.clone(); a[:, head[1]] = 0
        for hl, hh in heads:
            if hl == l: a = a.clone(); a[:, hh] = 0
        x = x + L.wo(a.transpose(1, 2).reshape(B, T, net.d))
        f = F.relu(L.w1(rms(x, L.n2)))
        if nmask is not None: f = f * nmask[l]
        if acts is not None: f.requires_grad_(True); f.retain_grad(); acts.append(f)
        x = x + L.w2(f)
    return rms(x, net.nf) @ net.tok.weight.T


def score(b, **kw):
    """Exact-answer accuracy per skill. Right at every character given the right start == greedy answer is right."""
    X, Y, M, K = b
    with torch.no_grad(): ok = ((run(X, **kw)[..., :PAD].argmax(-1) == Y) | ~M).all(1).float()
    return [round(ok[K == i].mean().item(), 4) for i in range(len(KINDS))]


def save(name, o):
    f = os.path.join(LIVE, name); json.dump(o, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)


if __name__ == "__main__":
    t0 = time.time()
    pick, seen = questions(1, 60); test, _ = questions(2, 100, seen)
    bp, bt = batch(pick), batch(test)
    base = score(bt); print("base", dict(zip(KINDS, base)), flush=True)
    scan = dict(rows=NL * NH, heads=NH, kinds=KINDS, names=NAMES, base=base, drop=[])
    for l in range(NL):
        for h in range(NH):
            s = score(bt, head=(l, h)); scan["drop"].append([round((b - a) / max(b, .01), 4) for a, b in zip(s, base)]); save("scan.json", scan)
    print("heads done", round(time.time() - t0), flush=True)
    # attribution: activation * gradient of the answer loss, averaged per skill
    X, Y, M, K = bp; acts = []
    with torch.enable_grad():
        lo = run(X, acts=acts); loss = (F.cross_entropy(lo.reshape(-1, lo.size(-1)), Y.reshape(-1), reduction="none") * M.reshape(-1)).sum(); loss.backward()
    imp = torch.stack([(-(a.grad * a)).detach().sum(1) for a in acts], 1)          # question, layer, neuron: loss rise if removed
    per = torch.stack([imp[K == i].mean(0) for i in range(len(KINDS))]).reshape(len(KINDS), -1)
    res = {}
    r = torch.Generator().manual_seed(0)
    for i, k in enumerate(KINDS):
        others = per[[j for j in range(len(KINDS)) if j != i]].clamp(min=0).max(0).values
        order = (per[i] - 1.5 * others).argsort(descending=True); res[k] = {"order": order[:512].tolist(), "curve": []}
        for n in (5, 10, 20, 40, 80, 160, 320):
            m = torch.ones(NL * FF); m[order[:n]] = 0; s = score(bt, nmask=m.view(NL, FF))
            m = torch.ones(NL * FF); m[torch.randperm(NL * FF, generator=r)[:n]] = 0; c = score(bt, nmask=m.view(NL, FF))
            res[k]["curve"].append(dict(n=n, acc=s, control=c))
            print(f"{k:4} cut {n:3}: self {s[i]:.2f}/{base[i]:.2f}  others {sum(s[j]/base[j] for j in range(11) if j!=i)/10:.2f}  random-cut self {c[i]:.2f}", flush=True)
    save("study.json", dict(kinds=KINDS, names=NAMES, base=base, neurons=res, cfg=cfg))
    print("secs", round(time.time() - t0))
