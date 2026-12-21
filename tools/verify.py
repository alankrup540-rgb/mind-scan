"""Independent check of the "switch parts off" claims about the int8 math model.

Reads model/mathllm.bin directly and runs its own batched forward pass.
    python tools/verify.py

Heads and layers are 1-based, neuron numbers are 0-based (same as the claims).
A question counts as right only if every answer character, including the final newline, is the top pick
(teacher forcing; equivalent to the greedy answer matching exactly).
"""
import random
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
MATH = Path(__file__).resolve().parents[1] / "model"
sys.path.insert(0, str(MATH))
from common import PAD, enc, kind_of, make_sample  # noqa: E402

torch.set_num_threads(4)
SEED, PER_TYPE, BATCH = 777, 200, 100
TYPES = ["+", "-", "*", "sq", "ln", "lg", "ex", "lin", "div", "lb", "a^x"]


def load(path):
    buf = path.read_bytes()
    assert buf[:4] == b"MLM1"
    V, D, NL, NH, FF, BLK, _ = struct.unpack_from("<7i", buf, 4)
    off = 32

    def floats(*shape):
        nonlocal off
        n = int(np.prod(shape))
        a = np.frombuffer(buf, "<f4", n, off).reshape(shape)
        off += 4 * n
        return torch.from_numpy(a.copy())

    def quant(rows, cols):
        nonlocal off
        q = np.frombuffer(buf, np.int8, rows * cols, off).reshape(rows, cols)
        off += (rows * cols + 3) // 4 * 4
        scale = floats(rows)
        return torch.from_numpy(q.astype(np.float32)) * scale[:, None]

    m = {"D": D, "NL": NL, "NH": NH, "FF": FF, "pos": floats(BLK, D), "tok": quant(V, D), "layers": []}
    for _ in range(NL):
        L = {"n1": floats(D)}
        for k in ("wq", "wk", "wv", "wo"):
            L[k] = quant(D, D)
        L["n2"] = floats(D)
        L["w1"] = quant(FF, D)
        L["w2"] = quant(D, FF)
        m["layers"].append(L)
    m["nf"] = floats(D)
    assert off == len(buf), (off, len(buf))
    return m


def norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w


def forward(m, ids, heads=(), neurons=()):
    """ids: (B, T). heads: (layer, head) 1-based. neurons: (layer 1-based, neuron 0-based)."""
    B, T = ids.shape
    D, H = m["D"], m["NH"]
    hd = D // H
    x = m["tok"][ids] + m["pos"][:T]
    for li, L in enumerate(m["layers"], 1):
        h = norm(x, L["n1"])
        q, k, v = ((h @ L[n].T).view(B, T, H, hd).transpose(1, 2) for n in ("wq", "wk", "wv"))
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        for layer, head in heads:
            if layer == li:
                a[:, head - 1] = 0
        x = x + a.transpose(1, 2).reshape(B, T, D) @ L["wo"].T
        f = torch.relu(norm(x, L["n2"]) @ L["w1"].T)
        off = [n for layer, n in neurons if layer == li]
        if off:
            f[..., off] = 0
        x = x + f @ L["w2"].T
    return norm(x, m["nf"]) @ m["tok"].T


def make_sets():
    r = random.Random(SEED)
    got = {t: {} for t in TYPES}
    while any(len(v) < PER_TYPE for v in got.values()):
        p, a = make_sample(r)
        d = got[kind_of(p)]
        if len(d) < PER_TYPE:
            d[p] = a
    sets = {}
    for t, d in got.items():
        rows = [(enc(p), enc(a)) for p, a in d.items()]
        batches = []
        for i in range(0, len(rows), BATCH):
            chunk = rows[i:i + BATCH]
            T = max(len(p) + len(a) for p, a in chunk) - 1
            ids = torch.full((len(chunk), T), PAD)      # right padding is invisible to causal attention
            tgt = torch.zeros((len(chunk), T), dtype=torch.long)
            mask = torch.zeros((len(chunk), T), dtype=torch.bool)
            for j, (p, a) in enumerate(chunk):
                s = p + a
                ids[j, :len(s) - 1] = torch.tensor(s[:-1])
                tgt[j, :len(s) - 1] = torch.tensor(s[1:])
                mask[j, len(p) - 1:len(s) - 1] = True
            batches.append((ids, tgt, mask))
        sets[t] = batches
    return sets


@torch.inference_mode()
def score(m, sets, types=TYPES, **off):
    out = {}
    for t in types:
        right = n = 0
        for ids, tgt, mask in sets[t]:
            pred = forward(m, ids, **off)[..., :PAD].argmax(-1)
            right += int(((pred == tgt) | ~mask).all(1).sum())
            n += len(ids)
        out[t] = 100 * right / n
    return out


def show(name, s):
    print(f"{name:34}" + "".join(f"{s[t]:7.1f}" if t in s else "      -" for t in TYPES), flush=True)


def main():
    t0 = time.time()
    m = load(MATH / "mathllm.bin")
    sets = make_sets()
    print(f"seed {SEED}, {PER_TYPE} distinct questions per type; scores in percent\n")
    print(f"{'switched off':34}" + "".join(f"{t:>7}" for t in TYPES))
    base = score(m, sets)
    show("A  nothing (intact)", base)
    show("B  L4H7", score(m, sets, heads=[(4, 7)]))
    show("C  L1H1", score(m, sets, heads=[(1, 1)]))
    show("D  L2H6", score(m, sets, heads=[(2, 6)]))

    five = [(2, 996), (1, 392), (1, 847), (1, 224), (2, 814)]
    show("E  the 5 named neurons", score(m, sets, neurons=five))
    r = random.Random(SEED)
    every = [(l, n) for l in range(1, m["NL"] + 1) for n in range(m["FF"])]
    for i in range(5):
        show(f"E  5 random neurons, draw {i + 1}", score(m, sets, neurons=r.sample(every, 5)))
    # stricter control: random neurons from the same layers as the named ones (3 in layer 1, 2 in layer 2)
    for i in range(5):
        pick = [(l, n) for l, k in ((1, 3), (2, 2)) for n in r.sample(range(m["FF"]), k)]
        show(f"E  5 random, same layers, draw {i + 1}", score(m, sets, neurons=pick))

    print("\nF  every head switched off one at a time (lin and + - * only)")
    for layer in range(1, m["NL"] + 1):
        for head in range(1, m["NH"] + 1):
            show(f"F  L{layer}H{head}", score(m, sets, ["+", "-", "*", "lin"], heads=[(layer, head)]))
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
