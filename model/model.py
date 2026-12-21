"""Small character-level transformer (no biases, RMSNorm, ReLU, tied output layer)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BLOCK, V


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w


class Layer(nn.Module):
    def __init__(self, d, ff, experts=1, topk=1):
        super().__init__()
        self.n1, self.n2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.experts, self.topk = experts, topk
        if experts == 1:                       # normal dense feed-forward
            self.w1, self.w2 = nn.Linear(d, ff, bias=False), nn.Linear(ff, d, bias=False)
        else:                                  # mixture of experts: a router picks `topk` of `experts` small FFNs
            self.router = nn.Linear(d, experts, bias=False)
            self.e1 = nn.ModuleList(nn.Linear(d, ff, bias=False) for _ in range(experts))
            self.e2 = nn.ModuleList(nn.Linear(ff, d, bias=False) for _ in range(experts))

    def ffn(self, h):
        """Returns (output, load-balancing loss)."""
        if self.experts == 1:
            return self.w2(F.relu(self.w1(h))), 0.0
        B, T, d = h.shape
        flat = h.reshape(-1, d)
        probs = F.softmax(self.router(flat), -1)                 # (N, E)
        top_p, top_i = probs.topk(self.topk, -1)
        top_p = top_p / top_p.sum(-1, keepdim=True)              # weights of the chosen experts add to 1
        out = torch.zeros_like(flat)
        for e in range(self.experts):
            rows, slot = (top_i == e).nonzero(as_tuple=True)
            if rows.numel():
                y = self.e2[e](F.relu(self.e1[e](flat[rows])))
                out.index_add_(0, rows, y * top_p[rows, slot].unsqueeze(-1))
        use = F.one_hot(top_i, self.experts).float().sum(1).mean(0) / self.topk   # share of tokens per expert
        aux = self.experts * (use * probs.mean(0)).sum()         # smallest when experts are used evenly
        return out.reshape(B, T, d), aux


class Net(nn.Module):
    def __init__(self, d=192, layers=6, heads=6, ff=768, experts=1, topk=1, vocab=V, block=BLOCK):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, ff=ff, experts=experts, topk=topk, vocab=vocab, block=block)
        self.d, self.h = d, heads
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(block, d))
        self.layers = nn.ModuleList(Layer(d, ff, experts, topk) for _ in range(layers))
        self.nf = nn.Parameter(torch.ones(d))
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos[:T]
        hd = self.d // self.h
        self.aux = 0.0
        for L in self.layers:
            h = rms(x, L.n1)
            q, k, v = (f(h).view(B, T, self.h, hd).transpose(1, 2) for f in (L.wq, L.wk, L.wv))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + L.wo(a.transpose(1, 2).reshape(B, T, self.d))
            y, aux = L.ffn(rms(x, L.n2))
            x = x + y
            self.aux = self.aux + aux
        return rms(x, self.nf) @ self.tok.weight.T

    def count(self):
        return sum(p.numel() for p in self.parameters())
