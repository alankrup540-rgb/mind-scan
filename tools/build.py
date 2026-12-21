"""Works out what each neuron is for, picks the strongest real connections, and packs everything into index.html.
  python tools/build.py [--page]     (--page: reuse the saved data, only rebuild the page)"""
import base64, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, ".."); DATA = os.path.join(R, "src", "data.json")
if "--page" not in sys.argv:
    import torch, study as S
    torch.set_num_threads(6)
    X, Y, M, K = S.batch(S.questions(1, 60)[0]); acts = []
    with torch.enable_grad():
        lo = S.run(X, acts=acts); (S.F.cross_entropy(lo.reshape(-1, lo.size(-1)), Y.reshape(-1), reduction="none") * M.reshape(-1)).sum().backward()
    imp = torch.stack([(-(a.grad * a)).detach().sum(1) for a in acts], 1)
    per = torch.stack([imp[K == i].mean(0) for i in range(11)]).reshape(11, -1).clamp(min=0)
    skill = (per / per.sum(1, keepdim=True)).argmax(0)
    links = []
    for l in range(6):
        w = S.net.layers[l + 1].w1.weight @ S.net.layers[l].w2.weight                    # neuron -> neuron, next layer
        w = w / w.norm(dim=1, keepdim=True); top = w.abs().flatten().topk(1500).indices
        links += [[int(l * 1024 + i % 1024), int((l + 1) * 1024 + i // 1024)] for i in top.tolist()]
    st = json.load(open(os.path.join(S.LIVE, "study.json")))
    qs, _ = S.questions(5, 40, S.questions(1, 60)[1])
    json.dump(dict(kinds=S.KINDS, skill=skill.tolist(), links=links, div5=st["neurons"]["div"]["order"][:5],
                   exam=[[i, p, a.strip()] for n in range(40) for i, k in enumerate(S.KINDS) for p, a in [qs[k][n]]]), open(DATA, "w"))
    print("neurons per skill", torch.bincount(skill, minlength=11).tolist())
rd = lambda f: open(os.path.join(R, "src", f), encoding="utf8").read()
if os.path.exists(os.path.join(R, "src", "page.html")):
    b = base64.b64encode(open(os.path.join(R, "model", "mathllm.bin"), "rb").read()).decode()
    h = rd("page.html").replace("/*ENGINE*/", rd("engine.js")).replace("/*APP*/", rd("app.js")).replace('"DATA"', rd("data.json")).replace("MODEL_B64", b)
    open(os.path.join(R, "index.html"), "w", encoding="utf8").write(h); print("index.html", round(len(h) / 1e6, 1), "MB")
